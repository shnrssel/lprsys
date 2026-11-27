"""
LPR live tracking service for campus parking lots.

Hikvision IP cameras (RTSP)  ->  YOLOv8n plate detector (GPU)  ->  ByteTrack
->  PaddleOCR  ->  vote per vehicle  ->  POST to the parking system API

One process per camera, all sharing the same GPU.

Run:
  python lpr_service.py                      # uses config.yaml
  python lpr_service.py --config other.yaml
  python lpr_service.py --camera lot-a-entry # run one camera only
"""

import argparse
import base64
import csv
import json
import multiprocessing as mp
import os
import re
import sqlite3
import threading
import time
import uuid
from collections import Counter, deque
from contextlib import closing
from datetime import datetime, timezone
from urllib.parse import quote

# Force RTSP over TCP (avoids grey/smeared frames from UDP packet loss on campus networks)
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")

import cv2
import numpy as np
import yaml


# ===================================================================
# Config helpers
# ===================================================================
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def env_value(v):
    """'$CAM_PASS' -> value of environment variable CAM_PASS."""
    if isinstance(v, str) and v.startswith("$"):
        return os.environ.get(v[1:], "")
    return v


def build_rtsp_url(cam):
    if cam.get("url"):
        return env_value(cam["url"])
    user = quote(str(env_value(cam.get("username", "admin"))), safe="")
    pwd = quote(str(env_value(cam.get("password", ""))), safe="")  # encodes @ : / # in passwords
    ch = int(cam.get("channel", 1))
    st = "01" if cam.get("stream", "main") == "main" else "02"
    return f"rtsp://{user}:{pwd}@{cam['ip']}:{cam.get('port', 554)}/Streaming/Channels/{ch}{st}"


def mask_url(url):
    return re.sub(r"//([^:/]+):([^@]+)@", r"//\1:****@", url)


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# ===================================================================
# RTSP reader: background thread, keeps only the latest frame
# (prevents the delay that builds up when inference is slower than the camera)
# ===================================================================
class LatestFrameReader:
    def __init__(self, url, name):
        self.url, self.name = url, name
        self.frame, self.frame_id = None, 0
        self.consumed_id = 0
        self.changed = threading.Condition()
        self.online = False
        self.stopped = False
        self.is_file = not (str(url).lower().startswith(("rtsp", "http")) or str(url).isdigit())
        self.src_fps = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _open(self):
        src = int(self.url) if str(self.url).isdigit() else self.url
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG) if not isinstance(src, int) else cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        backoff = 2
        while not self.stopped:
            cap = self._open()
            if not cap.isOpened():
                cap.release()
                self.online = False
                print(f"[{self.name}] cannot connect to {mask_url(self.url)}, retry in {backoff}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue
            print(f"[{self.name}] connected: {mask_url(self.url)}")
            self.online, backoff = True, 2
            self.src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
            delay = 1.0 / self.src_fps if self.is_file else 0
            startup_reads_left = 120 if self.is_file else 0
            while not self.stopped:
                ok, frame = cap.read()
                if not ok:
                    # An exported clip can start before its first decodable keyframe.
                    if startup_reads_left:
                        startup_reads_left -= 1
                        continue
                    if self.is_file and self.frame_id == 0:
                        print(f"[{self.name}] no decodable frames in {mask_url(self.url)}")
                    break
                startup_reads_left = 0
                with self.changed:
                    while self.is_file and self.frame_id != self.consumed_id and not self.stopped:
                        self.changed.wait(0.05)
                    self.frame = frame
                    self.frame_id += 1
                    self.changed.notify()
                if delay:
                    time.sleep(delay)  # play files at real speed
            cap.release()
            self.online = False
            if self.is_file:
                self.stop()
                break
            print(f"[{self.name}] stream dropped, reconnecting...")

    def read(self, last_id, timeout):
        with self.changed:
            self.changed.wait_for(
                lambda: self.frame_id != last_id or self.stopped, timeout
            )
            if self.frame_id != last_id:
                self.consumed_id = self.frame_id
                self.changed.notify_all()
            return self.frame_id, self.frame if self.frame_id != last_id else None

    def stop(self):
        with self.changed:
            self.stopped = True
            self.changed.notify_all()


# ===================================================================
# Plate text cleaning (Philippine formats)
# ===================================================================
PLATE_PATTERNS = [re.compile(p) for p in [
    r"^[A-Z]{3}\d{4}$",    # ABC 1234
    r"^[A-Z]{3}\d{3}$",    # ABC 123
    r"^[A-Z]{2}\d{4,5}$",  # AB 1234 / AB 12345
    r"^\d{3}[A-Z]{2,3}$",  # 123 AB / 123 ABC
    r"^\d{4}[A-Z]{2}$",    # 1234 AB
]]
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "J": "1",
            "Z": "2", "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}
# Small text printed on PH plates that OCR may pick up
NOISE_WORDS = ["PILIPINAS", "PHILIPPINES", "REPUBLIC", "LTO", "NCR", "REGION", "MATATAG"]
DEFAULT_BLACKLIST = {"SECURITY", "GUARD", "GATE", "ENTRANCE", "EXIT"}


def is_valid(t):
    return any(p.match(t) for p in PLATE_PATTERNS)


def fix_layout(t, n_letters, letters_first=True):
    out = []
    for i, ch in enumerate(t):
        want_letter = (i < n_letters) if letters_first else (i >= len(t) - n_letters)
        if want_letter and ch.isdigit():
            ch = TO_LETTER.get(ch, ch)
        elif not want_letter and ch.isalpha():
            ch = TO_DIGIT.get(ch, ch)
        out.append(ch)
    return "".join(out)


def normalize_plate(raw, blacklist=DEFAULT_BLACKLIST):
    t = re.sub(r"[^A-Z0-9]", "", str(raw).upper())
    if any(b in t for b in blacklist):
        return "", False
    for w in NOISE_WORDS:
        t = t.replace(w, "")
    if not t:
        return "", False
    if is_valid(t):
        return t, True
    tries = {7: [(3, True)], 6: [(3, True), (2, True), (3, False)], 5: [(2, False)]}.get(len(t), [])
    for n_l, lf in tries:
        f = fix_layout(t, n_l, lf)
        if is_valid(f):
            return f, True
    return t, False


def display_plate(p):
    m = re.match(r"^([A-Z]+)(\d+)$", p) or re.match(r"^(\d+)([A-Z]+)$", p)
    return f"{m.group(1)} {m.group(2)}" if m else p


def build_roi_polygon(roi_cfg, width, height):
    if not roi_cfg or len(roi_cfg) < 3:
        return None
    pts = np.array([[int(x * width), int(y * height)] for x, y in roi_cfg], dtype=np.int32)
    return pts.reshape((-1, 1, 2))


def in_roi(x1, y1, x2, y2, roi_poly):
    if roi_poly is None:
        return True
    cx, cy = float((x1 + x2) / 2.0), float(y2)
    return cv2.pointPolygonTest(roi_poly, (cx, cy), False) >= 0


def is_near_duplicate(plate, recent_sent, cooldown_sec):
    now = time.time()
    for prev_plate, sent_at in list(recent_sent.items()):
        if now - sent_at >= cooldown_sec:
            continue
        if prev_plate == plate:
            return True
        if len(prev_plate) == len(plate):
            diffs = sum(a != b for a, b in zip(prev_plate, plate))
            if diffs <= 1:
                return True
        elif abs(len(prev_plate) - len(plate)) == 1:
            longer, shorter = (prev_plate, plate) if len(prev_plate) > len(plate) else (plate, prev_plate)
            if shorter in longer:
                return True
    return False


# ===================================================================
# OCR engines
# ===================================================================
def preprocess_plate(crop):
    w = crop.shape[1]
    scale = max(1.0, 240.0 / max(w, 1))
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)  # 3 channels for PaddleOCR


class OCREngine:
    """Returns (text, confidence). Keeps the big plate characters, drops small region text."""

    def __init__(self, cfg):
        self.engine = cfg.get("engine", "paddle")
        gpu = bool(cfg.get("use_gpu", False))
        if self.engine == "paddle":
            import paddleocr
            from paddleocr import PaddleOCR
            self.pver = int(str(getattr(paddleocr, "__version__", "2")).split(".")[0])
            extra = {}
            if cfg.get("rec_model_dir"):
                extra["rec_model_dir" if self.pver < 3 else "text_recognition_model_dir"] = cfg["rec_model_dir"]
            if cfg.get("det_model_dir"):
                extra["det_model_dir" if self.pver < 3 else "text_detection_model_dir"] = cfg["det_model_dir"]
            if self.pver < 3:  # paddleocr 2.x (team requirements: 2.7.3)
                self.ocr = PaddleOCR(lang="en", use_angle_cls=False, use_gpu=gpu, show_log=False, **extra)
            else:              # paddleocr 3.x
                self.ocr = PaddleOCR(lang="en", device="gpu" if gpu else "cpu",
                                     use_doc_orientation_classify=False, use_doc_unwarping=False,
                                     use_textline_orientation=False, **extra)
        else:
            import easyocr
            self.ocr = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def _lines(self, img):
        """-> list of (x_left, height, text, conf)"""
        out = []
        if self.engine == "paddle":
            if self.pver < 3:
                res = self.ocr.ocr(img, cls=False)
                for box, (txt, conf) in (res[0] or []) if res else []:
                    xs, ys = [p[0] for p in box], [p[1] for p in box]
                    out.append((min(xs), max(ys) - min(ys), txt, float(conf)))
            else:
                res = self.ocr.predict(img)
                if res:
                    r = res[0]
                    for poly, txt, conf in zip(r["rec_polys"], r["rec_texts"], r["rec_scores"]):
                        poly = np.asarray(poly)
                        out.append((poly[:, 0].min(), poly[:, 1].max() - poly[:, 1].min(), txt, float(conf)))
        else:
            for box, txt, conf in self.ocr.readtext(img, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"):
                xs, ys = [p[0] for p in box], [p[1] for p in box]
                out.append((min(xs), max(ys) - min(ys), txt, float(conf)))
        return out

    def read(self, crop):
        lines = [l for l in self._lines(preprocess_plate(crop)) if l[2].strip()]
        if not lines:
            return "", 0.0
        max_h = max(l[1] for l in lines)
        big = sorted([l for l in lines if l[1] >= 0.6 * max_h], key=lambda l: l[0])
        return "".join(l[2] for l in big), float(np.mean([l[3] for l in big]))


# ===================================================================
# API client: background sender with offline queue
# ===================================================================
class ApiClient:
    def __init__(self, cfg, cam_id):
        import requests
        self.requests = requests
        self.event_url = env_value(cfg.get("event_url", ""))
        self.status_url = env_value(cfg.get("status_url", ""))
        self.enabled = cfg.get("enabled", True) and bool(self.event_url)
        self.timeout = cfg.get("timeout_sec", 5)
        self.retry_delay = cfg.get("retry_every_sec", 30)
        self.headers = {"Content-Type": "application/json"}
        key = env_value(cfg.get("api_key", ""))
        if key:
            self.headers["Authorization"] = f"Bearer {key}"
        if not self.enabled:
            return

        queue_dir = cfg.get("offline_queue_dir", "pending")
        os.makedirs(queue_dir, exist_ok=True)
        self.db_path = os.path.join(queue_dir, f"{cam_id}.sqlite3")
        legacy_path = os.path.join(queue_dir, f"{cam_id}.jsonl")
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT NOT NULL UNIQUE,
                    payload TEXT NOT NULL,
                    retry_at REAL NOT NULL DEFAULT 0,
                    rejected_status INTEGER
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS events_ready
                ON events (retry_at) WHERE rejected_status IS NULL
            """)
            if os.path.exists(legacy_path):
                with open(legacy_path, encoding="utf-8") as pending:
                    for line in pending:
                        if not line.strip():
                            continue
                        try:
                            event_id = json.loads(line)["event_id"]
                        except (ValueError, KeyError, TypeError):
                            print(f"[API] unreadable queued event in {legacy_path}; see migrated archive")
                            continue
                        db.execute("INSERT OR IGNORE INTO events (event_id, payload) VALUES (?, ?)",
                                   (event_id, line))
        if os.path.exists(legacy_path):
            os.replace(legacy_path, legacy_path + ".migrated")

        self.wake = threading.Event()
        self.stopping = threading.Event()
        self.worker = threading.Thread(target=self._worker, daemon=True)
        self.worker.start()

    def _post(self, url, payload, session=None):
        client = self.requests if session is None else session
        try:
            response = client.post(url, json=payload, headers=self.headers,
                                   timeout=self.timeout, allow_redirects=False)
        except self.requests.RequestException as exc:
            print(f"[API] request failed: {type(exc).__name__}")
            return None
        if not 200 <= response.status_code < 300:
            print(f"[API] HTTP {response.status_code}")
        return response.status_code

    def send_event(self, payload):
        if self.enabled:
            with closing(sqlite3.connect(self.db_path)) as db, db:
                db.execute("INSERT OR IGNORE INTO events (event_id, payload, retry_at) VALUES (?, ?, ?)",
                           (payload["event_id"], json.dumps(payload), time.time()))
            self.wake.set()

    def send_status(self, payload):
        if self.enabled and self.status_url:
            threading.Thread(target=self._post, args=(self.status_url, payload), daemon=True).start()

    def close(self):
        if self.enabled:
            self.stopping.set()
            self.wake.set()
            self.worker.join(timeout=self.timeout)

    def _worker(self):
        with self.requests.Session() as session, closing(sqlite3.connect(self.db_path)) as db:
            while True:
                self.wake.clear()
                row = db.execute("""
                    SELECT event_id, payload, retry_at FROM events
                    WHERE rejected_status IS NULL
                    ORDER BY retry_at, rowid LIMIT 1
                """).fetchone()
                delay = max(0, row[2] - time.time()) if row else None
                if delay != 0:
                    if self.stopping.is_set():
                        return
                    self.wake.wait(delay)
                    continue

                event_id, payload, _ = row
                status = self._post(self.event_url, json.loads(payload), session)
                with db:
                    if status is not None and 200 <= status < 300:
                        db.execute("DELETE FROM events WHERE event_id = ?", (event_id,))
                        print(f"[API] sent event {event_id}")
                    elif status is None or status in (401, 403, 408, 425, 429) or status >= 500:
                        db.execute("UPDATE events SET retry_at = ? WHERE event_id = ?",
                                   (time.time() + self.retry_delay, event_id))
                    else:
                        db.execute("UPDATE events SET rejected_status = ? WHERE event_id = ?",
                                   (status, event_id))
                        print(f"[API] retained rejected event {event_id} (HTTP {status})")


# ===================================================================
# Per-vehicle track
# ===================================================================
class Track:
    def __init__(self, tid, frame_no):
        self.id, self.last_frame = tid, frame_no
        self.first_seen = self.last_seen = now_iso()
        self.votes, self.counts, self.conf_sum = Counter(), Counter(), Counter()
        self.best_crop, self.best_frame, self.best_conf, self.det_conf = None, None, 0.0, 0.0
        self.sent = False

    def add(self, plate, valid, conf, crop, frame, det_conf):
        if not plate:
            return
        self.votes[plate] += conf * (1.5 if valid else 0.5)
        self.counts[plate] += 1
        self.conf_sum[plate] += conf
        if valid and conf > self.best_conf:
            self.best_conf, self.best_crop, self.best_frame, self.det_conf = conf, crop.copy(), frame, det_conf

    def best(self):
        if not self.votes:
            return "", 0.0, 0
        plate, _ = self.votes.most_common(1)[0]
        n = self.counts[plate]
        return plate, self.conf_sum[plate] / n, n


def jpeg_b64(img, quality=85):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode() if ok else None


# ===================================================================
# Camera worker (one process per camera)
# ===================================================================
def run_camera(cam, cfg):
    import torch
    from ultralytics import YOLO

    name = cam["id"]
    mcfg, ocfg, tcfg, acfg, out = cfg["model"], cfg["ocr"], cfg["tracking"], cfg["api"], cfg["output"]
    device = mcfg.get("device", 0)
    if device != "cpu" and not torch.cuda.is_available():
        print(f"[{name}] WARNING: no CUDA GPU found, running on CPU")
        device = "cpu"
    half = bool(mcfg.get("half", True)) and device != "cpu"

    model = YOLO(mcfg["weights"])
    ocr = OCREngine(ocfg)
    api = ApiClient(acfg, name)
    gpu_name = torch.cuda.get_device_name(0) if device != "cpu" else "CPU"
    print(f"[{name}] model on {gpu_name} (FP16={half}), OCR={ocfg.get('engine')}")

    os.makedirs(out.get("snapshots_dir", "snapshots"), exist_ok=True)
    csv_path = out.get("local_csv")
    if csv_path:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

    reader = LatestFrameReader(build_rtsp_url(cam), name)
    tracks, recent_sent = {}, {}  # recent_sent: plate -> time sent (cooldown)
    recent_list = deque(maxlen=6)
    last_fid, frame_no, fps = 0, 0, 0.0
    t_prev = last_status = time.monotonic()
    every = int(ocfg.get("every_n_frames", 3))
    min_aspect = float(ocfg.get("min_aspect_ratio", 1.3))
    require_valid = bool(ocfg.get("require_valid_format", True))
    blacklist = {str(w).upper() for w in ocfg.get("blacklist_words", DEFAULT_BLACKLIST)}
    show_window = out.get("show_window", False)
    status_interval = acfg.get("status_every_sec", 30)
    roi_poly = None

    def finalize(tr, reason):
        if tr.sent:
            return
        plate, avg, n = tr.best()
        if not plate:
            return
        if require_valid and not is_valid(plate):
            print(f"[{name}] SKIP invalid format: '{plate}' (conf={avg:.2f}, reads={n})")
            return
        min_needed = 1 if (reason == "lost" and is_valid(plate) and avg >= 0.65) else ocfg.get("min_votes", 2)
        if avg < ocfg.get("min_conf", 0.55) or n < min_needed:
            print(f"[{name}] SKIP low votes/conf: '{plate}' (conf={avg:.2f}, reads={n})")
            return
        if is_near_duplicate(plate, recent_sent, tcfg.get("cooldown_sec", 60)):
            tr.sent = True  # same car or 1-char misread within cooldown, skip
            return
        tr.sent = True
        recent_sent[plate] = time.time()
        ts = now_iso()
        snap = ""
        if tr.best_crop is not None:
            snap = os.path.join(out.get("snapshots_dir", "snapshots"),
                                f"{datetime.now():%Y%m%d_%H%M%S}_{name}_{plate}.jpg")
            cv2.imwrite(snap, tr.best_crop)
        event = {
            "event_id": str(uuid.uuid4()),
            "plate": plate,
            "plate_display": display_plate(plate),
            "valid_format": is_valid(plate),
            "ocr_confidence": round(avg, 3),
            "detection_confidence": round(tr.det_conf, 3),
            "reads": n,
            "camera_id": name,
            "lot": cam.get("lot", ""),
            "direction": cam.get("direction", ""),
            "timestamp": ts,
            "first_seen": tr.first_seen,
            "last_seen": tr.last_seen,
        }
        if acfg.get("send_plate_image", True) and tr.best_crop is not None:
            event["plate_image_b64"] = jpeg_b64(tr.best_crop)
        if acfg.get("send_frame_image", False) and tr.best_frame is not None:
            event["frame_image_b64"] = jpeg_b64(tr.best_frame, 70)
        api.send_event(event)
        if csv_path:
            new = not os.path.exists(csv_path)
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["timestamp", "camera_id", "lot", "direction", "plate", "valid_format",
                                "ocr_conf", "det_conf", "reads", "snapshot", "event_id"])
                w.writerow([ts, name, cam.get("lot", ""), cam.get("direction", ""), plate, event["valid_format"],
                            event["ocr_confidence"], event["detection_confidence"], n, snap, event["event_id"]])
        recent_list.appendleft((display_plate(plate), datetime.now().strftime("%H:%M:%S")))
        print(f"[{name}] PLATE {display_plate(plate)}  ocr={avg:.2f} reads={n} ({cam.get('direction','')})")

    try:
        while True:
            wait = max(0, min(1, last_status + status_interval - time.monotonic()))
            fid, frame = reader.read(last_fid, wait)
            if frame is None and reader.stopped and reader.is_file:
                break
            if frame is not None:
                last_fid = fid
                frame_no += 1
                H, W = frame.shape[:2]
                if roi_poly is None and cam.get("roi"):
                    roi_poly = build_roi_polygon(cam["roi"], W, H)
                preview = frame.copy() if show_window else None
                res = model.track(frame, persist=True, tracker=tcfg.get("tracker", "bytetrack.yaml"),
                                  conf=mcfg.get("conf", 0.45), imgsz=mcfg.get("imgsz", 640),
                                  device=device, half=half, verbose=False)[0]
                b = res.boxes
                if b is not None and b.id is not None:
                    b = b.cpu().numpy()
                    seen_at = now_iso()
                    for (x1, y1, x2, y2), tid, dc in zip(b.xyxy.astype(int),
                                                         b.id.astype(int), b.conf):
                        if not in_roi(x1, y1, x2, y2, roi_poly):
                            continue
                        pw, ph = x2 - x1, y2 - y1
                        if ph <= 0 or (pw / float(ph)) < min_aspect:
                            continue
                        if tid not in tracks:
                            already_confirmed = False
                            for prev_tr in tracks.values():
                                if prev_tr.sent and prev_tr.last_frame == frame_no:
                                    already_confirmed = True
                                    break
                            if already_confirmed:
                                continue
                        tr = tracks.get(tid) or tracks.setdefault(tid, Track(tid, frame_no))
                        tr.last_frame, tr.last_seen = frame_no, seen_at
                        if (not tr.sent and (frame_no + tid) % every == 0
                                and pw >= ocfg.get("min_plate_width", 60)):
                            crop = frame[max(0, y1 - ph // 10):min(H, y2 + ph // 10),
                                         max(0, x1 - pw // 20):min(W, x2 + pw // 20)]
                            if crop.size:
                                raw, oc = ocr.read(crop)
                                plate, valid = normalize_plate(raw, blacklist)
                                tr.add(plate, valid, oc, crop, frame if acfg.get("send_frame_image") else None, float(dc))
                                if tr.best()[2] >= ocfg.get("min_votes", 2):
                                    finalize(tr, "confirmed")
                        if preview is not None:
                            p = tr.best()[0]
                            col = (0, 200, 0) if tr.sent else (0, 200, 255)
                            cv2.rectangle(preview, (x1, y1), (x2, y2), col, 2)
                            label = display_plate(p) if p else "..."
                            if p and not tr.sent:
                                label += "?"
                            cv2.putText(preview, f"ID{tid} {label}", (x1, max(20, y1 - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

                for tid in [t for t, tr in tracks.items() if frame_no - tr.last_frame > tcfg.get("lost_frames", 60)]:
                    finalize(tracks.pop(tid), "lost")

                now = time.monotonic()
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
                t_prev = now

                if preview is not None:
                    if roi_poly is not None:
                        cv2.polylines(preview, [roi_poly], isClosed=True, color=(255, 180, 0), thickness=2)
                    cv2.rectangle(preview, (0, 0), (300, 36 + 26 * len(recent_list)), (30, 30, 30), -1)
                    cv2.putText(preview, f"{name}  FPS {fps:4.1f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                    for i, (p, t) in enumerate(recent_list):
                        cv2.putText(preview, f"{t}  {p}", (8, 52 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                    view = cv2.resize(preview, (1280, H * 1280 // W)) if W > 1280 else preview
                    cv2.imshow(f"LPR - {name}", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            now = time.monotonic()
            if now - last_status >= status_interval:
                last_status = now
                api.send_status({"camera_id": name, "lot": cam.get("lot", ""), "direction": cam.get("direction", ""),
                                 "online": reader.online, "fps": round(fps, 1),
                                 "active_tracks": len(tracks), "timestamp": now_iso()})
    except KeyboardInterrupt:
        pass
    finally:
        for tr in list(tracks.values()):
            finalize(tr, "lost")
        reader.stop()
        api.close()
        if show_window:
            cv2.destroyAllWindows()
        print(f"[{name}] stopped")


# ===================================================================
# Launcher
# ===================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--camera", default=None, help="run only this camera id")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cams = [c for c in cfg["cameras"] if c.get("enabled", True)]
    if args.camera:
        cams = [c for c in cfg["cameras"] if c["id"] == args.camera]
    if not cams:
        raise SystemExit("No enabled cameras in config.")
    if not os.path.exists(cfg["model"]["weights"]):
        raise SystemExit(f"Model not found: {cfg['model']['weights']}")

    if len(cams) == 1:
        run_camera(cams[0], cfg)
        return

    ctx = mp.get_context("spawn")  # required for CUDA in child processes
    procs = [ctx.Process(target=run_camera, args=(c, cfg), name=c["id"], daemon=False) for c in cams]
    for p in procs:
        p.start()
        time.sleep(2)  # stagger GPU model loading
    try:
        for p in procs:
            p.join()
    except KeyboardInterrupt:
        print("Stopping all cameras...")
        for p in procs:
            p.join(timeout=10)


if __name__ == "__main__":
    main()