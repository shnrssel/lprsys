import argparse
import csv
import datetime
import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

# Force TCP transport & 5-second socket timeout for reliable 24/7 Hikvision RTSP streams
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")

import cv2
import numpy as np
import requests
import torch
import yaml
from ultralytics import YOLO
from sentry_client import SentryClient

logging.getLogger("ppocr").setLevel(logging.ERROR)

from paddleocr import PaddleOCR


# ---------------------------------------------------------------------------
# Plate text cleaning & Philippine LTO format normalization
# ---------------------------------------------------------------------------
PLATE_PATTERNS = [re.compile(p) for p in [
    r"^[A-Z]{3}\d{4}$",        # ABC 1234 (standard 4-wheel)
    r"^[A-Z]{3}\d{3}$",        # ABC 123  (older 4-wheel / Rizal monument plates)
    r"^[A-Z]{2}\d{4}$",        # AB 1234  (conduction / older motorcycle)
    r"^[A-Z]{2}\d{3}$",        # AB 123   (older 2-letter 3-digit plates)
    r"^\d{3}[A-Z]{2,3}$",      # 123 AB / 123 ABC (motorcycle)
    r"^\d{4}[A-Z]{2}$",        # 1234 AB  (motorcycle)
    r"^[A-Z]\d{3}[A-Z]{2}$",   # A 123 BC (new motorcycle format)
    r"^[A-Z]\d[A-Z]\d{3}$",    # A1 B234  (newer conduction sticker)
    r"^\d{6,7}$",              # 123456 / 1234567 (conduction / MV file temp plate)
]]

DIGIT_TO_LETTER = {
    "0": "O", "1": "I", "2": "Z", "3": "J",
    "5": "S", "6": "G", "8": "B"
}

LETTER_TO_DIGIT = {
    "O": "0", "D": "0", "Q": "0", "I": "1",
    "L": "1", "Z": "2", "J": "3", "S": "5",
    "G": "6", "B": "8"
}

PH_FIRST_LETTER_FIX = {
    "H": "W",  # Steep camera angle compresses W into H (e.g., WOO -> HOO)
    "M": "W",  # Angled W misread as M
    "O": "D",  # PH LTO skips 'O'; round 'O' at start of Region IV-A plates is 'D'
    "Q": "D",  # Round 'Q' in position 1 is 'D'
}

CONFUSABLE_GROUPS = [
    set("DOQCG0"),
    set("HNMW"),
    set("VWU"),
    set("ILT1"),
    set("B83"),
    set("S5"),
    set("Z2"),
]


def chars_visually_similar(c1: str, c2: str) -> bool:
    if c1 == c2:
        return True
    return any(c1 in grp and c2 in grp for grp in CONFUSABLE_GROUPS)


def normalize_ph_plate(raw: str) -> str:
    """Enforce Philippine LTO letter/digit positions on 6- and 7-char plates."""
    if len(raw) == 7 and not raw.isdigit():
        prefix = "".join(DIGIT_TO_LETTER.get(c, c) for c in raw[:3])
        prefix = PH_FIRST_LETTER_FIX.get(prefix[0], prefix[0]) + prefix[1:]
        if prefix[2] == "O":
            prefix = prefix[:2] + "Q"
        suffix = "".join(LETTER_TO_DIGIT.get(c, c) for c in raw[3:])
        return prefix + suffix
    if len(raw) == 6 and raw[:3].isalpha() and not raw[3:].isalpha():
        prefix = "".join(DIGIT_TO_LETTER.get(c, c) for c in raw[:3])
        prefix = PH_FIRST_LETTER_FIX.get(prefix[0], prefix[0]) + prefix[1:]
        if prefix[2] == "O":
            prefix = prefix[:2] + "Q"
        suffix = "".join(LETTER_TO_DIGIT.get(c, c) for c in raw[3:])
        return prefix + suffix
    return raw


def format_plate_display(compact: str) -> str:
    """Insert a clean space between letters and digits for display/logging."""
    m = re.match(r"^([A-Z]+)(\d+)$", compact)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    m = re.match(r"^(\d+)([A-Z]+)$", compact)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    return compact


def clean_plate(raw_text: str):
    """Strip non-alphanumeric chars, normalize PH positions, and validate."""
    if not raw_text:
        return None
    compact = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    if len(compact) < 5 or len(compact) > 8:
        return None
    compact = normalize_ph_plate(compact)
    for pat in PLATE_PATTERNS:
        if pat.match(compact):
            return compact
    return None


def is_near_duplicate(plate: str, recent_sent: dict, cooldown_sec: float) -> bool:
    """Block exact repeats, 1-char flips, identical-digit confusable flips, and clipped+flipped plates (NEW vs EV)."""
    now = time.time()
    m_new = re.match(r"^([A-Z]+)(\d+)$", plate)

    for prev_plate, sent_at in list(recent_sent.items()):
        if now - sent_at >= cooldown_sec:
            del recent_sent[prev_plate]
            continue
        if prev_plate == plate:
            return True

        m_prev = re.match(r"^([A-Z]+)(\d+)$", prev_plate)

        if len(prev_plate) == len(plate):
            diffs = sum(a != b for a, b in zip(prev_plate, plate))
            if diffs <= 1:
                return True
            if m_new and m_prev and m_new.group(2) == m_prev.group(2):
                if all(chars_visually_similar(a, b) for a, b in zip(m_new.group(1), m_prev.group(1))):
                    return True

        elif abs(len(prev_plate) - len(plate)) in (1, 2):
            longer, shorter = (
                (prev_plate, plate) if len(prev_plate) > len(plate) else (plate, prev_plate)
            )
            if shorter in longer:
                return True
            if m_new and m_prev and m_new.group(2) == m_prev.group(2):
                p_long, p_short = (
                    (m_prev.group(1), m_new.group(1))
                    if len(m_prev.group(1)) > len(m_new.group(1))
                    else (m_new.group(1), m_prev.group(1))
                )
                tail = p_long[-len(p_short):]
                head = p_long[:len(p_short)]
                if all(chars_visually_similar(a, b) for a, b in zip(p_short, tail)) or all(
                    chars_visually_similar(a, b) for a, b in zip(p_short, head)
                ):
                    return True
    return False


# ---------------------------------------------------------------------------
# Offline SQLite Queue + Background API Sender
# ---------------------------------------------------------------------------
class EventQueue:
    def __init__(self, db_path: Path, api_cfg: dict):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.api_url = api_cfg.get("url", "")
        self.api_key = api_cfg.get("api_key", "")
        self.timeout = api_cfg.get("timeout_sec", 5)
        self.lock = threading.Lock()
        self._init_db()
        self.stop_event = threading.Event()
        if self.api_url:
            self.worker = threading.Thread(target=self._sender_loop, daemon=True)
            self.worker.start()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    payload TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def enqueue(self, payload: dict):
        with self.lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO pending_events (payload, created_at) VALUES (?, ?)",
                (json.dumps(payload), time.time()),
            )

    def _sender_loop(self):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        while not self.stop_event.is_set():
            row = None
            with self.lock, sqlite3.connect(self.db_path) as conn:
                cur = conn.execute(
                    "SELECT id, payload FROM pending_events ORDER BY id ASC LIMIT 1"
                )
                row = cur.fetchone()

            if not row:
                time.sleep(1.0)
                continue

            row_id, payload_str = row
            try:
                resp = requests.post(
                    self.api_url,
                    data=payload_str,
                    headers=headers,
                    timeout=self.timeout,
                )
                if 200 <= resp.status_code < 300:
                    with self.lock, sqlite3.connect(self.db_path) as conn:
                        conn.execute("DELETE FROM pending_events WHERE id = ?", (row_id,))
                else:
                    time.sleep(5.0)
            except requests.RequestException:
                time.sleep(5.0)


# ---------------------------------------------------------------------------
# Live RTSP Latest-Frame Grabber with Watchdog
# ---------------------------------------------------------------------------
class LatestFrameStream:
    """Continuously drains live RTSP buffers and flags stale streams for auto-reconnect."""

    def __init__(self, source, max_stale_sec: float = 10.0):
        self.source = source
        self.max_stale_sec = max_stale_sec
        self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.lock = threading.Lock()
        self.frame = None
        self.ret = False
        self.last_frame_ts = time.time()
        self.stopped = False
        if self.cap.isOpened():
            self.ret, self.frame = self.cap.read()
            if self.ret:
                self.last_frame_ts = time.time()
            self.thread = threading.Thread(target=self._reader, daemon=True)
            self.thread.start()

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def _reader(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                if ret and frame is not None:
                    self.frame = frame
                    self.last_frame_ts = time.time()
            if not ret:
                time.sleep(0.05)

    def read(self):
        with self.lock:
            if time.time() - self.last_frame_ts > self.max_stale_sec:
                return False, None
            if not self.ret or self.frame is None:
                return False, None
            return True, self.frame.copy()

    def release(self):
        self.stopped = True
        time.sleep(0.05)
        self.cap.release()


# ---------------------------------------------------------------------------
# Camera / ROI / OCR / Maintenance Helpers
# ---------------------------------------------------------------------------
def build_source(cam_cfg: dict):
    if "url" in cam_cfg and cam_cfg["url"] is not None:
        return cam_cfg["url"]
    ip = cam_cfg["ip"]
    port = cam_cfg.get("port", 554)
    user = cam_cfg.get("username", "admin")
    pw = cam_cfg.get("password", "")
    if isinstance(pw, str) and pw.startswith("$"):
        env_key = pw[1:]
        pw = os.environ.get(env_key, "")
        if not pw:
            raise ValueError(f"{cam_cfg['id']}: set {env_key} before connecting to the live camera")
    channel = cam_cfg.get("channel", 1)
    stream = 1 if cam_cfg.get("stream", "main") == "main" else 2
    return f"rtsp://{quote(user, safe='')}:{quote(pw, safe='')}@{ip}:{port}/Streaming/Channels/{channel}0{stream}"


def point_in_roi(cx: float, cy: float, roi_norm: list) -> bool:
    if not roi_norm or len(roi_norm) < 3:
        return True
    poly = np.array(roi_norm, dtype=np.float32)
    return cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0


def cleanup_old_snapshots(snap_dir: Path, retention_days: int):
    if retention_days <= 0 or not snap_dir.exists():
        return
    cutoff = time.time() - (retention_days * 86400)
    for item in snap_dir.glob("*.jpg"):
        try:
            if item.stat().st_mtime < cutoff:
                item.unlink()
        except OSError:
            pass


def enhance_plate_crop(crop: np.ndarray) -> np.ndarray:
    """Upscale small plate crops and boost local contrast so diagonal strokes stand out."""
    h, w = crop.shape[:2]
    if h < 80:
        scale = 80.0 / max(h, 1)
        crop = cv2.resize(crop, (int(w * scale), 80), interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_chan = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    return cv2.copyMakeBorder(enhanced, 12, 12, 12, 12, cv2.BORDER_REPLICATE)


def run_ocr_on_crop(ocr_engine: PaddleOCR, crop: np.ndarray):
    if crop is None or crop.size == 0:
        return None, 0.0
    processed = enhance_plate_crop(crop)

    result = ocr_engine.ocr(processed, cls=False)
    if result and result[0]:
        boxes = sorted(result[0], key=lambda item: item[0][0][0])
        texts = []
        confs = []
        for idx, line in enumerate(boxes):
            pts, (txt, conf) = line
            clean_tok = re.sub(r"[^A-Z0-9]", "", txt.upper())
            box_w = pts[1][0] - pts[0][0]
            box_h = max(pts[2][1] - pts[0][1], 1)

            if (
                0 < idx < len(boxes) - 1
                and clean_tok in ("1", "I", "L")
                and (conf < 0.82 or (box_w / box_h) < 0.28)
            ):
                continue

            texts.append(txt)
            confs.append(float(conf))

        joined = "".join(texts)
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        if joined:
            return joined, avg_conf

    rec_res = ocr_engine.ocr(processed, det=False, cls=False)
    if rec_res and rec_res[0]:
        txt, conf = rec_res[0][0]
        return txt, float(conf)

    return None, 0.0


def format_timestamp_sec(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"


# ---------------------------------------------------------------------------
# Main Camera Worker
# ---------------------------------------------------------------------------
def process_camera(cam_cfg: dict, global_cfg: dict):
    cam_id = cam_cfg["id"]
    lot_name = cam_cfg.get("lot", "Unknown")
    direction = cam_cfg.get("direction", "entry")
    roi_norm = cam_cfg.get("roi", [])
    source = build_source(cam_cfg)
    is_file = isinstance(source, str) and not source.startswith("rtsp://")

    det_cfg = global_cfg.get("detection", {})
    model_path = det_cfg.get("model_path", "models/best.pt")
    conf_thresh = float(det_cfg.get("conf_threshold", 0.25))
    ocr_conf_thresh = float(det_cfg.get("ocr_conf_threshold", 0.48))
    min_reads = int(det_cfg.get("min_reads", 3))
    cooldown_sec = float(det_cfg.get("cooldown_sec", 90.0))
    ocr_every_n = max(1, int(det_cfg.get("ocr_every_n_frames", 1)))
    min_plate_width_px = int(det_cfg.get("min_plate_width_px", 36))
    debug_ocr = bool(det_cfg.get("debug_ocr", False))

    out_cfg = global_cfg.get("output", {})
    show_window = bool(out_cfg.get("show_window", True))
    max_display_width = int(out_cfg.get("max_display_width", 1280))
    csv_path = Path(out_cfg.get("local_csv", "logs/plates_log.csv"))
    snap_dir = Path(out_cfg.get("snapshots_dir", "snapshots"))
    retention_days = int(out_cfg.get("snapshot_retention_days", 30))

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    cleanup_old_snapshots(snap_dir, retention_days)

    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "camera_id", "lot", "direction",
                "plate", "det_conf", "ocr_conf", "reads", "snapshot"
            ])

    use_gpu = torch.cuda.is_available()
    device = "cuda:0" if use_gpu else "cpu"
    model = YOLO(model_path)
    ocr = PaddleOCR(use_angle_cls=False, lang="en", use_gpu=use_gpu, show_log=False)

    safe_source_label = re.sub(r"(://)[^/]*@", r"\1****@", str(source))
    print(
        f"[{cam_id}] connecting to {safe_source_label} | "
        f"{'GPU' if use_gpu else 'CPU'} (FP16={use_gpu}), "
        f"conf={conf_thresh}, ocr_conf={ocr_conf_thresh}, min_reads={min_reads}, min_w={min_plate_width_px}px"
    )

    api_cfg = global_cfg.get("api", {})
    sentry = None
    if api_cfg.get("mode") == "local":
        event_queue = None
    elif api_cfg.get("mode") == "sentry":
        if not is_file or api_cfg.get("allow_video_files", False):
            sentry = SentryClient(Path(f"pending/sentry/{cam_id}.sqlite3"), api_cfg, cam_cfg)
        event_queue = sentry
    else:
        event_queue = EventQueue(Path(f"pending/{cam_id}.sqlite3"), api_cfg)

    track_votes = defaultdict(Counter)
    track_seen_count = defaultdict(int)
    track_last_center = {}
    track_best_crop = {}
    track_best_conf = defaultdict(float)
    track_confirmed_plate = {}
    recent_sent = {}
    recent_overlay = []

    retry_delay = 2
    last_cleanup_day = datetime.date.today()
    win_name = f"LPR - {cam_id}"

    while True:
        cap = cv2.VideoCapture(source) if is_file else LatestFrameStream(source, max_stale_sec=10.0)
        if not cap.isOpened():
            print(f"[{cam_id}] cannot connect to {safe_source_label}, retry in {retry_delay}s")
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 30)
            continue

        print(f"[{cam_id}] stream connected.")
        retry_delay = 2
        prev_time = time.time()
        fps = 0.0
        paused = False
        last_display = None
        empty_frames_streak = 0
        file_startup_reads = 120

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
        video_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 30.0
        if not video_fps or video_fps <= 1:
            video_fps = 30.0
        seek_request = {"frame": None}
        updating_slider = {"active": False}

        def reset_tracker_state():
            nonlocal model
            track_votes.clear()
            track_seen_count.clear()
            track_last_center.clear()
            track_best_crop.clear()
            track_best_conf.clear()
            track_confirmed_plate.clear()
            model = YOLO(model_path)

        if show_window and is_file and total_frames > 0:
            cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

            def on_trackbar(pos):
                if not updating_slider["active"]:
                    seek_request["frame"] = pos

            cv2.createTrackbar("Timeline", win_name, 0, max(1, total_frames - 1), on_trackbar)

        while True:
            if is_file and seek_request["frame"] is not None:
                target_f = max(0, min(total_frames - 1, seek_request["frame"]))
                seek_request["frame"] = None
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
                reset_tracker_state()

            if not paused or last_display is None:
                ret, frame = cap.read()
                if not ret or frame is None:
                    if sentry:
                        sentry.status = "offline"
                    if is_file:
                        if file_startup_reads:
                            file_startup_reads -= 1
                            continue
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        file_startup_reads = 120
                        reset_tracker_state()
                        continue
                    print(f"[{cam_id}] live stream interrupted/stale, reconnecting...")
                    break
                if sentry:
                    sentry.status = "online"
                file_startup_reads = 0

                today = datetime.date.today()
                if today != last_cleanup_day:
                    last_cleanup_day = today
                    cleanup_old_snapshots(snap_dir, retention_days)

                now = time.time()
                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

                fh, fw = frame.shape[:2]
                display = frame.copy() if show_window else None

                if show_window and roi_norm and len(roi_norm) >= 3:
                    pts = np.array(
                        [[int(x * fw), int(y * fh)] for x, y in roi_norm], dtype=np.int32
                    )
                    cv2.polylines(display, [pts], isClosed=True, color=(255, 180, 0), thickness=2)

                results = model.track(
                    frame,
                    persist=True,
                    conf=conf_thresh,
                    tracker="bytetrack.yaml",
                    device=device,
                    half=use_gpu,
                    verbose=False,
                )

                has_detections = (
                    results and results[0].boxes is not None and len(results[0].boxes) > 0
                )

                # Periodically clear ByteTrack history during quiet periods for 24/7 stability
                if not has_detections:
                    empty_frames_streak += 1
                    if not is_file and empty_frames_streak == 900 and track_votes:
                        reset_tracker_state()
                else:
                    empty_frames_streak = 0

                if has_detections:
                    boxes = results[0].boxes
                    xyxy_list = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    ids = (
                        boxes.id.int().cpu().tolist()
                        if boxes.id is not None
                        else list(range(len(xyxy_list)))
                    )

                    for (x1, y1, x2, y2), det_conf, tid in zip(xyxy_list, confs, ids):
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0
                        in_roi = point_in_roi(cx / fw, cy / fh, roi_norm)

                        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                        ix2, iy2 = min(fw, int(x2)), min(fh, int(y2))
                        box_w = ix2 - ix1
                        box_h = max(1, iy2 - iy1)

                        # Ignore square non-plate detections (such as "SECURITY" on guard vests)
                        aspect_ratio = box_w / float(box_h)
                        if aspect_ratio < 1.6 or aspect_ratio > 6.5:
                            continue

                        if not in_roi:
                            if show_window:
                                cv2.rectangle(display, (ix1, iy1), (ix2, iy2), (140, 140, 140), 1)
                                cv2.putText(
                                    display,
                                    "OUTSIDE ROI",
                                    (ix1, max(20, iy1 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (140, 140, 140),
                                    1,
                                )
                            continue

                        pad_x = int(box_w * 0.06)
                        pad_y = int(box_h * 0.08)
                        cx1, cy1 = max(0, ix1 - pad_x), max(0, iy1 - pad_y)
                        cx2, cy2 = min(fw, ix2 + pad_x), min(fh, iy2 + pad_y)
                        crop = frame[cy1:cy2, cx1:cx2]

                        if tid in track_last_center:
                            prev_cx, prev_cy = track_last_center[tid]
                            if ((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2) ** 0.5 > fw * 0.25:
                                track_votes.pop(tid, None)
                                track_seen_count.pop(tid, None)
                                track_best_crop.pop(tid, None)
                                track_best_conf.pop(tid, None)
                                track_confirmed_plate.pop(tid, None)
                        track_last_center[tid] = (cx, cy)

                        box_color = (0, 235, 255)  # Yellow = reading
                        label_text = f"ID{tid} reading..."

                        if tid in track_confirmed_plate:
                            box_color = (0, 220, 0)  # Green = confirmed OK
                            label_text = f"ID{tid} {track_confirmed_plate[tid]} [OK]"
                        elif box_w < min_plate_width_px:
                            box_color = (0, 165, 255)  # Orange = too far/small
                            label_text = f"ID{tid} approach ({box_w}px)"
                        else:
                            track_seen_count[tid] += 1
                            if (track_seen_count[tid] - 1) % ocr_every_n == 0:
                                raw_txt, ocr_conf = run_ocr_on_crop(ocr, crop)
                                cleaned = (
                                    clean_plate(raw_txt)
                                    if ocr_conf >= ocr_conf_thresh
                                    else None
                                )
                                if debug_ocr and raw_txt:
                                    print(f"[DEBUG ID{tid}] raw='{raw_txt}' conf={ocr_conf:.2f} -> clean={cleaned}")

                                if cleaned:
                                    weight = 2 if (ocr_conf >= 0.85 and box_w >= int(min_plate_width_px * 1.25)) else 1
                                    track_votes[tid][cleaned] += weight
                                    if ocr_conf > track_best_conf[tid]:
                                        track_best_conf[tid] = ocr_conf
                                        track_best_crop[tid] = crop.copy()

                            if track_votes[tid]:
                                top_plate, top_score = track_votes[tid].most_common(1)[0]
                                disp_candidate = format_plate_display(top_plate)
                                label_text = f"ID{tid} {disp_candidate} ({top_score}/{min_reads})"

                                if top_score >= min_reads:
                                    track_confirmed_plate[tid] = disp_candidate
                                    box_color = (0, 220, 0)
                                    label_text = f"ID{tid} {disp_candidate} [OK]"

                                    if not is_near_duplicate(top_plate, recent_sent, cooldown_sec):
                                        recent_sent[top_plate] = time.time()
                                        ts_iso = datetime.datetime.now().isoformat(timespec="seconds")
                                        ts_short = datetime.datetime.now().strftime("%H:%M:%S")

                                        snap_name = f"{cam_id}_{top_plate}_{int(time.time())}.jpg"
                                        snap_path = snap_dir / snap_name
                                        best_img = track_best_crop.get(tid, crop)
                                        if best_img is not None and best_img.size > 0:
                                            cv2.imwrite(str(snap_path), best_img)

                                        with open(csv_path, "a", newline="", encoding="utf-8") as f:
                                            csv.writer(f).writerow([
                                                ts_iso, cam_id, lot_name, direction,
                                                disp_candidate, round(float(det_conf), 3),
                                                round(float(track_best_conf[tid]), 3),
                                                top_score, str(snap_path)
                                            ])

                                        if event_queue:
                                            event_queue.enqueue({
                                                "timestamp": ts_iso,
                                                "camera_id": cam_id,
                                                "lot": lot_name,
                                                "direction": direction,
                                                "plate": disp_candidate,
                                                "confidence": round(float(track_best_conf[tid]), 3),
                                            })

                                        recent_overlay.insert(0, (ts_short, disp_candidate))
                                        recent_overlay = recent_overlay[:5]
                                        print(
                                            f"[{cam_id}] PLATE {disp_candidate}  "
                                            f"ocr={track_best_conf[tid]:.2f} score={top_score} ({direction})"
                                        )

                        if show_window:
                            cv2.rectangle(display, (ix1, iy1), (ix2, iy2), box_color, 2)
                            cv2.putText(
                                display,
                                label_text,
                                (ix1, max(20, iy1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.62,
                                box_color,
                                2,
                            )

                if show_window:
                    hud_h = 34 + len(recent_overlay) * 26
                    cv2.rectangle(display, (8, 8), (310, hud_h), (15, 15, 15), -1)
                    cv2.putText(
                        display,
                        f"{cam_id}  FPS {fps:.1f}",
                        (16, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )
                    for idx, (t_str, p_str) in enumerate(recent_overlay):
                        y_pos = 56 + idx * 26
                        cv2.putText(
                            display,
                            f"{t_str}  {p_str}",
                            (16, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )

                    if is_file and total_frames > 0:
                        cur_f = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                        updating_slider["active"] = True
                        cv2.setTrackbarPos("Timeline", win_name, min(cur_f, total_frames - 1))
                        updating_slider["active"] = False

                        cur_sec = cur_f / video_fps
                        tot_sec = total_frames / video_fps
                        bar_txt = (
                            f"{format_timestamp_sec(cur_sec)} / {format_timestamp_sec(tot_sec)}  "
                            "[A/D: -/+5s | F: +15s | Space: Pause | Q: Quit]"
                        )
                        cv2.rectangle(display, (8, fh - 36), (620, fh - 8), (15, 15, 15), -1)
                        cv2.putText(
                            display,
                            bar_txt,
                            (14, fh - 16),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.52,
                            (255, 255, 255),
                            1,
                        )

                    last_display = display

            if show_window and last_display is not None:
                shown = last_display.copy()
                if paused:
                    cv2.putText(
                        shown,
                        "PAUSED (Space to resume)",
                        (fw // 2 - 150, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 235, 255),
                        2,
                    )
                if max_display_width > 0 and shown.shape[1] > max_display_width:
                    scale = float(max_display_width) / shown.shape[1]
                    shown = cv2.resize(
                        shown,
                        (max_display_width, int(shown.shape[0] * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                cv2.imshow(win_name, shown)
                key = cv2.waitKey(20 if paused else 1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    cap.release()
                    if sentry:
                        sentry.close()
                    cv2.destroyAllWindows()
                    return
                elif key == ord(" ") and is_file:
                    paused = not paused
                elif is_file and total_frames > 0:
                    cur_f = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    if key in (ord("d"), ord("D"), 83):
                        seek_request["frame"] = cur_f + int(video_fps * 5)
                    elif key in (ord("f"), ord("F")):
                        seek_request["frame"] = cur_f + int(video_fps * 15)
                    elif key in (ord("a"), ord("A"), 81):
                        seek_request["frame"] = cur_f - int(video_fps * 5)

        cap.release()
        time.sleep(1.0)


def main():
    parser = argparse.ArgumentParser(description="Campus Parking LPR Service")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--camera", default=None, help="Run a single camera ID")
    parser.add_argument("--local-only", action="store_true",
                        help="Keep live recognition, preview, and logs local")
    parser.add_argument("--video", type=Path, help="Use a local video for the selected camera")
    args = parser.parse_args()
    if args.video and (not args.camera or not args.video.is_file()):
        parser.error("--video requires --camera and an existing video file")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.local_only or args.video:
        cfg.setdefault("api", {})["mode"] = "local"

    cameras = cfg.get("cameras", [])
    if args.camera:
        cameras = [c for c in cameras if c.get("id") == args.camera]
        if args.video and cameras:
            cameras[0] = {**cameras[0], "url": str(args.video.resolve()), "roi": []}
    else:
        cameras = [c for c in cameras if c.get("enabled", False)]

    if not cameras:
        print("No matching or enabled cameras found in config.yaml.")
        return
    for cam in cameras:
        try:
            build_source(cam)
        except ValueError as exc:
            parser.error(str(exc))

    if len(cameras) == 1:
        process_camera(cameras[0], cfg)
    else:
        threads = []
        for cam in cameras:
            t = threading.Thread(target=process_camera, args=(cam, cfg), daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()


if __name__ == "__main__":
    main()
