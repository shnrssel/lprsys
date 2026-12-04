"""SENTRY 1.1.0 device integration for lanes initiated by the LPR camera."""

import datetime as dt
import json
import math
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from urllib.parse import urlsplit

import requests


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


class SentryClient:
    def __init__(self, db_path, api_cfg, camera):
        self.base_url = os.getenv(api_cfg.get("base_url_env", "SENTRY_BASE_URL"), "").rstrip("/")
        url = urlsplit(self.base_url)
        if (not url.hostname or url.path or url.username or url.query or url.fragment
                or (url.scheme != "https" and not (
                    url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1")
                ))):
            raise ValueError("SENTRY base URL must be an HTTPS origin or a loopback HTTP origin")
        device = camera.get("sentry", {})
        if device.get("initiates_attempts") is not True:
            raise ValueError("SENTRY requires an explicitly configured LPR-initiated lane")
        if device.get("car_only") is not True:
            raise ValueError("SENTRY requires a car-only camera feed until vehicle type can be verified")
        self.producer = device.get("producer_id", "")
        self.lane = {
            "checkpoint_id": device.get("checkpoint_id", ""),
            "lane_id": device.get("lane_id", ""),
            "direction": camera.get("direction", ""),
        }
        if (not re.fullmatch(r"[a-z0-9][a-z0-9_-]{2,63}", self.producer)
                or not all(re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}", self.lane[name])
                           for name in ("checkpoint_id", "lane_id"))
                or self.lane["direction"] not in ("entry", "exit")):
            raise ValueError("SENTRY requires a registered producer, checkpoint, lane, and direction")
        key = os.getenv(device.get("device_key_env", "SENTRY_DEVICE_KEY"), "")
        if not key.startswith(f"sdk1.{self.producer}.") or not key.rsplit(".", 1)[-1]:
            raise ValueError("Set the SENTRY device key for the configured producer")
        self.headers = {"Authorization": f"Bearer {key}"}
        self.timeout = api_cfg.get("timeout_sec", 5)
        self.max_registration_age = float(api_cfg.get("max_registration_age_sec", 10))
        if not math.isfinite(self.max_registration_age) or self.max_registration_age <= 0:
            raise ValueError("SENTRY max_registration_age_sec must be positive and finite")
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS observations (
                    event_id TEXT NOT NULL UNIQUE,
                    attempt_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'register',
                    receipt_closes_at TEXT,
                    diagnostic TEXT
                )
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(observations)")}
            if "retry_at" not in columns:
                db.execute("ALTER TABLE observations ADD COLUMN retry_at REAL NOT NULL DEFAULT 0")
            if "retries" not in columns:
                db.execute("ALTER TABLE observations ADD COLUMN retries INTEGER NOT NULL DEFAULT 0")
        self.boot_id = str(uuid.uuid4())
        self.started = time.monotonic()
        self.sequence = 0
        self.status = "offline"
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def enqueue(self, event):
        event_id, attempt_id = str(uuid.uuid4()), str(uuid.uuid4())
        payload = {
            **self.lane, "event_id": event_id, "attempt_id": attempt_id,
            "schema_version": "1.0.0", "kind": "lpr", "source_id": self.producer,
            "occurred_at": utc_now().isoformat(), "plate": event["plate"],
            "confidence": event["confidence"],
        }
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute("INSERT INTO observations (event_id, attempt_id, payload) VALUES (?, ?, ?)",
                       (event_id, attempt_id, json.dumps(payload)))

    def close(self):
        self.stop.set()
        self.worker.join(timeout=self.timeout)

    def _post(self, session, path, payload, expected):
        try:
            response = session.post(self.base_url + path, json=payload, headers=self.headers,
                                    timeout=self.timeout, allow_redirects=False)
        except requests.RequestException as exc:
            return "uncertain", {}, type(exc).__name__
        try:
            body = response.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        meta = body.get("meta") or {}
        error = body.get("error") or {}
        details = error.get("details") if isinstance(error, dict) else None
        detail = details[0] if isinstance(details, list) and details else {}
        # Only log HTTP status and machine-readable identifiers from the backend.
        identifiers = [
            error.get("code") if isinstance(error, dict) else None,
            detail.get("code") if isinstance(detail, dict) else None,
            meta.get("request_id") if isinstance(meta, dict) else None,
        ]
        diagnostic = f"HTTP {response.status_code}" + "".join(
            f" {value}" for value in identifiers
            if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value)
        )
        if (response.status_code == expected and body.get("ok") is True
                and isinstance(body.get("data"), dict)):
            return "accepted", body["data"], diagnostic
        if response.status_code >= 500 or response.status_code == 408 or response.ok:
            return "uncertain", {}, diagnostic
        if response.status_code == 409 and "ATTEMPT_NOT_OPEN" in identifiers[:2]:
            return "not_open", {}, diagnostic
        return "rejected", {}, diagnostic

    def _heartbeat(self, session):
        self.sequence += 1
        result, _, diagnostic = self._post(session, "/api/v1/devices/heartbeats", {
            "event_id": str(uuid.uuid4()), "schema_version": "1.0.0",
            "event_type": "device_heartbeat", "occurred_at": utc_now().isoformat(),
            "producer_id": self.producer, "correlation_id": None,
            "data": {"boot_id": self.boot_id, "sequence_number": self.sequence,
                     "status": self.status, "uptime_seconds": int(time.monotonic() - self.started)},
        }, 202)
        if result != "accepted":
            print(f"[SENTRY {self.producer}] heartbeat {result}: {diagnostic}")

    def _advance(self, db, session):
        row = db.execute("""
            SELECT event_id, attempt_id, payload, state, receipt_closes_at, retry_at, retries
            FROM observations
            WHERE state IN ('register', 'observe', 'register_uncertain', 'observe_uncertain')
            ORDER BY rowid LIMIT 1
        """).fetchone()
        if not row:
            return False
        event_id, attempt_id, serialized, state, receipt_closes_at, retry_at, retries = row
        if retry_at > time.time():
            return False
        payload = json.loads(serialized)
        if state == "register":
            occurred = dt.datetime.fromisoformat(payload["occurred_at"])
            if (utc_now() - occurred).total_seconds() >= self.max_registration_age:
                with db:
                    db.execute("""
                        UPDATE observations SET state='stale', diagnostic='Registration freshness window elapsed'
                        WHERE event_id=? AND state='register'
                    """, (event_id,))
                print(f"[SENTRY {self.producer}] skipped stale registration for event {event_id}")
                return True
        if receipt_closes_at and utc_now() >= dt.datetime.fromisoformat(
                receipt_closes_at.replace("Z", "+00:00")):
            with db:
                db.execute("UPDATE observations SET state='expired' WHERE event_id=?", (event_id,))
            print(f"[SENTRY {self.producer}] receipt window closed for event {event_id}")
            return True

        # A restart reconciles registration through the original observation.
        # Observation retries always load the same persisted payload.
        step = "register" if state == "register" else "observe"
        in_flight = step + "_uncertain"
        with db:
            claimed = db.execute("UPDATE observations SET state=? WHERE event_id=? AND state=?",
                                 (in_flight, event_id, state)).rowcount
        if not claimed:
            return True
        if step == "register":
            path = "/api/v1/lanes/attempts"
            payload = {
                **{key: payload[key] for key in self.lane}, "attempt_id": attempt_id,
                "vehicle_type": "car",
                "initiating_event": {"source_id": payload["source_id"], "event_id": event_id},
            }
        else:
            path = "/api/v1/lanes/events"
        result, data, diagnostic = self._post(session, path, payload, 202)
        next_state = step + "_" + result
        receipt = receipt_closes_at
        retry_at = 0
        if result == "accepted":
            if not self._matches_response(data, attempt_id, event_id, step):
                next_state, diagnostic = in_flight, diagnostic + " inconsistent receipt"
            elif step == "register":
                next_state, receipt = "observe", data["receipt_closes_at"]
        if next_state == in_flight:
            if step == "register":
                retry_at = time.time() + 1
            elif retries < 3:
                retry_at = time.time() + 2 ** retries
                retries += 1
                if receipt and retry_at >= dt.datetime.fromisoformat(
                        receipt.replace("Z", "+00:00")).timestamp():
                    next_state = "observe_unresolved"
            else:
                next_state = "observe_unresolved"
        with db:
            if next_state == "observe_accepted":
                db.execute("DELETE FROM observations WHERE event_id=?", (event_id,))
            else:
                db.execute("""
                    UPDATE observations
                    SET state=?, receipt_closes_at=?, diagnostic=?, retry_at=?, retries=?
                    WHERE event_id=?
                """, (next_state, receipt, diagnostic, retry_at, retries, event_id))
        if next_state not in ("observe", "observe_accepted"):
            print(f"[SENTRY {self.producer}] {next_state} for event {event_id}: {diagnostic}")
        return True

    @staticmethod
    def _matches_response(data, attempt_id, event_id, state):
        if data.get("attempt_id") != attempt_id:
            return False
        if state == "observe":
            return data.get("event_id") == event_id
        try:
            receipt = dt.datetime.fromisoformat(data["receipt_closes_at"].replace("Z", "+00:00"))
            return receipt.tzinfo is not None
        except (AttributeError, KeyError, ValueError, TypeError):
            return False

    def _run(self):
        next_heartbeat = 0
        with requests.Session() as session, closing(sqlite3.connect(self.db_path)) as db:
            while not self.stop.is_set():
                now = time.monotonic()
                if now >= next_heartbeat:
                    self._heartbeat(session)
                    next_heartbeat = now + 60
                if not self._advance(db, session):
                    self.stop.wait(0.25)
