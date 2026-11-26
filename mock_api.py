"""
Mock API for testing the LPR service before the real API is ready.
Prints every event and saves the plate image to mock_received/.

Run:  python mock_api.py          (listens on http://localhost:8000)
"""

import base64
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

os.makedirs("mock_received", exist_ok=True)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path not in ("/api/plate-events", "/api/camera-status"):
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/plate-events":
            img = body.pop("plate_image_b64", None)
            body.pop("frame_image_b64", None)
            if img:
                path = f"mock_received/{body['event_id']}.jpg"
                with open(path, "wb") as f:
                    f.write(base64.b64decode(img))
                body["plate_image_saved"] = path
            print("EVENT ", json.dumps(body, indent=2))
        else:
            print("STATUS", json.dumps(body))
        self.send_response(201)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok": true}')

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("Mock API on http://localhost:8000  (Ctrl+C to stop)")
    HTTPServer(("localhost", 8000), Handler).serve_forever()
