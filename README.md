# LPR Live Tracking: Campus Parking Lots

Hikvision IP cameras (RTSP) → YOLOv8n plate detector (GPU) → ByteTrack → PaddleOCR → **API**

## Files
| File | Purpose |
|---|---|
| `lpr_service.py` | Main service. One process per camera, all on the same GPU |
| `config.yaml` | Cameras, model, OCR, API settings. |
| `mock_api.py` | Fake API for testing before the real one is ready |
| `models/best.pt` | YOLOv8n from `Results2/YOLOv8n_LicensePlate/weights/best.pt` (70/20/10, preprocessed, mAP50 0.971) |

## 1. Setup (GPU PC)
1. Install Python 3.10 or 3.11 and the NVIDIA driver.
2. Install PyTorch with CUDA first (pick your CUDA version at pytorch.org), then:
   ```
   pip install -r requirements.txt
   ```
3. Check the GPU: `python -c "import torch; print(torch.cuda.get_device_name(0))"`
4. Put `best.pt` in `models/`.

## 2. Hikvision cameras
RTSP is on by default on Hikvision (port 554). In each camera's web page (or the NVR):
- **Video settings**: main stream **H.264** (H.265 is heavier to decode and can fail in OpenCV), 1080p, 15 fps is enough.
- **Image / exposure settings**: fast shutter (1/500 or faster) so moving plates are not blurred.
- Create a separate **viewer/operator user** for the system instead of using `admin`.

Test each feed in VLC first (Media > Open Network Stream):
```
rtsp://USER:PASS@CAMERA_IP:554/Streaming/Channels/101
```
`101` = channel 1 main stream, `102` = sub stream. For an NVR use the NVR IP: channel 3 main = `301`.

Add the cameras to `config.yaml` (`ip`, `channel`, `stream`, `lot`, `direction`). Passwords with `@ # :` are handled automatically.
Keep passwords out of the file by using `password: $CAM_PASS` and setting the environment variable:
```
set CAM_PASS=yourpassword        (Windows)
export CAM_PASS=yourpassword     (Linux)
```

## 3. Run
```
python mock_api.py          # terminal 1, only until the real API is ready
python lpr_service.py       # terminal 2, all enabled cameras
python lpr_service.py --camera lot-a-entry   # one camera only
```
Set `output.show_window: true` to see live previews.

To test with the included `test_video.avi`, run this from the project directory:

```
python lpr_service.py --camera test-video
```

The test source plays once and exits at the end of the clip. It uses the
configured API and output paths. To keep test events local, set
`api.enabled: false` before running it.

## 4. API contract (what the service sends)
The API just needs to accept these two POST requests and return any 2xx status.
If `api_key` is set, every request has `Authorization: Bearer <api_key>`.

### `POST /api/plate-events`: one per vehicle
```json
{
  "event_id": "0ff54b4e-565b-4995-8f71-f7e1d72c5b04",
  "plate": "NAH4748",
  "plate_display": "NAH 4748",
  "valid_format": true,
  "ocr_confidence": 0.95,
  "detection_confidence": 0.887,
  "reads": 3,
  "camera_id": "lot-a-entry",
  "lot": "Parking Lot A",
  "direction": "entry",
  "timestamp": "2026-11-22T18:51:52+08:00",
  "first_seen": "2026-11-22T18:51:51+08:00",
  "last_seen": "2026-11-22T18:51:52+08:00",
  "plate_image_b64": "<base64 JPEG of the plate crop>"
}
```
| Field | Notes |
|---|---|
| `event_id` | Unique. Make it a unique key in the database: if the API was slow, a queued event can be resent, so ignore duplicates |
| `plate` | No spaces, uppercase. Use this for matching |
| `valid_format` | `false` = OCR read something that is not a PH plate pattern. Flag for manual review |
| `direction` | `entry` / `exit` from the camera config. Match entry and exit by `plate` to get parking duration |
| `frame_image_b64` | Only when `send_frame_image: true` |

### `POST /api/camera-status`: heartbeat every 30 s per camera
```json
{"camera_id": "lot-a-entry", "lot": "Parking Lot A", "direction": "entry",
 "online": true, "fps": 14.8, "active_tracks": 1, "timestamp": "2026-11-22T18:52:20+08:00"}
```
No heartbeat for over 60 s = the service or the PC is down.

### Staging setup

Set `api.enabled: true` and supply the staging endpoint URLs. HTTP is suitable
for the local mock. Use HTTPS for staging and production. The service accepts
literal URLs or environment-variable references:

```yaml
  event_url: $LPR_EVENT_URL
  status_url: $LPR_STATUS_URL
  api_key: $LPR_API_KEY
```

Ask the backend team to confirm both request schemas above, the bearer token,
and the request size limit with base64 images enabled. For duplicate
`event_id` values, return a 2xx response after finding the existing record.
Treat events with `valid_format: false` as review candidates before using them
for automatic parking records.

Run `python lpr_service.py --camera test-video` with staging settings. Check
that staging stores an event under its `event_id` and receives a heartbeat
from `test-video`. Simulate a temporary outage and confirm that the backend
stores queued events once it recovers, with one row per event ID.

### If the API is down

Events are saved to `pending/<camera_id>.sqlite3` before sending. Transport
errors, HTTP 401, 403, 408, 425, 429, and 5xx responses are retried after
`api.retry_every_sec` (30 seconds by default). Other non-2xx responses leave
the event in the queue database with its HTTP code in `rejected_status` for
inspection. The worker continues sending other events. Heartbeats are sent
once per interval and are not queued.

Existing `pending/<camera_id>.jsonl` events are imported on startup and the
original file is archived with a `.migrated` suffix.
Every event is also written to `logs/plates_log.csv` with a snapshot in `snapshots/`.

## 5. What to edit
| Change | Where |
|---|---|
| API URLs, key, images on/off | `config.yaml` → `api` |
| Field names sent to the API | `lpr_service.py` → `finalize()` → `event = {...}` |
| Add/remove cameras | `config.yaml` → `cameras` |
| Fine-tuned PaddleOCR (when ready) | `config.yaml` → `ocr.rec_model_dir` |
| Plate formats | `lpr_service.py` → `PLATE_PATTERNS` |
| Too many missed plates | lower `model.conf`, lower `ocr.min_conf` |
| Wrong plates sent | raise `ocr.min_votes` or `ocr.min_conf` |
| Same car sent twice | raise `tracking.cooldown_sec` |
| GPU OCR | install `paddlepaddle-gpu`, set `ocr.use_gpu: true` |

## Troubleshooting
| Problem | Fix |
|---|---|
| `cannot connect` | Check IP/password in VLC first; PC and cameras must be on the same network/VLAN |
| Grey or smeared frames | Already forced to RTSP over TCP. Set the camera to H.264 |
| Video lags behind real time | Already handled: only the latest frame is processed. Use `stream: sub` if the GPU is overloaded |
| `no CUDA GPU found` | Reinstall PyTorch with the CUDA build |
| Plates detected but not read | Plate too small: zoom the camera or move it closer (`min_plate_width`) |
