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
configured output paths. Leave the legacy webhook URL blank for local-only use.

## 4. SENTRY 1.1.0 integration

For a live camera demo without backend traffic, run this from the checkout:

```powershell
python lpr_service.py --camera main_gate_entry --local-only
```

This keeps the live video preview, CSV, and snapshots available even without
SENTRY credentials or a reachable backend. The camera still needs to be
reachable from the computer running the demo.

If the camera is unavailable, add `--video "C:/path/to/test_video.avi"` to
the same command. Video overrides run locally and scan the whole frame.

The default `api.mode: legacy` uses the existing single-URL webhook
(`api.url`). Set `api.mode: sentry` for a registered lane where the LPR
camera initiates attempts.

1. Set `SENTRY_BASE_URL` to the backend origin, without `/api/v1`. The
   handoff gives `http://127.0.0.1:8765` for a local backend dev stack.
2. Under the camera's `sentry` section, set `initiates_attempts: true`,
   `producer_id`, `checkpoint_id`, and `lane_id` using the backend's
   registered values. Keep the camera's `direction` consistent with the
   lane. Configure the environment variable named by `device_key_env`
   (default `SENTRY_DEVICE_KEY`) with that producer's device key.
   Set `car_only: true` only for a feed confirmed to contain cars exclusively.
   Mixed-traffic feeds need a reliable vehicle-type signal before SENTRY
   can be enabled. RFID devices initiate motorcycle attempts.
3. Run the configured camera. Local video inputs send SENTRY requests
   only when `api.allow_video_files: true`. Use that setting for a
   controlled mock or development test.

The service sends device heartbeats every 60 seconds. For each confirmed
plate, it registers the attempt at `/api/v1/lanes/attempts` and submits the
matching observation to `/api/v1/lanes/events` within the returned receipt
window. CSV logs and snapshots remain local. The gate device owns passage
confirmation.

SENTRY work is persisted under `pending/sentry/<camera_id>.sqlite3`.
After an uncertain registration, the client probes with the original
observation and attempt ID. It never replays the registration. After an
uncertain observation write, the client retries the identical body with
1, 2, and 4 second backoff within the known receipt window. If registration
did not provide a receipt timestamp, only that bounded probe sequence is
available. An `ATTEMPT_NOT_OPEN` response is retained for inspection.
A fresh attempt requires a fresh confirmed read. Rejected, expired, and
unresolved records retain their state and available diagnostics.
Pending reads older than `api.max_registration_age_sec` (10 seconds by
default) are marked stale before they can open a new attempt. This is a
local safeguard. Confirm the appropriate cutoff during the joint lane test.

## 5. What to edit
| Change | Where |
|---|---|
| API mode and connection settings | `config.yaml` → `api` |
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
