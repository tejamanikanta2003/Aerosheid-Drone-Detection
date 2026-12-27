# Aerosheid Drone Detection

A real-time airport airspace monitoring prototype. It combines YOLOv8 RGB/thermal object detection, a local ResNet-50 drone/bird and drone-model classifier, Isolation Forest flight-behavior anomaly detection, airport geofencing, and radar/RF/ADS-B observations into Low, Medium, and High threat scores. The Flask/Socket.IO dashboard shows tracks, sensor readings, alerts, and a radar overview.

## Run

Use Python 3.10 or newer. Install the pinned dependencies and start the dashboard:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000` and select **Run demo detection** to exercise the dashboard without sensor hardware or model weights. The built-in Werkzeug server is for local development only; deploy behind a production WSGI server for shared or public use. Model inference is lazy; the demo still works when weights are not configured.

## Vision models

YOLOv8 loads `yolov8n.pt` on the first RGB or thermal image by default. Set `YOLO_MODEL` to a local YOLOv8 checkpoint path to use a model trained on airport imagery and avoid the default checkpoint download.

ResNet-50 classification is enabled by setting `DRONE_CLASSIFIER_WEIGHTS` to a local PyTorch checkpoint. The checkpoint must contain a `state_dict` and an ordered `classes` list. Include `bird` and `drone` labels; drone identification labels can be represented as `drone:<model-name>` (for example, `drone:DJI-Mavic`). Train and validate custom weights on representative, labeled data before deployment. Without the checkpoint, detections retain their detector label and model identification is reported as unknown.

Set `AIRPORT_GEOFENCE` to a JSON polygon of `[latitude, longitude]` pairs to replace the example San Francisco airport boundary, for example:

```sh
export AIRPORT_GEOFENCE='[[37.62,-122.39],[37.62,-122.35],[37.65,-122.35],[37.65,-122.39]]'
```

Threat scores combine drone confidence, Isolation Forest flight anomalies, RF strength, radar confidence, ADS-B absence/mismatch, and geofence presence. Scores below 40 are Low, 40–69 Medium, and 70 or higher High. These configurable prototype thresholds are not a substitute for operational validation.

## Sensor ingestion

`POST /api/observations` accepts JSON with a track ID, latitude/longitude, `speed_mps`, `heading_variation_deg`, `rf_signal_strength` (0–1), `radar_confidence` (0–1), `zone_dwell_seconds`, `adsb_present`, `adsb_match`, and optional detection objects (`label`, `confidence`, `source`, `classification`, `model_id`). Optional `rgb_image` and `thermal_image` values may be base64 image data or data URLs. Images are limited to 8 MiB encoded and 16 megapixels. Each accepted observation is returned as JSON, stored in the latest-100 observation queue, and broadcast over the Socket.IO `observation` event. `GET /api/status` returns the current service state and most recent observation.

## Tests

```sh
python -m unittest discover -s tests
```
