import base64
import binascii
import json
from collections import deque
from io import BytesIO
from threading import Lock

from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO
from PIL import Image, UnidentifiedImageError

from aerosheid.pipeline import SurveillancePipeline


def create_app(pipeline=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    socketio = SocketIO(app, async_mode="threading", cors_allowed_origins=[])
    pipeline = pipeline or SurveillancePipeline()
    recent_observations = deque(maxlen=100)
    observations_lock = Lock()

    @app.get("/")
    def dashboard():
        return render_template("index.html")

    @app.get("/api/status")
    def status():
        with observations_lock:
            latest = recent_observations[-1] if recent_observations else None
        return jsonify({"status": "online", "latest": latest})

    @app.post("/api/observations")
    def ingest_observation():
        observation = request.get_json(silent=True)
        if not isinstance(observation, dict):
            return jsonify({"error": "Expected a JSON observation"}), 400
        try:
            rgb_image = decode_image(observation.pop("rgb_image", None))
            thermal_image = decode_image(observation.pop("thermal_image", None))
            result = pipeline.process(observation, rgb_image, thermal_image)
        except (ValueError, TypeError, KeyError, binascii.Error, UnidentifiedImageError):
            return jsonify({"error": "Invalid observation payload"}), 400
        with observations_lock:
            recent_observations.appendleft(result)
        socketio.emit("observation", result)
        return jsonify(result), 201

    app.extensions["socketio"] = socketio
    return app


def decode_image(encoded):
    if encoded is None:
        return None
    if not isinstance(encoded, str) or len(encoded) > 8 * 1024 * 1024:
        raise ValueError("Image must be base64 text under 8 MiB")
    if encoded.startswith("data:"):
        try:
            encoded = encoded.split(",", 1)[1]
        except IndexError as exc:
            raise ValueError("Invalid image data URL") from exc
    try:
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(BytesIO(raw)) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("Image exceeds the 16-megapixel limit")
            return image.convert("RGB")
    except (binascii.Error, UnidentifiedImageError) as exc:
        raise ValueError("Image must be valid base64-encoded image data") from exc


app = create_app()
socketio = app.extensions["socketio"]


if __name__ == "__main__":
    socketio.run(
        app,
        host="127.0.0.1",
        port=5000,
        debug=False,
        allow_unsafe_werkzeug=True,
    )
