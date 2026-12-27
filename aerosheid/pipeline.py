import os
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from time import monotonic

import numpy as np
from sklearn.ensemble import IsolationForest


@dataclass
class Detection:
    label: str
    confidence: float
    source: str = "rgb"
    classification: str = "unknown"
    model_id: str = "unknown"


class VisionModels:
    def __init__(self):
        self._detector = None
        self._classifier = None
        self._classifier_transform = None
        self._classifier_classes = ("drone", "bird")

    def _load_detector(self):
        if self._detector is None:
            from ultralytics import YOLO

            self._detector = YOLO(os.getenv("YOLO_MODEL", "yolov8n.pt"))
        return self._detector

    def _load_classifier(self):
        if self._classifier is None:
            weights_path = os.getenv("DRONE_CLASSIFIER_WEIGHTS")
            if not weights_path or not Path(weights_path).is_file():
                return None

            import torch
            from torchvision import models, transforms

            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
            classes = checkpoint.get("classes", self._classifier_classes)
            if len(classes) < 2 or not {"bird", "drone"}.issubset(
                {str(label).split(":")[0] for label in classes}
            ):
                raise ValueError("ResNet-50 checkpoint must include bird and drone classes")
            model = models.resnet50(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
            model.load_state_dict(checkpoint.get("state_dict", checkpoint))
            model.eval()
            self._classifier_classes = tuple(classes)
            self._classifier = model
            self._classifier_transform = transforms.Compose(
                [
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                    ),
                ]
            )
        return self._classifier

    def detect(self, image, source):
        if image is None:
            return []
        results = self._load_detector()(image, verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                label = result.names[int(box.cls[0])]
                coordinates = [int(value) for value in box.xyxy[0].tolist()]
                crop = image.crop(tuple(coordinates)) if hasattr(image, "crop") else image
                classification, model_id, _ = self.classify(crop)
                if classification == "unknown" and str(label).lower() in {"drone", "bird"}:
                    classification = str(label).lower()
                detections.append(
                    Detection(
                        label=label,
                        confidence=float(box.conf[0]),
                        source=source,
                        classification=classification,
                        model_id=model_id,
                    )
                )
        return detections

    def classify(self, image):
        if image is None:
            return "unknown", "unknown", 0.0
        model = self._load_classifier()
        if model is None:
            return "unknown", "unknown", 0.0

        import torch

        tensor = self._classifier_transform(image.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            probabilities = torch.softmax(model(tensor), dim=1)[0]
        index = int(probabilities.argmax())
        model_label = str(self._classifier_classes[index])
        classification, _, model_id = model_label.partition(":")
        return (
            classification,
            model_id or (classification if classification == "drone" else "unknown"),
            float(probabilities[index]),
        )


class BehaviorAnalyzer:
    def __init__(self):
        rng = np.random.default_rng(7)
        baseline = np.column_stack(
            (
                rng.normal(24, 8, 500).clip(0, 50),
                rng.normal(8, 5, 500).clip(0, 30),
                rng.uniform(0.1, 0.75, 500),
                rng.uniform(0, 120, 500),
            )
        )
        self.model = IsolationForest(contamination=0.08, random_state=7)
        self.model.fit(baseline)

    def analyze(self, data):
        features = (
            "speed_mps",
            "heading_variation_deg",
            "rf_signal_strength",
            "zone_dwell_seconds",
        )
        values = [
            float(data.get(key, 0)) for key in features
        ]
        if any(not np.isfinite(value) or value < 0 for value in values):
            raise ValueError("Flight behavior values must be finite and non-negative")
        if values[2] > 1:
            raise ValueError("RF signal strength must be between 0 and 1")
        if any(key not in data for key in features):
            return {"anomalous": False, "score": None, "available": False}
        prediction = int(self.model.predict([values])[0])
        return {
            "anomalous": prediction == -1,
            "score": float(self.model.decision_function([values])[0]),
            "available": True,
        }


class AirportGeofence:
    def __init__(self, polygon=None):
        if polygon is None:
            polygon = [
                [37.6200, -122.3900],
                [37.6200, -122.3500],
                [37.6500, -122.3500],
                [37.6500, -122.3900],
            ]
        if len(polygon) < 3 or any(len(point) != 2 for point in polygon):
            raise ValueError("Geofence must be a polygon of [latitude, longitude] points")
        self.polygon = polygon

    def contains(self, latitude, longitude):
        inside = False
        previous = self.polygon[-1]
        for current in self.polygon:
            y1, x1 = current
            y2, x2 = previous
            if (y1 > latitude) != (y2 > latitude) and longitude < (
                (x2 - x1) * (latitude - y1) / (y2 - y1) + x1
            ):
                inside = not inside
            previous = current
        return inside


class TrackManager:
    def __init__(self):
        self._tracks = {}
        self._next_id = 1
        self._lock = Lock()

    def identify(self, position, preferred_id=None):
        if "latitude" not in position or "longitude" not in position:
            return str(preferred_id) if preferred_id else "untracked"
        latitude, longitude = float(position["latitude"]), float(position["longitude"])
        now = monotonic()
        with self._lock:
            self._tracks = {
                track_id: track
                for track_id, track in self._tracks.items()
                if now - track["updated"] <= 60
            }
            track_id = str(preferred_id) if preferred_id else None
            if track_id is None:
                nearest_id, nearest_distance = None, 100.0
                for candidate_id, track in self._tracks.items():
                    distance = ((latitude - track["latitude"]) * 111_000) ** 2 + (
                        (longitude - track["longitude"])
                        * 111_000
                        * np.cos(np.radians(latitude))
                    ) ** 2
                    distance = float(np.sqrt(distance))
                    if distance <= nearest_distance:
                        nearest_id, nearest_distance = candidate_id, distance
                track_id = nearest_id or f"AUTO-{self._next_id:04d}"
                if nearest_id is None:
                    self._next_id += 1
            self._tracks[track_id] = {
                "latitude": latitude,
                "longitude": longitude,
                "updated": now,
            }
            return track_id


class SurveillancePipeline:
    def __init__(self, vision=None, geofence=None):
        self.vision = vision or VisionModels()
        configured_polygon = os.getenv("AIRPORT_GEOFENCE")
        if geofence is None and configured_polygon:
            import json

            geofence = AirportGeofence(json.loads(configured_polygon))
        self.geofence = geofence or AirportGeofence()
        self.behavior = BehaviorAnalyzer()
        self.tracks = TrackManager()

    def process(self, observation, rgb_image=None, thermal_image=None):
        if not isinstance(observation, dict):
            raise ValueError("Observation must be an object")
        position = observation.get("position", {})
        if not isinstance(position, dict):
            raise ValueError("Position must be an object containing latitude and longitude")
        raw_detections = observation.get("detections", [])
        if not isinstance(raw_detections, list):
            raise ValueError("Detections must be a list")
        detections = []
        for source, image in (("rgb", rgb_image), ("thermal", thermal_image)):
            detections.extend(self.vision.detect(image, source))
        for item in raw_detections:
            if not isinstance(item, dict) or "label" not in item:
                raise ValueError("Each detection must be an object with a label")
            confidence = float(item.get("confidence", 0.0))
            if not np.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("Detection confidence must be between 0 and 1")
            detections.append(
                Detection(
                    label=str(item["label"]),
                    confidence=confidence,
                    source=str(item.get("source", "rgb")),
                    classification=str(item.get("classification", "unknown")),
                    model_id=str(item.get("model_id", "unknown")),
                )
            )
        for detection in detections:
            if detection.label.lower() in {"drone", "bird"} and detection.classification == "unknown":
                detection.classification = detection.label.lower()
        behavior = self.behavior.analyze(observation)
        inside_geofence = False
        if "latitude" in position and "longitude" in position:
            latitude, longitude = float(position["latitude"]), float(position["longitude"])
            if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                raise ValueError("Position is outside valid latitude/longitude ranges")
            inside_geofence = self.geofence.contains(latitude, longitude)
        track_id = self.tracks.identify(position, observation.get("track_id"))
        radar_confidence = float(observation.get("radar_confidence", 0))
        if not np.isfinite(radar_confidence) or not 0 <= radar_confidence <= 1:
            raise ValueError("Radar confidence must be between 0 and 1")

        drone_detections = [
            item
            for item in detections
            if item.classification == "drone" or item.label.lower() == "drone"
        ]
        score = 0
        if drone_detections:
            score += 20 + round(15 * max(item.confidence for item in drone_detections))
        if behavior["anomalous"] and drone_detections:
            score += 25
        if float(observation.get("rf_signal_strength", 0)) >= 0.75 and drone_detections:
            score += 10
        if radar_confidence >= 0.7 and drone_detections:
            score += 10
        if drone_detections and (
            observation.get("adsb_present") is False or observation.get("adsb_match") is False
        ):
            score += 10
        if drone_detections and inside_geofence:
            score += 15

        threat_level = "high" if score >= 70 else "medium" if score >= 40 else "low"
        return {
            "track_id": str(track_id),
            "timestamp": observation.get("timestamp"),
            "detections": [asdict(item) for item in detections],
            "behavior": behavior,
            "sensors": {
                key: observation.get(key)
                for key in (
                    "radar_confidence",
                    "rf_signal_strength",
                    "adsb_present",
                    "adsb_match",
                )
            },
            "position": position,
            "inside_geofence": inside_geofence,
            "threat_score": min(score, 100),
            "threat_level": threat_level,
        }
