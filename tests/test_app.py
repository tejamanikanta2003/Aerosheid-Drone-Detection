import base64
from io import BytesIO
import unittest

from PIL import Image

from app import create_app
from aerosheid.pipeline import SurveillancePipeline


class StubVision:
    def __init__(self):
        self.sources = []

    def detect(self, image, source):
        if image is not None:
            self.sources.append(source)
        return []

    def classify(self, image):
        return "unknown", "unknown", 0.0


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.vision = StubVision()
        self.pipeline = SurveillancePipeline(vision=self.vision)
        self.app = create_app(self.pipeline)
        self.client = self.app.test_client()

    def test_dashboard_and_status_endpoint(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(
            self.client.get("/api/status").json,
            {"status": "online", "latest": None},
        )

    def test_ingest_broadcasts_sensor_observation(self):
        socket_client = self.app.extensions["socketio"].test_client(self.app)
        response = self.client.post(
            "/api/observations",
            json={
                "track_id": "DR-1",
                "position": {"latitude": 37.635, "longitude": -122.37},
                "detections": [{"label": "drone", "confidence": 0.95}],
            },
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json["threat_level"], "medium")
        self.assertEqual(self.client.get("/api/status").json["latest"]["track_id"], "DR-1")
        self.assertEqual(socket_client.get_received()[0]["name"], "observation")
        socket_client.disconnect()

    def test_invalid_payload_is_rejected(self):
        response = self.client.post("/api/observations", json={"rgb_image": "not base64!"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.json)

    def test_rgb_and_thermal_frames_reach_the_detection_pipeline(self):
        image_bytes = BytesIO()
        Image.new("RGB", (2, 2)).save(image_bytes, format="PNG")
        encoded = base64.b64encode(image_bytes.getvalue()).decode("ascii")

        response = self.client.post(
            "/api/observations",
            json={"rgb_image": encoded, "thermal_image": encoded},
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(self.vision.sources, ["rgb", "thermal"])


if __name__ == "__main__":
    unittest.main()
