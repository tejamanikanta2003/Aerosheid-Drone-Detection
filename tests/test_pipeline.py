import unittest

from aerosheid.pipeline import AirportGeofence, BehaviorAnalyzer, SurveillancePipeline


class StubVision:
    def detect(self, image, source):
        return []

    def classify(self, image):
        return "unknown", "unknown", 0.0


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = SurveillancePipeline(vision=StubVision())

    def test_drone_sensor_fusion_marks_geofence_intrusion_high(self):
        result = self.pipeline.process(
            {
                "track_id": "DR-7",
                "position": {"latitude": 37.635, "longitude": -122.37},
                "speed_mps": 30,
                "heading_variation_deg": 40,
                "rf_signal_strength": 0.9,
                "radar_confidence": 0.8,
                "zone_dwell_seconds": 180,
                "adsb_present": False,
                "detections": [{"label": "drone", "confidence": 0.9}],
            }
        )

        self.assertTrue(result["inside_geofence"])
        self.assertEqual(result["threat_level"], "high")
        self.assertGreaterEqual(result["threat_score"], 70)
        self.assertEqual(result["track_id"], "DR-7")

    def test_bird_is_not_escalated_as_drone(self):
        result = self.pipeline.process(
            {
                "position": {"latitude": 37.635, "longitude": -122.37},
                "speed_mps": 25,
                "heading_variation_deg": 10,
                "rf_signal_strength": 0.2,
                "zone_dwell_seconds": 20,
                "detections": [{"label": "bird", "confidence": 0.95}],
            }
        )

        self.assertEqual(result["detections"][0]["classification"], "bird")
        self.assertEqual(result["threat_score"], 0)
        self.assertEqual(result["threat_level"], "low")

    def test_geofence_respects_configured_polygon(self):
        fence = AirportGeofence([[0, 0], [0, 2], [2, 2], [2, 0]])

        self.assertTrue(fence.contains(1, 1))
        self.assertFalse(fence.contains(3, 1))

    def test_invalid_signal_and_detection_confidence_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "RF signal"):
            self.pipeline.process({"rf_signal_strength": 1.2})
        with self.assertRaisesRegex(ValueError, "Detection confidence"):
            self.pipeline.process({"detections": [{"label": "drone", "confidence": 2}]})
        with self.assertRaisesRegex(ValueError, "Radar confidence"):
            self.pipeline.process({"radar_confidence": -0.1})

    def test_observations_nearby_receive_a_stable_generated_track_id(self):
        first = self.pipeline.process(
            {"position": {"latitude": 37.635, "longitude": -122.37}}
        )
        second = self.pipeline.process(
            {"position": {"latitude": 37.6351, "longitude": -122.3701}}
        )

        self.assertEqual(first["track_id"], second["track_id"])
        self.assertTrue(first["track_id"].startswith("AUTO-"))

    def test_isolation_forest_flags_extreme_flight_behavior(self):
        analyzer = BehaviorAnalyzer()

        result = analyzer.analyze(
            {
                "speed_mps": 140,
                "heading_variation_deg": 160,
                "rf_signal_strength": 1.0,
                "zone_dwell_seconds": 900,
            }
        )

        self.assertTrue(result["anomalous"])


if __name__ == "__main__":
    unittest.main()
