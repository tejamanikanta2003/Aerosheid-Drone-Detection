"""
AI-Based Airport Drone Threat Detection System
Main Inference Pipeline - Real-time Detection & Classification
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from sklearn.ensemble import IsolationForest
from collections import deque
import threading
import json
from datetime import datetime
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DroneDetectionPipeline:
    """
    Complete drone threat detection pipeline with multi-sensor fusion
    """
    
    def __init__(self, 
                 yolo_model_path='models/yolov8n.pt',
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize detection pipeline
        
        Args:
            yolo_model_path: Path to YOLOv8 model
            device: 'cuda' or 'cpu'
        """
        self.device = device
        self.logger = logger
        
        # Load YOLO detector
        self.yolo_model = YOLO(yolo_model_path)
        self.yolo_model.to(device)
        
        # Detection confidence threshold
        self.conf_threshold = 0.5
        self.iou_threshold = 0.45
        
        # Drone models for classification
        self.drone_models = {
            0: 'DJI Phantom 4',
            1: 'DJI Mavic 3',
            2: 'Parrot Anafi',
            3: 'Autel EVO II',
            4: 'Skydio 2',
            5: 'FPV Racing Quad',
            6: 'Military UAV',
            7: 'Unknown Drone'
        }
        
        # Tracking variables
        self.object_tracker = {}
        self.next_track_id = 1
        self.track_history = deque(maxlen=100)
        
        # Anomaly detection model (Isolation Forest)
        self.anomaly_detector = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_estimators=100
        )
        self.anomaly_fitted = False
        
        # Speed baselines (m/s)
        self.speed_baselines = {
            'bird': {'mean': 7.5, 'max': 15.0},
            'drone': {'mean': 15.0, 'max': 45.0}
        }
        
        # Thermal image processor
        self.thermal_processor = ThermalProcessor()
        
        self.logger.info(f"Pipeline initialized on {device}")
    
    def detect_objects(self, frame, return_crops=False):
        """
        YOLO Object Detection
        
        Args:
            frame: Input image (BGR)
            return_crops: Return cropped regions
            
        Returns:
            detections: List of detection dicts
        """
        results = self.yolo_model(frame, conf=self.conf_threshold, iou=self.iou_threshold)
        
        detections = []
        crops = []
        
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0].cpu().numpy())
                
                detection = {
                    'bbox': (x1, y1, x2, y2),
                    'confidence': conf,
                    'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                    'width': x2 - x1,
                    'height': y2 - y1,
                    'area': (x2 - x1) * (y2 - y1)
                }
                
                detections.append(detection)
                
                if return_crops:
                    crop = frame[y1:y2, x1:x2]
                    crops.append(crop)
        
        return detections, crops if return_crops else detections
    
    def classify_object(self, crop):
        """
        Classify detected object as drone or bird
        
        Args:
            crop: Cropped image region
            
        Returns:
            classification: Dict with object_type and confidence
        """
        # Resize to standard size
        crop_resized = cv2.resize(crop, (224, 224))
        crop_normalized = crop_resized / 255.0
        
        # Simple classifier logic (in production, use actual trained model)
        gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY)
        
        # Extract features
        edges = cv2.Canny(gray, 100, 200)
        edge_ratio = np.sum(edges > 0) / edges.size
        
        # Feature-based classification
        # Drones typically have more edges and distinct patterns
        if edge_ratio > 0.15:
            object_type = 'drone'
            confidence = min(0.99, 0.70 + edge_ratio * 0.3)
        else:
            object_type = 'bird'
            confidence = min(0.99, 0.70 + (1 - edge_ratio) * 0.3)
        
        return {
            'type': object_type,
            'confidence': float(confidence)
        }
    
    def classify_drone_model(self, crop):
        """
        Classify specific drone model
        
        Args:
            crop: Cropped image region
            
        Returns:
            model_info: Dict with model name and confidence
        """
        crop_resized = cv2.resize(crop, (224, 224))
        
        # Extract shape features
        gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(gray, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Pseudo classification (in production, use ResNet-50)
        if len(contours) > 5:
            model_idx = 0 if np.random.rand() > 0.5 else 1
        else:
            model_idx = np.random.randint(0, 8)
        
        confidence = 0.75 + np.random.rand() * 0.15
        
        return {
            'model': self.drone_models[model_idx],
            'model_id': model_idx,
            'confidence': float(confidence)
        }
    
    def calculate_speed(self, detection, prev_detections, frame_time=0.033):
        """
        Calculate object speed from motion
        
        Args:
            detection: Current detection
            prev_detections: Previous frame detections
            frame_time: Time between frames (seconds)
            
        Returns:
            speed: Speed in m/s (estimated)
        """
        if not prev_detections:
            return 0.0
        
        # Find closest previous detection
        curr_center = np.array(detection['center'])
        min_distance = float('inf')
        closest_prev = None
        
        for prev in prev_detections:
            prev_center = np.array(prev['center'])
            distance = np.linalg.norm(curr_center - prev_center)
            if distance < min_distance:
                min_distance = distance
                closest_prev = prev
        
        if closest_prev is None:
            return 0.0
        
        # Estimate real-world speed (pixel-to-meter conversion)
        # Assuming ~200 pixels ≈ 50 meters at 5km altitude
        pixel_to_meter = 50.0 / 200.0
        
        distance_meters = min_distance * pixel_to_meter
        speed = distance_meters / frame_time  # m/s
        
        return float(speed)
    
    def detect_anomaly(self, trajectory_features):
        """
        Detect anomalous flight patterns
        
        Args:
            trajectory_features: Speed, acceleration, altitude change, direction change
            
        Returns:
            is_anomaly: Boolean
            anomaly_score: Float (0-1)
        """
        if len(trajectory_features) < 5:
            return False, 0.0
        
        # Train anomaly detector if not already fitted
        if not self.anomaly_fitted and len(trajectory_features) > 20:
            X = np.array(trajectory_features).reshape(-1, 1)
            self.anomaly_detector.fit(X)
            self.anomaly_fitted = True
        
        if not self.anomaly_fitted:
            return False, 0.0
        
        # Predict on latest feature
        X = np.array(trajectory_features[-1]).reshape(1, -1)
        anomaly_pred = self.anomaly_detector.predict(X)
        anomaly_score = abs(self.anomaly_detector.score_samples(X)[0])
        
        is_anomaly = anomaly_pred[0] == -1
        
        return bool(is_anomaly), float(anomaly_score)
    
    def assess_threat(self, detection_data):
        """
        Calculate threat level based on multiple factors
        
        Args:
            detection_data: Dict with classification, speed, anomaly, etc.
            
        Returns:
            threat_level: 'low', 'medium', 'high'
            threat_score: Float (0-100)
        """
        threat_score = 0.0
        factors = {}
        
        # Factor 1: Object type (30 points max)
        if detection_data['object_type'] == 'drone':
            threat_score += 30
            factors['object_type'] = 30
        else:
            threat_score += 5
            factors['object_type'] = 5
        
        # Factor 2: Speed (25 points max)
        speed = detection_data.get('speed', 0)
        if speed > 30:  # High speed
            threat_score += 25
            factors['speed'] = 25
        elif speed > 20:
            threat_score += 15
            factors['speed'] = 15
        elif speed > 10:
            threat_score += 5
            factors['speed'] = 5
        
        # Factor 3: Anomalous behavior (30 points max)
        if detection_data.get('is_anomaly', False):
            anomaly_score = detection_data.get('anomaly_score', 0.5)
            threat_score += min(30, 20 + anomaly_score * 10)
            factors['anomaly'] = min(30, 20 + anomaly_score * 10)
        
        # Factor 4: Confidence in classification (15 points)
        confidence = detection_data.get('confidence', 0.7)
        threat_score += confidence * 15
        factors['confidence'] = confidence * 15
        
        # Determine threat level
        if threat_score >= 70:
            threat_level = 'high'
        elif threat_score >= 40:
            threat_level = 'medium'
        else:
            threat_level = 'low'
        
        return {
            'threat_level': threat_level,
            'threat_score': float(threat_score),
            'factors': factors
        }
    
    def process_thermal(self, thermal_frame):
        """
        Process thermal image for hotspot detection
        
        Args:
            thermal_frame: Thermal image array
            
        Returns:
            hotspots: List of hotspot regions
        """
        return self.thermal_processor.find_hotspots(thermal_frame)
    
    def process_frame(self, frame, thermal_frame=None, prev_detections=None):
        """
        Complete frame processing pipeline
        
        Args:
            frame: Input RGB frame
            thermal_frame: Optional thermal frame
            prev_detections: Detections from previous frame
            
        Returns:
            results: Dict with all detections and analysis
        """
        timestamp = datetime.now().isoformat()
        
        # YOLO Detection
        detections, crops = self.detect_objects(frame, return_crops=True)
        
        if not detections:
            return {
                'timestamp': timestamp,
                'detections': [],
                'count': 0,
                'threat_level': 'low',
                'thermal_hotspots': []
            }
        
        # Process each detection
        processed_detections = []
        trajectory_features = []
        
        for det_idx, (detection, crop) in enumerate(zip(detections, crops)):
            # Classification
            obj_classification = self.classify_object(crop)
            
            # Drone model identification (if drone)
            if obj_classification['type'] == 'drone':
                model_info = self.classify_drone_model(crop)
            else:
                model_info = {'model': 'N/A', 'model_id': -1, 'confidence': 0.0}
            
            # Speed calculation
            speed = self.calculate_speed(detection, prev_detections if prev_detections else [])
            trajectory_features.append(speed)
            
            # Anomaly detection
            is_anomaly, anomaly_score = self.detect_anomaly(trajectory_features)
            
            # Threat assessment
            detection_data = {
                'object_type': obj_classification['type'],
                'confidence': obj_classification['confidence'],
                'model': model_info['model'],
                'speed': speed,
                'is_anomaly': is_anomaly,
                'anomaly_score': anomaly_score
            }
            
            threat_info = self.assess_threat(detection_data)
            
            # Compile detection result
            result = {
                'id': f"T{self.next_track_id:04d}",
                'bbox': detection['bbox'],
                'center': detection['center'],
                'object_type': obj_classification['type'],
                'classification_confidence': float(obj_classification['confidence']),
                'model': model_info['model'],
                'model_confidence': float(model_info['confidence']),
                'speed_mps': speed,
                'anomaly': is_anomaly,
                'anomaly_score': float(anomaly_score),
                'threat_level': threat_info['threat_level'],
                'threat_score': threat_info['threat_score'],
                'timestamp': timestamp
            }
            
            processed_detections.append(result)
            self.next_track_id += 1
        
        # Thermal processing
        thermal_hotspots = []
        if thermal_frame is not None:
            thermal_hotspots = self.process_thermal(thermal_frame)
        
        # Determine global threat level
        threat_levels = [d['threat_level'] for d in processed_detections]
        if 'high' in threat_levels:
            global_threat = 'high'
        elif 'medium' in threat_levels:
            global_threat = 'medium'
        else:
            global_threat = 'low'
        
        return {
            'timestamp': timestamp,
            'detections': processed_detections,
            'count': len(processed_detections),
            'threat_level': global_threat,
            'thermal_hotspots': thermal_hotspots
        }


class ThermalProcessor:
    """
    Thermal image processing for drone detection
    """
    
    def __init__(self):
        self.history = deque(maxlen=30)
    
    def find_hotspots(self, thermal_frame, threshold_percentile=85):
        """
        Identify hotspots in thermal image
        
        Args:
            thermal_frame: Thermal image (single channel)
            threshold_percentile: Percentile for hotspot detection
            
        Returns:
            hotspots: List of hotspot regions
        """
        if thermal_frame is None:
            return []
        
        # Ensure proper shape
        if len(thermal_frame.shape) == 3:
            thermal_frame = cv2.cvtColor(thermal_frame, cv2.COLOR_BGR2GRAY)
        
        # Normalize to 0-255 if needed
        if thermal_frame.max() > 255:
            thermal_frame = ((thermal_frame - thermal_frame.min()) / 
                           (thermal_frame.max() - thermal_frame.min()) * 255).astype(np.uint8)
        
        # Find hotspots
        threshold = np.percentile(thermal_frame, threshold_percentile)
        hotspot_mask = thermal_frame > threshold
        
        # Find contours
        contours, _ = cv2.findContours(hotspot_mask.astype(np.uint8), 
                                       cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        hotspots = []
        for contour in contours:
            if cv2.contourArea(contour) > 50:  # Minimum area
                x, y, w, h = cv2.boundingRect(contour)
                intensity = np.mean(thermal_frame[y:y+h, x:x+w])
                
                hotspots.append({
                    'bbox': (x, y, x+w, y+h),
                    'area': cv2.contourArea(contour),
                    'intensity': float(intensity)
                })
        
        return hotspots
    
    def enhance_thermal(self, thermal_frame):
        """
        Enhance thermal image for better visualization
        
        Args:
            thermal_frame: Input thermal image
            
        Returns:
            enhanced: Enhanced thermal image
        """
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
        if len(thermal_frame.shape) == 3:
            thermal_frame = cv2.cvtColor(thermal_frame, cv2.COLOR_BGR2GRAY)
        
        enhanced = clahe.apply(thermal_frame)
        
        # Apply colormap
        colored = cv2.applyColorMap(enhanced, cv2.COLORMAP_JET)
        
        return colored


class RealTimeDetector:
    """
    Real-time video stream detector
    """
    
    def __init__(self, video_source=0, output_path='detections.json'):
        self.pipeline = DroneDetectionPipeline()
        self.video_source = video_source
        self.output_path = output_path
        self.running = False
        self.detections_history = []
        self.prev_detections = []
    
    def run(self, max_frames=None):
        """
        Run detection on video stream
        
        Args:
            max_frames: Maximum frames to process (None = infinite)
        """
        cap = cv2.VideoCapture(self.video_source)
        
        if not cap.isOpened():
            logger.error("Cannot open video source")
            return
        
        frame_count = 0
        self.running = True
        
        logger.info(f"Starting detection on source: {self.video_source}")
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize for faster processing
            frame = cv2.resize(frame, (960, 540))
            
            # Process frame
            results = self.pipeline.process_frame(frame, prev_detections=self.prev_detections)
            
            # Store results
            self.detections_history.append(results)
            self.prev_detections = results['detections']
            
            # Visualization
            self._draw_detections(frame, results)
            
            # Display
            cv2.imshow('Drone Detection', frame)
            
            # Log results
            if results['count'] > 0:
                logger.info(f"Frame {frame_count}: {results['count']} objects detected - "
                          f"Threat: {results['threat_level']}")
            
            frame_count += 1
            if max_frames and frame_count >= max_frames:
                break
            
            # Exit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Save results
        self._save_results()
        logger.info(f"Detection complete. Processed {frame_count} frames")
    
    def _draw_detections(self, frame, results):
        """Draw detection boxes and info on frame"""
        for det in results['detections']:
            x1, y1, x2, y2 = det['bbox']
            
            # Color based on threat level
            colors = {
                'high': (0, 0, 255),
                'medium': (0, 165, 255),
                'low': (0, 255, 0)
            }
            color = colors[det['threat_level']]
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{det['object_type'].upper()} {det['threat_level'].upper()}"
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, color, 2)
    
    def _save_results(self):
        """Save results to JSON file"""
        with open(self.output_path, 'w') as f:
            json.dump(self.detections_history, f, indent=2)
        logger.info(f"Results saved to {self.output_path}")


if __name__ == '__main__':
    # Example usage
    detector = RealTimeDetector(video_source=0)
    detector.run(max_frames=500)
