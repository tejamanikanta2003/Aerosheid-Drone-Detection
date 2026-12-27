"""
Flask Backend for Airport Drone Threat Detection System
Real-time WebSocket dashboard and API endpoints
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import sqlite3
import threading
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from collections import deque
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatabaseManager:
    """SQLite database manager for detections and events"""
    
    def __init__(self, db_path='drone_detection.db'):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Create database tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Detections table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id TEXT PRIMARY KEY,
                timestamp TEXT,
                object_type TEXT,
                model TEXT,
                speed REAL,
                altitude REAL,
                heading TEXT,
                zone TEXT,
                threat_level TEXT,
                threat_score REAL,
                anomaly BOOLEAN,
                confidence REAL,
                bbox_x1 INTEGER,
                bbox_y1 INTEGER,
                bbox_x2 INTEGER,
                bbox_y2 INTEGER
            )
        ''')
        
        # Events table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                event_type TEXT,
                message TEXT,
                severity TEXT,
                detection_id TEXT,
                FOREIGN KEY (detection_id) REFERENCES detections(id)
            )
        ''')
        
        # Analytics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analytics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                metric_name TEXT,
                metric_value REAL
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info(f"Database initialized: {self.db_path}")
    
    def insert_detection(self, detection_data):
        """Insert detection record"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT INTO detections (
                    id, timestamp, object_type, model, speed, altitude, heading,
                    zone, threat_level, threat_score, anomaly, confidence,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                detection_data.get('id'),
                detection_data.get('timestamp'),
                detection_data.get('object_type'),
                detection_data.get('model'),
                detection_data.get('speed'),
                detection_data.get('altitude', 0),
                detection_data.get('heading', 'N'),
                detection_data.get('zone', 'A1'),
                detection_data.get('threat_level'),
                detection_data.get('threat_score'),
                detection_data.get('anomaly', False),
                detection_data.get('confidence'),
                detection_data.get('bbox', [0, 0, 0, 0])[0],
                detection_data.get('bbox', [0, 0, 0, 0])[1],
                detection_data.get('bbox', [0, 0, 0, 0])[2],
                detection_data.get('bbox', [0, 0, 0, 0])[3]
            ))
            conn.commit()
        except Exception as e:
            logger.error(f"Error inserting detection: {e}")
        finally:
            conn.close()
    
    def get_detections(self, limit=100):
        """Get recent detections"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM detections
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return rows
    
    def insert_event(self, event_data):
        """Insert event record"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO events (timestamp, event_type, message, severity, detection_id)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            event_data.get('timestamp'),
            event_data.get('event_type'),
            event_data.get('message'),
            event_data.get('severity'),
            event_data.get('detection_id')
        ))
        
        conn.commit()
        conn.close()
    
    def get_events(self, hours=24):
        """Get events from last N hours"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        since = (datetime.now() - timedelta(hours=hours)).isoformat()
        
        cursor.execute('''
            SELECT * FROM events
            WHERE timestamp > ?
            ORDER BY timestamp DESC
        ''', (since,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return rows
    
    def get_analytics(self, metric_name, hours=24):
        """Get analytics metrics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        since = (datetime.now() - timedelta(hours=hours)).isoformat()
        
        cursor.execute('''
            SELECT timestamp, metric_value FROM analytics
            WHERE metric_name = ? AND timestamp > ?
            ORDER BY timestamp
        ''', (metric_name, since))
        
        rows = cursor.fetchall()
        conn.close()
        
        return rows


class ThreatAssessmentEngine:
    """Real-time threat assessment"""
    
    def __init__(self):
        self.threat_history = deque(maxlen=60)  # Last 60 seconds
        self.zone_threats = {}
    
    def update_zones(self, detections):
        """Update threat status for each zone"""
        zones = ['A1', 'A2', 'A3', 'B1', 'B2', 'C1', 'C2']
        
        for zone in zones:
            zone_dets = [d for d in detections if d.get('zone') == zone]
            
            if not zone_dets:
                self.zone_threats[zone] = {
                    'status': 'CLEAR',
                    'count': 0,
                    'max_threat': 'low'
                }
            else:
                threat_levels = [d.get('threat_level', 'low') for d in zone_dets]
                max_threat = 'high' if 'high' in threat_levels else (
                    'medium' if 'medium' in threat_levels else 'low'
                )
                
                self.zone_threats[zone] = {
                    'status': 'THREAT' if max_threat == 'high' else (
                        'WATCH' if max_threat == 'medium' else 'CLEAR'
                    ),
                    'count': len(zone_dets),
                    'max_threat': max_threat
                }
    
    def get_global_threat(self, detections):
        """Get global threat level"""
        if not detections:
            return 'low'
        
        threat_levels = [d.get('threat_level', 'low') for d in detections]
        
        if 'high' in threat_levels:
            return 'high'
        elif 'medium' in threat_levels:
            return 'medium'
        else:
            return 'low'
    
    def generate_alert(self, detection):
        """Generate alert for critical threats"""
        alerts = []
        
        if detection.get('threat_level') == 'high':
            alerts.append({
                'type': 'CRITICAL',
                'message': f"High-threat {detection.get('object_type')} detected "
                          f"in {detection.get('zone')} - {detection.get('speed', 0):.1f} m/s",
                'severity': 'critical',
                'detection_id': detection.get('id')
            })
        
        if detection.get('anomaly'):
            alerts.append({
                'type': 'ANOMALY',
                'message': f"Anomalous flight pattern detected - "
                          f"Score: {detection.get('anomaly_score', 0):.2f}",
                'severity': 'high',
                'detection_id': detection.get('id')
            })
        
        if detection.get('speed', 0) > 35:
            alerts.append({
                'type': 'HIGH_SPEED',
                'message': f"High-speed object: {detection.get('speed', 0):.1f} m/s",
                'severity': 'medium',
                'detection_id': detection.get('id')
            })
        
        return alerts


# Create Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'drone-detection-secret-key'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Initialize managers
db_manager = DatabaseManager()
threat_engine = ThreatAssessmentEngine()

# Real-time data storage
current_detections = []
current_detections_lock = threading.Lock()


# ============================================================================
# REST API ENDPOINTS
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'online',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })


@app.route('/api/detections', methods=['GET'])
def get_detections():
    """Get all current detections"""
    with current_detections_lock:
        return jsonify({
            'detections': current_detections,
            'count': len(current_detections),
            'timestamp': datetime.now().isoformat()
        })


@app.route('/api/detections/<detection_id>', methods=['GET'])
def get_detection(detection_id):
    """Get specific detection details"""
    with current_detections_lock:
        detection = next((d for d in current_detections if d['id'] == detection_id), None)
    
    if not detection:
        return jsonify({'error': 'Detection not found'}), 404
    
    return jsonify(detection)


@app.route('/api/threat-assessment', methods=['GET'])
def threat_assessment():
    """Get current threat assessment"""
    with current_detections_lock:
        dets = current_detections.copy()
    
    threat_engine.update_zones(dets)
    global_threat = threat_engine.get_global_threat(dets)
    
    return jsonify({
        'global_threat': global_threat,
        'zones': threat_engine.zone_threats,
        'total_objects': len(dets),
        'high_threats': len([d for d in dets if d.get('threat_level') == 'high']),
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/zones', methods=['GET'])
def get_zones():
    """Get zone status"""
    with current_detections_lock:
        dets = current_detections.copy()
    
    threat_engine.update_zones(dets)
    
    return jsonify({
        'zones': threat_engine.zone_threats,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/analytics', methods=['GET'])
def get_analytics():
    """Get analytics data"""
    hours = request.args.get('hours', 24, type=int)
    metric_name = request.args.get('metric', 'detection_count', type=str)
    
    data = db_manager.get_analytics(metric_name, hours)
    
    return jsonify({
        'metric': metric_name,
        'data': [{'timestamp': d[0], 'value': d[1]} for d in data],
        'hours': hours
    })


@app.route('/api/logs', methods=['GET'])
def get_logs():
    """Get event logs"""
    hours = request.args.get('hours', 24, type=int)
    
    events = db_manager.get_events(hours)
    
    return jsonify({
        'events': [
            {
                'timestamp': e[1],
                'event_type': e[2],
                'message': e[3],
                'severity': e[4]
            } for e in events
        ],
        'hours': hours
    })


@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Get system statistics"""
    with current_detections_lock:
        dets = current_detections.copy()
    
    drone_count = len([d for d in dets if d.get('object_type') == 'drone'])
    bird_count = len([d for d in dets if d.get('object_type') == 'bird'])
    anomaly_count = len([d for d in dets if d.get('anomaly')])
    
    speeds = [d.get('speed', 0) for d in dets if d.get('object_type') == 'drone']
    
    return jsonify({
        'total_objects': len(dets),
        'drones': drone_count,
        'birds': bird_count,
        'anomalies': anomaly_count,
        'avg_speed': float(np.mean(speeds)) if speeds else 0.0,
        'max_speed': float(max(speeds)) if speeds else 0.0,
        'confidence': float(np.mean([d.get('confidence', 0.75) for d in dets]) * 100) if dets else 0.0,
        'timestamp': datetime.now().isoformat()
    })


# ============================================================================
# WEBSOCKET HANDLERS (Real-time updates)
# ============================================================================

@socketio.on('connect')
def on_connect():
    """Handle client connection"""
    logger.info(f"Client connected: {request.sid}")
    emit('response', {'data': 'Connected to drone detection system'})


@socketio.on('disconnect')
def on_disconnect():
    """Handle client disconnection"""
    logger.info(f"Client disconnected: {request.sid}")


@socketio.on('request_update')
def on_request_update():
    """Send current state to client"""
    with current_detections_lock:
        dets = current_detections.copy()
    
    threat_engine.update_zones(dets)
    global_threat = threat_engine.get_global_threat(dets)
    
    emit('detection_update', {
        'detections': dets,
        'threat_level': global_threat,
        'zones': threat_engine.zone_threats,
        'timestamp': datetime.now().isoformat()
    })


def broadcast_detection_update(detection_data):
    """Broadcast detection update to all connected clients"""
    with current_detections_lock:
        # Check if detection already exists
        existing = next((d for d in current_detections if d['id'] == detection_data['id']), None)
        
        if existing:
            # Update existing detection
            idx = current_detections.index(existing)
            current_detections[idx] = detection_data
        else:
            # Add new detection
            current_detections.append(detection_data)
        
        # Keep only last 100 detections
        if len(current_detections) > 100:
            current_detections.pop(0)
        
        dets_copy = current_detections.copy()
    
    # Generate alerts
    alerts = threat_engine.generate_alert(detection_data)
    
    # Broadcast to all clients
    socketio.emit('detection_update', {
        'detection': detection_data,
        'all_detections': dets_copy,
        'alerts': alerts,
        'timestamp': datetime.now().isoformat()
    }, broadcast=True)
    
    # Store in database
    db_manager.insert_detection(detection_data)
    
    # Store alerts as events
    for alert in alerts:
        alert['timestamp'] = datetime.now().isoformat()
        db_manager.insert_event(alert)


# ============================================================================
# EXTERNAL INTEGRATION FUNCTION
# ============================================================================

def process_inference_results(results):
    """
    Process results from inference pipeline and broadcast to dashboard
    
    Args:
        results: Dict from inference pipeline with detections
    """
    if not results or 'detections' not in results:
        return
    
    for detection in results['detections']:
        broadcast_detection_update(detection)


# ============================================================================
# DASHBOARD PAGE
# ============================================================================

@app.route('/')
def dashboard():
    """Serve dashboard HTML"""
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Airport Drone Threat Detection</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.js"></script>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: 'Courier New', monospace;
                background: #060d1a;
                color: #e8f4ff;
            }
            .topbar {
                background: #0b1525;
                padding: 1rem;
                border-bottom: 1px solid #1e3a5f;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }
            .topbar-title {
                font-size: 18px;
                font-weight: bold;
                letter-spacing: 0.1em;
            }
            .threat-badge {
                padding: 5px 15px;
                border-radius: 4px;
                font-weight: bold;
                font-size: 12px;
            }
            .threat-low { background: #00e67622; color: #00e676; }
            .threat-med { background: #ffab0022; color: #ffab00; }
            .threat-high { background: #ff444422; color: #ff4444; animation: blink 1s infinite; }
            @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
            .container {
                display: grid;
                grid-template-columns: 1fr 350px;
                gap: 10px;
                padding: 10px;
                height: calc(100vh - 60px);
            }
            .panel {
                background: #0f1e35;
                border: 1px solid #1e3a5f;
                border-radius: 6px;
                padding: 15px;
                overflow-y: auto;
            }
            .panel-title {
                font-size: 12px;
                color: #7aaddb;
                text-transform: uppercase;
                letter-spacing: 0.1em;
                margin-bottom: 10px;
                border-bottom: 1px solid #1e3a5f;
                padding-bottom: 8px;
            }
            .detection-item {
                padding: 10px;
                border-left: 3px solid;
                margin-bottom: 8px;
                background: #132240;
                border-radius: 4px;
                font-size: 11px;
            }
            .det-high { border-left-color: #ff4444; }
            .det-med { border-left-color: #ffab00; }
            .det-low { border-left-color: #00e676; }
            .det-row { display: flex; justify-content: space-between; padding: 3px 0; }
            .stat-box {
                background: #132240;
                padding: 15px;
                border-radius: 4px;
                text-align: center;
                margin-bottom: 10px;
            }
            .stat-val { font-size: 24px; font-weight: bold; color: #29b6f6; }
            .stat-label { font-size: 10px; color: #7aaddb; margin-top: 5px; }
        </style>
    </head>
    <body>
        <div class="topbar">
            <div class="topbar-title">🛡️ Airport Drone Threat Detection</div>
            <div class="threat-badge threat-low" id="globalThreat">THREAT: LOW</div>
        </div>
        
        <div class="container">
            <div class="panel">
                <div class="panel-title">Live Detections</div>
                <div id="detectionList"></div>
            </div>
            
            <div style="display: flex; flex-direction: column; gap: 10px;">
                <div class="panel">
                    <div class="panel-title">Metrics</div>
                    <div class="stat-box">
                        <div class="stat-val" id="statTotal">0</div>
                        <div class="stat-label">Total Objects</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-val" id="statDrones">0</div>
                        <div class="stat-label">Drones</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-val" id="statThreats">0</div>
                        <div class="stat-label">High Threats</div>
                    </div>
                </div>
                <div class="panel" style="flex: 1;">
                    <div class="panel-title">Zone Status</div>
                    <div id="zoneStatus"></div>
                </div>
            </div>
        </div>
        
        <script>
            const socket = io();
            
            socket.on('detection_update', function(data) {
                // Update detection list
                const detList = document.getElementById('detectionList');
                let html = '';
                
                if (data.all_detections && data.all_detections.length > 0) {
                    data.all_detections.forEach(det => {
                        const threatClass = `det-${det.threat_level.charAt(0)}` + 
                                          (det.threat_level === 'high' ? '' : det.threat_level);
                        html += `
                            <div class="detection-item ${threatClass}">
                                <div class="det-row">
                                    <span><strong>${det.object_type}</strong></span>
                                    <span>${det.threat_level.toUpperCase()}</span>
                                </div>
                                <div class="det-row">
                                    <span>${det.model}</span>
                                    <span>${det.speed_mps.toFixed(1)} m/s</span>
                                </div>
                                <div class="det-row">
                                    <span>${det.zone}</span>
                                    <span>${det.classification_confidence.toFixed(0)}%</span>
                                </div>
                            </div>
                        `;
                    });
                }
                
                detList.innerHTML = html || '<div style="color: #4a7aaa;">No detections</div>';
                
                // Update threat level
                const threatBadge = document.getElementById('globalThreat');
                const threat = data.threat_level || 'low';
                threatBadge.className = `threat-badge threat-${threat.charAt(0)}` + 
                                      (threat === 'high' ? '' : threat);
                threatBadge.textContent = `THREAT: ${threat.toUpperCase()}`;
                
                // Update stats
                if (data.all_detections) {
                    document.getElementById('statTotal').textContent = 
                        data.all_detections.length;
                    document.getElementById('statDrones').textContent = 
                        data.all_detections.filter(d => d.object_type === 'drone').length;
                    document.getElementById('statThreats').textContent = 
                        data.all_detections.filter(d => d.threat_level === 'high').length;
                }
                
                // Update zones
                if (data.zones) {
                    const zoneStatus = document.getElementById('zoneStatus');
                    let zoneHtml = '';
                    Object.entries(data.zones).forEach(([zone, info]) => {
                        const statusColor = info.status === 'THREAT' ? '#ff4444' : 
                                          info.status === 'WATCH' ? '#ffab00' : '#00e676';
                        zoneHtml += `
                            <div style="padding: 5px 0; border-bottom: 1px solid #1e3a5f; font-size: 11px;">
                                <div style="display: flex; justify-content: space-between;">
                                    <span>${zone}</span>
                                    <span style="color: ${statusColor}; font-weight: bold;">
                                        ${info.status}
                                    </span>
                                </div>
                                <div style="color: #7aaddb; font-size: 10px;">${info.count} obj</div>
                            </div>
                        `;
                    });
                    document.getElementById('zoneStatus').innerHTML = zoneHtml;
                }
            });
            
            // Request initial update
            socket.emit('request_update');
        </script>
    </body>
    </html>
    '''


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    logger.info("Starting Dashboard Server")
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
