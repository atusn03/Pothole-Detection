"""
Flask Web App - Model184 Pothole Detection with Video Speed Control
=====================================================================
Web dashboard với control tốc độ video phát lên tới 10x.

Cách chạy:
    python app_model184_web.py
    
Truy cập: http://127.0.0.1:5001
"""

import sys
import time
from pathlib import Path
from threading import Thread, Lock

import cv2
import supervision as sv
from flask import Flask, render_template, Response, jsonify, request
from ultralytics import YOLO

# ── Setup sys.path cho custom YOLO modules ──────────────────────────────────
_THIS_FILE = Path(__file__).resolve()
_SOURCE_ROOT = _THIS_FILE.parent.parent
_YOLOV12_ROOT = _SOURCE_ROOT / "yolov12"

if _YOLOV12_ROOT.exists():
    _yolo_root_str = str(_YOLOV12_ROOT)
    if _yolo_root_str not in sys.path:
        sys.path.insert(0, _yolo_root_str)

# Register custom modules
import custom_yolo  # noqa: F401

# Flask App Initialization
app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# ── Configuration ──────────────────────────────────────────────────────────
_SOURCE_ROOT_APP = _THIS_FILE.parent.parent
MODEL_PATH = _SOURCE_ROOT_APP / "runs" / "pothole" / "yolov12_evc_sa2" / "weights" / "best.pt"
VIDEO_PATH = _SOURCE_ROOT_APP / "Pothole_app" / "pothole_video.mp4" / "pothole video-1.mp4"

# Global state
app_state = {
    'detection_count': 0,
    'frame_count': 0,
    'video_fps': 30,
    'speed_multiplier': 1.0,
    'is_playing': True,
    'total_detections': 0,
    'avg_confidence': 0.0,
}
state_lock = Lock()


class ModelVisualizer:
    """Model184 Pothole Detection Visualizer."""
    
    def __init__(self, model_path, conf=0.25, iou=0.6):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.iou = iou
        
        self.box_annotator = sv.BoxAnnotator(
            thickness=2,
            color=sv.Color.from_hex("#00FF00")
        )
        self.label_annotator = sv.LabelAnnotator(
            text_scale=0.8,
            text_thickness=2,
            text_color=sv.Color.WHITE,
            text_padding=12
        )
        
        self.frame_count = 0
        self.total_detections = 0
        self.confidences = []
    
    def process_frame(self, frame):
        """Process frame with detection."""
        self.frame_count += 1
        
        # Run inference
        results = self.model(
            frame,
            conf=self.conf,
            iou=self.iou,
            verbose=False
        )[0]
        
        # Convert to supervision
        detections = sv.Detections.from_ultralytics(results)
        num_detections = len(detections)
        
        # Update stats
        self.total_detections += num_detections
        if num_detections > 0 and hasattr(results, 'boxes'):
            confs = results.boxes.conf.cpu().numpy().tolist()
            self.confidences.extend(confs)
        
        # Annotate
        annotated = self.box_annotator.annotate(
            scene=frame.copy(),
            detections=detections
        )
        annotated = self.label_annotator.annotate(
            scene=annotated,
            detections=detections
        )
        
        # Add info overlay
        h, w = annotated.shape[:2]
        avg_conf = sum(self.confidences) / len(self.confidences) if self.confidences else 0
        
        info_texts = [
            f"Frame: {self.frame_count}",
            f"Detections: {num_detections}",
            f"Total: {self.total_detections}",
            f"Avg Conf: {avg_conf:.3f}",
            f"Speed: {app_state['speed_multiplier']:.1f}x",
        ]
        
        y_offset = 35
        for i, text in enumerate(info_texts):
            cv2.putText(
                annotated,
                text,
                (10, y_offset + i * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )
        
        return annotated, num_detections, avg_conf
    
    def get_stats(self):
        """Get current statistics."""
        avg_conf = sum(self.confidences) / len(self.confidences) if self.confidences else 0
        return {
            'frame_count': self.frame_count,
            'total_detections': self.total_detections,
            'avg_confidence': avg_conf,
        }


# Initialize visualizer early to ensure custom_yolo is loaded
try:
    visualizer = ModelVisualizer(str(MODEL_PATH))
except Exception as e:
    print(f"❌ Error initializing visualizer: {e}")
    visualizer = None


def generate_frames_with_speed():
    """Generate video frames with speed control."""
    global visualizer
    
    if visualizer is None:
        raise RuntimeError("Visualizer not initialized. Check model path and custom_yolo registration.")
    
    viz = visualizer
    
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")
    
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_delay = 1.0 / fps  # Delay between frames in seconds
    
    last_frame_time = time.time()
    frame_buffer = None
    frame_count = 0
    
    # Use an accumulator to support non-integer speed multipliers
    frame_accumulator = 0.0
    try:
        while True:
            try:
                ret, frame = cap.read()
                if not ret:
                    # Loop video
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                # Increase accumulator by one frame
                frame_accumulator += 1.0

                # Current requested speed
                speed = float(app_state.get('speed_multiplier', 1.0))

                # Clamp supported speed range between 1.0 and 5.0
                speed = max(1.0, min(5.0, speed))
                with state_lock:
                    app_state['speed_multiplier'] = speed

                # Only process when accumulator reaches speed threshold
                if frame_accumulator < speed:
                    # skip this frame to emulate faster playback
                    continue

                # consume tokens
                frame_accumulator -= speed

                # Process frame (expensive operation)
                annotated, num_det, avg_conf = viz.process_frame(frame)

                # Update global state
                with state_lock:
                    app_state['detection_count'] = num_det
                    app_state['frame_count'] = viz.frame_count
                    app_state['total_detections'] = viz.total_detections
                    app_state['avg_confidence'] = avg_conf

                # Add delay for lower-than-1 speeds (not used here because min is 1)
                if speed < 1.0:
                    target_delay = frame_delay / speed
                    current_delay = time.time() - last_frame_time
                    sleep_time = target_delay - current_delay
                    if sleep_time > 0:
                        time.sleep(sleep_time)

                last_frame_time = time.time()
                frame_buffer = annotated

                # Encode to JPEG
                _, buffer = cv2.imencode('.jpg', frame_buffer, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frame_bytes = buffer.tobytes()

                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            except Exception as e:
                print(f"❌ Error in frame generator: {e}")
                import traceback
                traceback.print_exc()
                # continue to next frame
                continue
    
    finally:
        cap.release()


@app.route('/')
def index():
    """Serve main page."""
    return render_template('model184_dashboard.html')


@app.route('/video_feed')
def video_feed():
    """Stream video feed."""
    return Response(
        generate_frames_with_speed(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/set_speed', methods=['POST'])
def set_speed():
    """Set video speed multiplier."""
    data = request.json
    speed = float(data.get('speed', 1.0))
    
    # Clamp speed between 1.0x and 5.0x (user requested range)
    speed = max(1.0, min(5.0, speed))
    
    with state_lock:
        app_state['speed_multiplier'] = speed
    
    return jsonify({
        'status': 'ok',
        'speed': speed,
        'message': f'Speed set to {speed:.1f}x (clamped to 1.0-5.0)'
    })


@app.route('/api/stats')
def get_stats():
    """Get current statistics."""
    with state_lock:
        return jsonify({
            'frame_count': app_state['frame_count'],
            'detection_count': app_state['detection_count'],
            'total_detections': app_state['total_detections'],
            'avg_confidence': f"{app_state['avg_confidence']:.3f}",
            'speed_multiplier': app_state['speed_multiplier'],
        })


@app.route('/api/toggle_play', methods=['POST'])
def toggle_play():
    """Toggle play/pause (for future use)."""
    with state_lock:
        app_state['is_playing'] = not app_state['is_playing']
        is_playing = app_state['is_playing']
    
    return jsonify({
        'status': 'ok',
        'is_playing': is_playing
    })


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'Server error', 'message': str(error)}), 500


if __name__ == '__main__':
    print("=" * 60)
    print("🚗 Model184 Pothole Detection - Web Dashboard")
    print("=" * 60)
    print(f"Model: {MODEL_PATH}")
    print(f"Video: {VIDEO_PATH}")
    print()
    print("🌐 Starting Flask server...")
    print("📍 Access at: http://127.0.0.1:5001")
    print("=" * 60)
    print()
    
    try:
        app.run(debug=False, host='0.0.0.0', port=5001, threaded=True, use_reloader=False)
    except KeyboardInterrupt:
        print("\n✅ Shutting down...")
