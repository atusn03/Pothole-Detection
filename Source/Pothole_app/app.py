from flask import Flask, render_template, Response, jsonify, request
import cv2
import supervision as sv
import time 
import sys
from pathlib import Path
from threading import Lock

_THIS_FILE = Path(__file__).resolve()
_SOURCE_ROOT = _THIS_FILE.parent.parent
_MODEL184_ROOT = _SOURCE_ROOT / "model184"
if _MODEL184_ROOT.exists():
    _model184_str = str(_MODEL184_ROOT)
    if _model184_str not in sys.path:
        sys.path.insert(0, _model184_str)

import custom_yolo  
from ultralytics import YOLO

app = Flask(__name__)

app_state = {
    'speed_multiplier': 1.0  # default 1.0x, allowed range 1.0-5.0
}
state_lock = Lock()

# PyResearch Configuration Constants
BASE_DIR = Path(__file__).resolve().parent
PR_MODEL_PATH = BASE_DIR / "best.pt"
PR_VIDEO_PATH = BASE_DIR / "pothole_video.mp4" / "pothole video-1.mp4"
PR_DISPLAY_CONFIG = {
    'window_title': "Ứng dụng phát hiện ổ gà",
    'window_size': (1280, 720),
    'color_scheme': "PR_DARK_BLUE",
    'fps_display': True
}

# Global variable to store detection count
detection_count = 0

class PyResearchVisualizer:
    def __init__(self):
        self.model = YOLO(str(PR_MODEL_PATH))
        self.box_annotator = sv.BoxAnnotator(
            thickness=2,
            color=sv.Color.from_hex("#0082c6")
        )
        self.label_annotator = sv.LabelAnnotator(
            text_scale=0.7,
            text_thickness=1,
            text_color=sv.Color.WHITE,
            text_padding=10
        )
        
    def process_frame(self, frame):
        """PyResearch Standard Processing Pipeline"""
        global detection_count
        results = self.model(frame)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # Update detection count
        detection_count = len(detections)  # Count the number of detections in the current frame
        
        # Apply PyResearch Visualization Standards
        annotated_frame = self.box_annotator.annotate(
            scene=frame,
            detections=detections
        )
        annotated_frame = self.label_annotator.annotate(
            scene=annotated_frame,
            detections=detections
        )
        
        return annotated_frame

def generate_frames():
    visualizer = PyResearchVisualizer()
    if not PR_VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy video đầu vào: {PR_VIDEO_PATH}. "
            "Hãy kiểm tra lại tên file hoặc cập nhật PR_VIDEO_PATH."
        )

    cap = cv2.VideoCapture(str(PR_VIDEO_PATH))

    # accumulator supports non-integer speed multipliers
    frame_accumulator = 0.0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            # loop video
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # get current speed (clamped)
        with state_lock:
            speed = float(app_state.get('speed_multiplier', 1.0))
        speed = max(1.0, min(5.0, speed))

        # increment accumulator and maybe skip frames
        frame_accumulator += 1.0
        if frame_accumulator < speed:
            continue
        frame_accumulator -= speed

        # process and yield frame
        output_frame = visualizer.process_frame(frame)
        _, buffer = cv2.imencode('.jpg', output_frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/set_speed', methods=['POST'])
def set_speed():
    data = None
    try:
        data = request.get_json()
    except Exception:
        data = None

    if not data:
        return jsonify({'status': 'error', 'message': 'No JSON body provided.'}), 400

    try:
        speed = float(data.get('speed', 1.0))
    except Exception:
        speed = 1.0

    # clamp to 1.0 - 5.0
    speed = max(1.0, min(5.0, speed))

    with state_lock:
        app_state['speed_multiplier'] = speed

    return jsonify({'status': 'ok', 'speed': speed, 'message': f'Speed set to {speed:.1f}x'})


@app.route('/api/stats')
def api_stats():
    with state_lock:
        speed = app_state.get('speed_multiplier', 1.0)
    return jsonify({'detections': detection_count, 'speed_multiplier': speed})

@app.route('/detection_count')
def get_detection_count():
    return jsonify({'detections': detection_count})

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0')