"""
Pothole Detection Video Inference Script
=========================================
Chạy detection trên video sử dụng best model được train.
Lưu video output với bounding boxes và statistics.

Cách dùng:
    python video_inference.py
    
Hoặc với argument tùy chỉnh:
    python video_inference.py --video <path_to_video> --output <output_path> --conf 0.25
"""

import argparse
import sys
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict
import time

# ── Setup sys.path cho custom YOLO modules ──────────────────────────────────
_THIS_FILE = Path(__file__).resolve()
_SOURCE_ROOT = _THIS_FILE.parent.parent
_MODEL184_ROOT = _SOURCE_ROOT / "model184"

if _MODEL184_ROOT.exists():
    _model184_str = str(_MODEL184_ROOT)
    if _model184_str not in sys.path:
        sys.path.insert(0, _model184_str)

# Register custom modules trước khi import YOLO
import custom_yolo  # noqa: F401
from ultralytics import YOLO
import supervision as sv


# ── Configuration ──────────────────────────────────────────────────────────
BASE_DIR = _THIS_FILE.parent
DEFAULT_MODEL = BASE_DIR / "best.pt"
DEFAULT_VIDEO = BASE_DIR / "pothole_video.mp4" / "pothole video-1.mp4"
OUTPUT_DIR = BASE_DIR / "detection_results"


class PotholeDetector:
    """Pothole detector cho video processing."""
    
    def __init__(self, model_path, conf=0.25, iou=0.6):
        """
        Args:
            model_path: đường dẫn tới model weights
            conf: confidence threshold
            iou: IOU threshold
        """
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model không tìm thấy: {model_path}")
        
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.iou = iou
        
        # Statistics
        self.frame_count = 0
        self.detection_count = 0
        self.confidences = []
        
        # Annotators
        self.box_annotator = sv.BoxAnnotator(
            thickness=2,
            color=sv.Color.from_hex("#0055FF")
        )
        self.label_annotator = sv.LabelAnnotator(
            text_scale=0.7,
            text_thickness=1,
            text_color=sv.Color.WHITE,
            text_padding=10
        )
    
    def detect_frame(self, frame):
        """Detect potholes trong một frame.
        
        Args:
            frame: numpy array (H, W, 3) BGR
            
        Returns:
            annotated_frame: frame với bounding boxes
            detections: supervision Detections object
            num_detections: số lượng detections trong frame
        """
        self.frame_count += 1
        
        # Run inference
        results = self.model(
            frame,
            conf=self.conf,
            iou=self.iou,
            verbose=False
        )[0]
        
        # Convert to supervision Detections
        detections = sv.Detections.from_ultralytics(results)
        num_detections = len(detections)
        
        # Update statistics
        self.detection_count += num_detections
        if num_detections > 0 and hasattr(results, 'boxes'):
            self.confidences.extend(results.boxes.conf.cpu().numpy().tolist())
        
        # Annotate frame
        annotated_frame = self.box_annotator.annotate(
            scene=frame.copy(),
            detections=detections
        )
        annotated_frame = self.label_annotator.annotate(
            scene=annotated_frame,
            detections=detections
        )
        
        # Add frame info
        cv2.putText(
            annotated_frame,
            f"Frame: {self.frame_count} | Detections: {num_detections}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        return annotated_frame, detections, num_detections
    
    def process_video(self, video_path, output_path=None):
        """
        Process video và lưu kết quả.
        
        Args:
            video_path: đường dẫn file video đầu vào
            output_path: đường dẫn file video output (optional)
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video không tìm thấy: {video_path}")
        
        print(f"📽️  Đang xử lý video: {video_path}")
        print(f"Model: {self.model.model_name}")
        print(f"Confidence threshold: {self.conf}")
        print()
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Không thể mở video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video properties:")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total frames: {total_frames}")
        print()
        
        # Setup video writer nếu cần output
        writer = None
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(
                str(output_path),
                fourcc,
                fps,
                (width, height)
            )
            print(f"💾 Sẽ lưu output video: {output_path}")
            print()
        
        # Process frames
        start_time = time.time()
        frame_idx = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_idx += 1
                
                # Detect
                annotated_frame, detections, num_det = self.detect_frame(frame)
                
                # Write to output video
                if writer:
                    writer.write(annotated_frame)
                
                # Progress
                if frame_idx % max(1, total_frames // 10) == 0 or frame_idx == total_frames:
                    progress = (frame_idx / total_frames) * 100
                    elapsed = time.time() - start_time
                    fps_actual = frame_idx / elapsed
                    eta = (total_frames - frame_idx) / fps_actual if fps_actual > 0 else 0
                    
                    print(
                        f"Progress: {progress:6.1f}% | "
                        f"Frame: {frame_idx:5d}/{total_frames} | "
                        f"Speed: {fps_actual:6.1f} fps | "
                        f"ETA: {eta:6.1f}s"
                    )
        
        finally:
            cap.release()
            if writer:
                writer.release()
        
        total_time = time.time() - start_time
        
        # Print statistics
        print()
        print("=" * 60)
        print("DETECTION STATISTICS")
        print("=" * 60)
        print(f"✅ Hoàn thành xử lý video!")
        print(f"📊 Frames xử lý: {self.frame_count}")
        print(f"🔍 Tổng detections: {self.detection_count}")
        print(f"⏱️  Thời gian: {total_time:.2f}s")
        print(f"⚡ Speed: {self.frame_count / total_time:.2f} fps")
        
        if self.detection_count > 0:
            avg_conf = np.mean(self.confidences)
            max_conf = np.max(self.confidences)
            min_conf = np.min(self.confidences)
            
            print(f"📈 Avg confidence: {avg_conf:.3f}")
            print(f"📊 Max confidence: {max_conf:.3f}")
            print(f"📉 Min confidence: {min_conf:.3f}")
            print(f"🎯 Avg detections/frame: {self.detection_count / self.frame_count:.2f}")
        else:
            print("⚠️  Không tìm thấy pothole nào!")
        
        print("=" * 60)
        print()
        
        if output_path:
            print(f"✅ Video output đã lưu: {output_path}")
        
        return {
            'frame_count': self.frame_count,
            'detection_count': self.detection_count,
            'total_time': total_time,
            'avg_conf': np.mean(self.confidences) if self.confidences else 0,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Pothole detection trên video"
    )
    parser.add_argument(
        '--video',
        type=str,
        default=str(DEFAULT_VIDEO),
        help=f'Đường dẫn video đầu vào (default: {DEFAULT_VIDEO})'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=str(DEFAULT_MODEL),
        help=f'Đường dẫn model weights (default: {DEFAULT_MODEL})'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Đường dẫn video output (default: detection_results/pothole_detected.mp4)'
    )
    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Confidence threshold (default: 0.25)'
    )
    parser.add_argument(
        '--iou',
        type=float,
        default=0.6,
        help='IOU threshold (default: 0.6)'
    )
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Không lưu video output'
    )
    
    args = parser.parse_args()
    
    # Set default output nếu không specified
    if not args.no_save and args.output is None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        args.output = OUTPUT_DIR / "pothole_detected.mp4"
    
    try:
        # Create detector
        detector = PotholeDetector(
            model_path=args.model,
            conf=args.conf,
            iou=args.iou
        )
        
        # Process video
        stats = detector.process_video(
            video_path=args.video,
            output_path=args.output if not args.no_save else None
        )
        
        return 0
    
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
