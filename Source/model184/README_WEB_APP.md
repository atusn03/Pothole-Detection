# 🚗 Model184 - Web Dashboard with Speed Control

Web app chạy Model184 (YOLOv12 + EVC + Self-Attention) với chức năng điều chỉnh tốc độ video lên tới 10x.

## 🚀 Quick Start

```bash
# Cài dependencies
pip install -r requirements.txt

# Chạy app
python app_model184_web.py
```

Truy cập: **http://127.0.0.1:5001**

---

## ⚙️ Chức Năng Chính

### 1. **Video Stream Real-time**
- Phát video từ file `pothole_video.mp4`
- Auto-loop khi video kết thúc
- Hiển thị bounding boxes cho detections
- Overlay thông tin frame, detection count, confidence

### 2. **Speed Control** (1x → 10x)
Nút điều chỉnh tốc độ phát video:

| Speed | Mục đích |
|-------|---------|
| **1x** | Phát bình thường, kiểm thử chi tiết |
| **2x** | Phát nhanh gấp đôi |
| **3x** | Test khả năng detect ở tốc độ cao |
| **5x** | Test hạn chế của model |
| **10x** | Stress test - kiểm tra detection khi video rất nhanh |

### 3. **Live Statistics**
**Bên phải:**
- Frame count hiện tại
- Detections trong frame hiện tại
- Tổng detections
- Average confidence
- Speed hiện tại

**Dưới cùng:**
- Total frames xử lý
- Total detections
- Average confidence toàn session
- Current playback speed

---

## 📊 API Endpoints

```
GET  /                    - Serve dashboard HTML
GET  /video_feed          - MJPEG video stream
GET  /api/stats           - Get current statistics
POST /api/set_speed       - Set video speed multiplier
```

### Example: Set speed via curl
```bash
curl -X POST http://127.0.0.1:5001/api/set_speed \
  -H "Content-Type: application/json" \
  -d '{"speed": 5.0}'
```

### Example: Get stats
```bash
curl http://127.0.0.1:5001/api/stats
```

Response:
```json
{
  "frame_count": 245,
  "detection_count": 3,
  "total_detections": 512,
  "avg_confidence": "0.751",
  "speed_multiplier": 5.0
}
```

---

## 🎯 Use Cases

### 1. **Demo & Presentation**
```
Chạy ở 1x speed → Show chi tiết từng frame
→ Các listener có thể theo dõi detection
```

### 2. **Performance Testing**
```
Chạy ở 5x-10x speed → Kiểm tra model có miss detection nào khi video nhanh
→ Đánh giá latency của model
```

### 3. **Batch Analysis**
```
Chạy ở 10x speed → Xử lý video nhanh
→ Lấy tổng statistics toàn video
```

---

## 📁 Cấu Trúc Folder

```
model184/
├── app_model184_web.py          # Flask app chính
├── templates/
│   └── model184_dashboard.html  # Web UI dashboard
├── custom_yolo.py               # Custom YOLO modules
├── runs/
│   └── pothole/
│       └── yolov12_evc_sa2/
│           └── weights/
│               └── best.pt      # Model weights
└── ...
```

---

## 🔧 Cấu Hình

### Model Parameters
Chỉnh trong `app_model184_web.py`:

```python
class ModelVisualizer:
    def __init__(self, model_path, conf=0.25, iou=0.6):
        # conf: Confidence threshold (0.0 - 1.0)
        #   - Thấp: phát hiện nhiều nhưng có false positive
        #   - Cao: phát hiện ít nhưng chính xác
        
        # iou: NMS IoU threshold (0.0 - 1.0)
        #   - Cao: giữ nhiều boxes trùng
        #   - Thấp: loại bỏ boxes trùng nhiều
```

### Video Path
Sửa trong `app_model184_web.py`:

```python
VIDEO_PATH = _SOURCE_ROOT_APP / "Pothole_app" / "pothole_video.mp4" / "pothole video-1.mp4"
```

---

## 📈 Performance Notes

### Speed Multiplier Implementation
- **1x**: Phát video bình thường với delay giữa các frame
- **2x, 3x, 5x**: Skip frame để phát nhanh hơn
- **10x**: Skip 9 trên 10 frame (chỉ encode 1 frame trên 10)

### GPU Memory
- Model184 tương đối nặng (EVC + Self-Attention)
- Nếu lỗi OOM: Giảm resolution hoặc batch size
- Chạy trên GPU: Tự động nếu có CUDA

### Inference Speed
Tùy thuộc vào:
- GPU/CPU hiện tại
- Resolution của video
- Số lượng detections

---

## 🐛 Troubleshooting

### ❌ "Model not found"
```
✅ Kiểm tra: runs/pothole/yolov12_evc_sa2/weights/best.pt tồn tại
✅ Hoặc sửa MODEL_PATH trong app_model184_web.py
```

### ❌ "Video not found"
```
✅ Kiểm tra: ../Pothole_app/pothole_video.mp4/pothole video-1.mp4 tồn tại
✅ Hoặc sửa VIDEO_PATH trong app_model184_web.py
```

### ❌ "Port 5001 already in use"
```bash
✅ Sửa port trong app_model184_web.py:
   app.run(debug=True, host='0.0.0.0', port=5002)
```

### ⚠️ Slow inference
```
✅ Giảm confidence threshold → model xử lý nhanh hơn
✅ Dùng GPU nếu có CUDA
✅ Giảm resolution input (imgsz=384 thay vì 640)
```

---

## 📝 Modifications Made

Từ `app_inference.py` (single image) → `app_model184_web.py` (video with speed):

1. **Added video streaming** with frame generator
2. **Added speed control** (1x, 2x, 3x, 5x, 10x)
3. **Frame skipping** for high-speed playback
4. **Live statistics** API endpoint
5. **Beautiful web dashboard** with real-time updates
6. **Threading support** for smooth streaming

---

## 🎮 Controlling via Browser

1. Click speed buttons to change playback speed
2. Watch statistics update in real-time
3. Overlay shows frame info, detections, confidence
4. All stats refresh every 500ms

---

## 🎬 Next Steps

- Export detections to CSV
- Add recording capability
- Multi-video queue support
- Advanced filtering options
- Performance benchmark comparison

---

**Version:** 1.0 | **Date:** 2026-05-04
