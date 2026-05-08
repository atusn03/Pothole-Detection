# 🚗 Pothole Detection Apps

Thư mục này chứa các ứng dụng phát hiện ổ gà (pothole) sử dụng mô hình YOLOv12 tùy chỉnh.

## 📁 Các File

### 1. **app.py** - Flask Web Dashboard (Real-time Stream)
Web dashboard hiển thị video stream real-time với detection boxes.

**Cách chạy:**
```bash
python app.py
```

Truy cập: `http://127.0.0.1:5000`

**Features:**
- Video stream real-time từ file
- Hiển thị số lượng detections
- Giao diện web responsive
- Hỗ trợ truy cập từ IP khác trên mạng

---

### 2. **video_inference.py** - Video Processing Script
Script xử lý video, lưu kết quả và hiển thị thống kê chi tiết.

**Cách chạy (đơn giản nhất):**
```bash
python video_inference.py
```

**Cách chạy với tùy chỉnh:**
```bash
# Chỉ định video khác
python video_inference.py --video <path_to_video>

# Tùy chỉnh confidence threshold
python video_inference.py --conf 0.5

# Không lưu video output
python video_inference.py --no-save

# Chỉ định model weights khác
python video_inference.py --model <path_to_model>

# Lưu output video tại vị trí khác
python video_inference.py --output <output_path>
```

**Features:**
- Xử lý video nhanh với progress bar
- Lưu video output với bounding boxes
- Thống kê chi tiết:
  - Tổng detections
  - Confidence trung bình/min/max
  - Tốc độ xử lý (fps)
  - Thời gian dự kiến

---

## 📋 Dependencies

```bash
pip install -r requirements.txt
```

---

## 🎯 Sử dụng

### **Option 1: Web Dashboard** (Real-time visualization)
```bash
python app.py
```
- Hiển thị stream video liên tục
- Cập nhật số detections real-time
- Phù hợp để demo

### **Option 2: Video Processing** (Batch processing)
```bash
python video_inference.py
```
- Xử lý cả video một lần
- Lưu kết quả ra file
- In thống kê chi tiết
- Phù hợp để đánh giá hiệu suất

---

## ⚙️ Tham số

### Confidence Threshold
- Khuyến nghị: 0.25 - 0.5
- Giá trị thấp: phát hiện nhiều nhưng false positive cao
- Giá trị cao: phát hiện ít nhưng chính xác cao

---

## 📊 Output

### Web Dashboard (app.py)
- Live stream video tại `http://127.0.0.1:5000`

### Video Processing (video_inference.py)
- Video output: `detection_results/pothole_detected.mp4`
- Console output với thống kê
