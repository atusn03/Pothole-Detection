# 🔧 Cải Thiện Tính Ổn Định của train.py

## 📋 Các Vấn Đề Gốc Rễ

| Vấn Đề | Triệu Chứng | Giải Pháp |
|--------|-----------|----------|
| **Không xử lý lỗi** | Chương trình tắt ngay | ✅ Thêm try-except-finally toàn diện |
| **OOM (Out of Memory)** | CUDA error → crash | ✅ Detect + gợi ý giảm batch/imgsz |
| **Không validate files** | Crash không rõ lý do | ✅ Kiểm tra toàn bộ paths trước train |
| **Keyboard interrupt** | Ctrl+C mất checkpoint | ✅ Graceful shutdown + cleanup |
| **Bộ nhớ GPU bẩn** | Memory leak qua epochs | ✅ Clear cache + garbage collection |
| **Attention instability** | NaN/Inf trong forward | ✅ Clamping + error fallback |
| **Callback crash** | Log CSV fail silently | ✅ Error handling trong callback |

---

## ✅ Các Cải Thiện Thực Hiện

### 1. **Validation Trước Training** 
```python
✓ Kiểm tra data.yaml, model.yaml, weights
✓ Kiểm tra GPU availability & VRAM
✓ Kiểm tra batch size hợp lý với GPU
✓ Kiểm tra dataset paths
```

### 2. **Model Warmup Test**
```python
✓ Chạy model forward pass trước training
✓ Phát hiện lỗi architecture sớm
✓ Tránh phí CPU/GPU lúc bắt đầu epochs
```

### 3. **Comprehensive Error Handling**
```python
✓ Try-except-finally cho main training loop
✓ Phân biệt RuntimeError (OOM) vs KeyboardInterrupt
✓ In chi tiết lỗi + gợi ý giải pháp
✓ Cleanup resources trong finally block
```

### 4. **GPU Memory Management**
```python
✓ cleanup_gpu_memory() sau mỗi lần tạo model
✓ gc.collect() để xóa Python garbage
✓ torch.cuda.empty_cache() để release VRAM
✓ torch.cuda.reset_peak_memory_stats()
```

### 5. **Robust Callback Logging**
```python
✓ NaN/Inf detection trong metrics
✓ Try-except trong file I/O
✓ Fallback graceful nếu logging fail
```

### 6. **Attention Module Stability** (custom_yolo.py)
```python
✓ Clamping outputs [-10, 10] để tránh explosion
✓ Try-except trong attention forward
✓ Fallback to identity nếu attention fail
```

---

## 🚀 Cách Sử Dụng

### Chạy Training Bình Thường
```bash
python train.py --epochs 50 --batch 8 --imgsz 448
```

### Nếu Gặp OOM (Out of Memory)
```bash
# Script sẽ tự động gợi ý, hoặc bạn chủ động giảm:
python train.py --batch 4 --imgsz 384 --epochs 50
```

### Resume Từ Checkpoint
```bash
python train.py --resume
```

### Dùng Pretrained Weights
```bash
python train.py --weights path/to/pretrained.pt --epochs 50
```

### CPU Mode (Chậm nhưng không OOM)
```bash
python train.py --device cpu --batch 2 --epochs 10
```

---

## 📊 Các Messages Mới

### ✅ Thành Công
```
✓ Toàn bộ cấu hình hợp lệ
✓ Model warmup thành công
✅ Huấn luyện hoàn tất sau 2h 30m 45s
```

### ⚠️ Cảnh Báo
```
⚠️ Trên Windows nên dùng --workers 0
⚠️ Batch 16 quá lớn cho GPU 4GB. Giảm xuống 8
⚠️ GPU Memory: 6.0GB
⚠️ Lỗi ghi log CSV: [error details]
```

### ❌ Lỗi (Với Gợi Ý)
```
❌ Lỗi VRAM/CUDA: [error]
Giải pháp: Giảm batch size hoặc image size
  Thử lại với: --batch 4 --imgsz 384

❌ Model architecture không khớp với weights
Lỗi: 'AAttn' object has no attribute 'qkv'
```

---

## 🔍 Debug Tips

### Nếu Vẫn Crash
1. **Kiểm tra GPU:**
   ```bash
   python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
   ```

2. **Test model standalone:**
   ```bash
   python -c "
   import sys; from pathlib import Path
   sys.path.insert(0, str(Path.cwd() / 'Source' / 'model184'))
   import custom_yolo
   from ultralytics import YOLO
   m = YOLO('yolov12_evc_sa.yaml')
   print('Model loaded successfully')
   "
   ```

3. **Check data.yaml:**
   ```bash
   cat dataset_processed/data_processed.yaml
   ```

4. **Monitor GPU memory real-time** (Windows PowerShell):
   ```powershell
   while($true) { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,nounits,noheader; Start-Sleep -Seconds 2 }
   ```

---

## 📝 Lưu Ý Quan Trọng

- **Windows Workers**: Script tự động set `--workers 0` trên Windows để tránh multiprocessing issues
- **GPU Memory**: Tự động adjust batch size nếu quá lớn cho GPU
- **Cache**: Mặc định dùng `disk` cache thay vì `ram` để tránh memory bloat
- **Augmentation**: Giảm nhẹ để ổn định hơn nhưng vẫn đủ regularization
- **Early Stopping**: Default patience=10 epochs. Tắt bằng `--patience 0` nếu muốn train cố định

---

## 🎯 Kết Quả Mong Đợi

✅ **Trước:** Training crash randomly sau vài epoch  
✅ **Sau:** Training chạy ổn định, logs chi tiết, graceful error handling

---

## 📞 Troubleshooting Quick Reference

| Lỗi | Nguyên Nhân | Fix |
|-----|-----------|-----|
| `CUDA out of memory` | Batch/imgsz quá lớn | `--batch 4 --imgsz 384` |
| `Keyboard interrupt` | Ctrl+C | Lưu checkpoint tự động |
| `data.yaml not found` | Path sai | Kiểm tra `--data` argument |
| `Model crash on warmup` | Architecture lỗi | Kiểm tra yolov12_evc_sa.yaml |
| `NaN in metrics` | Numerical instability | Script sẽ log warning, tiếp tục train |

