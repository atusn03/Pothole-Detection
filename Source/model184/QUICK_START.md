# 🚀 Quick Start - Chạy Training An Toàn

## 1️⃣ Kiểm Tra Môi Trường (Lần Đầu)

```bash
cd D:\LAB\detection_pothole\Source\model184

# Kiểm tra PyTorch + CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"

# Kiểm tra Ultralytics
python -c "from ultralytics import YOLO; print(f'Ultralytics OK')"
```

## 2️⃣ Chạy Lần Đầu Tiên (Khuyến Nghị)

```bash
# An toàn cho RTX 3050/3060/2080
python train.py \
  --data ../../dataset_processed/data_processed.yaml \
  --model yolov12_evc_sa.yaml \
  --epochs 50 \
  --batch 4 \
  --imgsz 384 \
  --device 0 \
  --patience 10
```

## 3️⃣ Nếu Đi Tốt - Tăng Dần

```bash
# Epoch 2: Tăng batch nếu VRAM okay
python train.py --epochs 100 --batch 8 --imgsz 448 --patience 15

# Epoch 3: Full power
python train.py --epochs 200 --batch 16 --imgsz 640 --patience 20
```

## 4️⃣ Nếu Crash - Giảm Dần

```bash
# Batch quá lớn? Giảm nửa:
python train.py --epochs 50 --batch 2 --imgsz 384

# Vẫn crash? Dùng CPU:
python train.py --epochs 50 --batch 2 --imgsz 320 --device cpu
```

## 5️⃣ Resume Từ Checkpoint

```bash
python train.py --resume
```

---

## 📊 Dự Kiến Thời Gian

| Batch | ImgSize | Epochs | GPU (RTX 3050) | Kết Quả |
|-------|---------|--------|---|---------|
| 4 | 384 | 50 | ~3-4h | ✓ An toàn |
| 8 | 448 | 100 | ~8-12h | ✓ Tốt |
| 16 | 640 | 200 | ~20-30h | ✓ Best |
| 2 | 320 | 50 | ~2-3h | ✓ Fallback |

---

## 🎯 Success Indicators

Sau **5-10 epochs** bạn sẽ thấy:
- ✅ Loss giảm dần (train loss → ~1.0)
- ✅ Precision & Recall tăng (→ 0.3-0.5)
- ✅ mAP50 tăng (→ 0.25-0.35)
- ✅ Không có lỗi CUDA/OOM
- ✅ Logs được ghi vào train_log.csv

## ⚠️ Warning Signs

Nếu bạn thấy:
- ❌ Loss không giảm → điều chỉnh learning rate
- ❌ Crash sau epoch 5-10 → OOM, giảm batch
- ❌ NaN loss → data bẩn hoặc learning rate quá cao
- ❌ Keyboard interrupt → resume training với `--resume`

---

## 📂 Output Files

Sau training:
```
runs/pothole/yolov12_evc_sa/
├── weights/
│   ├── best.pt          ← Dùng cái này
│   └── last.pt
├── results.csv
├── plots.png
└── ...
```

## 🧪 Evaluation

```bash
python evaluate_best_model.py \
  --weights runs/pothole/yolov12_evc_sa/weights/best.pt \
  --data ../../dataset_processed/data_processed.yaml \
  --split test
```

---

## 🆘 Nếu Cần Giúp

Hãy cung cấp thông tin:
1. **GPU model** → `nvidia-smi | head -5`
2. **Error message** → copy toàn bộ error traceback
3. **Config bạn dùng** → command line bạn chạy
4. **Epoch khi crash** → sau bao nhiêu epoch?

---

## 💡 Pro Tips

1. **Monitor GPU real-time:**
   ```bash
   # Terminal riêng
   nvidia-smi -l 1  # Update mỗi 1s
   ```

2. **Tắt background apps** để giải phóng RAM (Windows)

3. **Dùng `--workers 0`** trên Windows (script tự động set)

4. **Backup best.pt** khi có kết quả tốt:
   ```bash
   copy runs\pothole\yolov12_evc_sa\weights\best.pt best_backup.pt
   ```

