# Model224: YOLOv12 Original Baseline

## Mục đích

Model224 là phiên bản **baseline** sử dụng kiến trúc **YOLOv12 gốc** để:
- So sánh hiệu suất với các phiên bản có tùy chỉnh (EVC block, SelfAttn, v.v.)
- Đánh giá hiệu quả của các cải tiến kiến trúc
- Cung cấp điểm chuẩn (benchmark) cho phát hiện lỗ hổng đường

## Kiến trúc

- **Backbone**: YOLOv12 gốc (P1-P5)
- **Head**: YOLOv12 gốc (P3-P5 detection)
- **Các module sử dụng**: Conv, C3k2, A2C2f, Detect
- **Không sử dụng**: EVCBlock, SelfAttn, R_ELAN

## Cấu trúc folder

```
model224/
├── yolov12_original.yaml     # Cấu hình mô hình
├── train.py                  # Script training
├── evaluation.py             # Script đánh giá
├── README.md                 # Tài liệu này
└── runs/                     # Output folder (được tạo tự động)
    ├── training/
    └── evaluation/
```

## Cách sử dụng

### 1. Training

```bash
# Training cơ bản
python train.py

# Với parameters tùy chỉnh
python train.py \
    --epochs 150 \
    --batch 16 \
    --imgsz 640 \
    --device 0 \
    --workers 4 \
    --name yolov12_original_v1
```

**Các tham số quan trọng:**
- `--epochs`: Số epoch training (mặc định: 100)
- `--batch`: Batch size (mặc định: 16)
- `--imgsz`: Kích thước input image (mặc định: 640)
- `--device`: GPU device ID (mặc định: 0)
- `--workers`: Số worker cho data loader (Windows: dùng 0)
- `--lr0`: Learning rate ban đầu (mặc định: 0.01)
- `--patience`: Early stopping patience (mặc định: 20)

**Output training:**
```
runs/pothole/yolov12_original/
├── weights/
│   ├── best.pt           # Best checkpoint
│   └── last.pt           # Last checkpoint
├── train_results.csv
└── plots/
```

### 2. Evaluation

```bash
# Đánh giá cơ bản
python evaluation.py --weights runs/pothole/yolov12_original/weights/best.pt

# Đánh giá trên cả val và test
python evaluation.py \
    --weights runs/pothole/yolov12_original/weights/best.pt \
    --split both

# Chạy confidence sweep
python evaluation.py \
    --weights runs/pothole/yolov12_original/weights/best.pt \
    --conf-sweep \
    --conf-min 0.1 \
    --conf-max 0.9 \
    --conf-step 0.05
```

**Các tham số:**
- `--weights`: Đường dẫn tới file .pt weights
- `--split`: Đánh giá trên "val", "test", hoặc "both"
- `--conf`: Confidence threshold (mặc định: 0.25)
- `--iou`: IoU threshold cho NMS (mặc định: 0.6)
- `--imgsz`: Input size cho validation (mặc định: 640)
- `--batch`: Batch size (mặc định: 8)
- `--conf-sweep`: Chạy confidence threshold sweep

**Output evaluation:**
```
runs/evaluate/yolov12_original_eval/
├── evaluation_results.txt    # Text report
├── evaluation_results.json   # JSON report
└── confidence_matrices/      # Confusion matrices (nếu có)
```

## Kết quả mong đợi

Model224 là baseline, kết quả sẽ dùng để so sánh với:
- **Model164**: YOLOv12 + R_ELAN + EVCBlock + SelfAttn
- **Model184**: YOLOv12 + EVCBlock + SelfAttn (P2 stage)
- Các phiên bản khác

### Metrics chính:
- **Precision**: Độ chính xác của predictions
- **Recall**: Tỷ lệ phát hiện được
- **F1**: Trung bình hài hòa của Precision/Recall
- **mAP@0.5**: Mean Average Precision tại IoU=0.5
- **mAP@0.5:0.95**: Mean Average Precision tại IoU=0.5 đến 0.95
- **FPS**: Frames per second (inference speed)

## Workflow đặc trưng

### Full Pipeline:
```bash
# 1. Training
python train.py --epochs 150 --batch 16 --name yolov12_orig_full

# 2. Evaluation trên test set
python evaluation.py \
    --weights runs/pothole/yolov12_orig_full/weights/best.pt \
    --split test

# 3. Confidence sweep để tìm ngưỡng tối ưu
python evaluation.py \
    --weights runs/pothole/yolov12_orig_full/weights/best.pt \
    --split test \
    --conf-sweep \
    --conf-step 0.05
```

## Lưu ý

- **Windows**: Đặt `--workers 0` trong training/evaluation
- **GPU Memory**: Nếu OOM, giảm batch size hoặc imgsz
- **Dataset**: Đảm bảo dataset YAML tại `../../dataset_processed/data_processed.yaml`
- **Custom Modules**: Script không cần `custom_yolo.py` vì chỉ dùng YOLOv12 gốc

## Comparison Table

Sau khi training xong, hãy so sánh kết quả:

| Model | Architecture | Precision | Recall | F1 | mAP50 | mAP50-95 | FPS |
|-------|---|---|---|---|---|---|---|
| Model224 | YOLOv12 Original | ? | ? | ? | ? | ? | ? |
| Model164 | YOLOv12 + EVC + SA | ? | ? | ? | ? | ? | ? |
| Model184 | YOLOv12 + EVC + SA P2 | ? | ? | ? | ? | ? | ? |

## Troubleshooting

### 1. ModuleNotFoundError: No module named 'ultralytics'
```bash
# Install từ requirements.txt trong yolov12/
cd ../yolov12
pip install -r requirements.txt
```

### 2. Dataset YAML not found
```bash
# Kiểm tra file tồn tại
# Mặc định: ../../dataset_processed/data_processed.yaml
```

### 3. CUDA out of memory
```bash
# Giảm batch size
python train.py --batch 8 --imgsz 416
```

### 4. Windows dataloader slow
```bash
# Luôn dùng --workers 0 trên Windows
python train.py --workers 0
```

## Contact & Support

Thư mục liên quan:
- **Dataset**: `../../dataset_processed/`
- **Source YOLOv12**: `../yolov12/`
- **Các model khác**: `../model164/`, `../model184/`, ...

---

**Tạo lúc**: 2026-04-22
**Mục đích**: Baseline YOLOv12 Original để benchmark các phiên bản tùy chỉnh
