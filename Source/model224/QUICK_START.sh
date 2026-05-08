"""
Quick Start - YOLOv12 Original (Model224)
==========================================

Hướng dẫn nhanh để training và evaluation.
"""

# 1. TRAINING CƠ BẢN
# =================
# python train.py

# Output: runs/pothole/yolov12_original/weights/best.pt


# 2. EVALUATION TRÊN TEST SET
# ============================
# python evaluation.py --weights runs/pothole/yolov12_original/weights/best.pt --split test

# Output: runs/evaluate/yolov12_original_eval/evaluation_results.txt


# 3. TRAINING VỚI CUSTOM PARAMETERS
# ==================================
# python train.py \
#     --epochs 150 \
#     --batch 16 \
#     --imgsz 640 \
#     --device 0 \
#     --lr0 0.01 \
#     --name yolov12_original_v1


# 4. CONFIDENCE SWEEP (TÌM NGƯỠNG TỐI ƯU)
# ========================================
# python evaluation.py \
#     --weights runs/pothole/yolov12_original/weights/best.pt \
#     --split test \
#     --conf-sweep \
#     --conf-min 0.1 \
#     --conf-max 0.9 \
#     --conf-step 0.05


# 5. FULL PIPELINE
# ================
# Step 1: Train
python train.py --epochs 150 --batch 16 --imgsz 640 --name yolov12_original_full --device 0

# Step 2: Evaluate on test
python evaluation.py \
    --weights runs/pothole/yolov12_original_full/weights/best.pt \
    --split test \
    --name yolov12_original_full_eval

# Step 3: Confidence sweep
python evaluation.py \
    --weights runs/pothole/yolov12_original_full/weights/best.pt \
    --split test \
    --conf-sweep \
    --conf-step 0.05 \
    --name yolov12_original_full_sweep


# 6. SỬ DỤNG PRE-TRAINED YOLOv12n
# ================================
# Nếu muốn dùng pre-trained weights từ Ultralytics:
# python -c "from ultralytics import YOLO; m = YOLO('yolov12n.pt'); r = m.train(data='../../dataset_processed/data_processed.yaml', epochs=100, batch=16)"
