"""
train.py
========
Training script for YOLOv12 Original (không EVC, không SelfAttn) pothole detection.

Sử dụng YOLOv12 kiến trúc gốc để so sánh hiệu suất với các phiên bản tùy chỉnh.

Example:
    python train.py
    python train.py --epochs 100 --imgsz 640 --batch 16
    python train.py --device 0 --workers 4
"""

import argparse
import sys
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    # Fallback: kiếm source/yolov12
    _THIS_FILE = Path(__file__).resolve()
    _SOURCE_ROOT = _THIS_FILE.parent.parent
    _YOLOV12_ROOT = _SOURCE_ROOT / "yolov12"
    
    if _YOLOV12_ROOT.exists():
        _yolo_root_str = str(_YOLOV12_ROOT)
        if _yolo_root_str not in sys.path:
            sys.path.insert(0, _yolo_root_str)
    
    from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    _THIS_FILE = Path(__file__).resolve()
    _SOURCE_ROOT = _THIS_FILE.parent.parent
    
    default_data = _SOURCE_ROOT.parent / "dataset_processed" / "data_processed.yaml"
    default_model = _THIS_FILE.parent / "yolov12_original.yaml"

    parser = argparse.ArgumentParser(description="Train YOLOv12 Original pothole detector")
    
    # Model and data
    parser.add_argument("--model", type=str, default=str(default_model),
                       help="Path to YOLOv12 YAML config")
    parser.add_argument("--data", type=str, default=str(default_data),
                       help="Path to dataset YAML")
    
    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of epochs to train")
    parser.add_argument("--batch", type=int, default=16,
                       help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640,
                       help="Image size (H, W)")
    parser.add_argument("--device", type=str, default="0",
                       help="Device: gpu id, or cpu")
    parser.add_argument("--workers", type=int, default=0,
                       help="Number of data loader workers (Windows: recommend 0)")
    
    # Learning rate and optimizer
    parser.add_argument("--lr0", type=float, default=0.01,
                       help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01,
                       help="Final learning rate factor (lr_final = lr0 * lrf)")
    parser.add_argument("--momentum", type=float, default=0.937,
                       help="SGD momentum")
    parser.add_argument("--weight-decay", type=float, default=0.0005,
                       help="Weight decay (L2 regularization)")
    
    # Data augmentation
    parser.add_argument("--hsv-h", type=float, default=0.015,
                       help="HSV-Hue augmentation")
    parser.add_argument("--hsv-s", type=float, default=0.7,
                       help="HSV-Saturation augmentation")
    parser.add_argument("--hsv-v", type=float, default=0.4,
                       help="HSV-Value augmentation")
    parser.add_argument("--degrees", type=float, default=0.0,
                       help="Rotation augmentation (degrees)")
    parser.add_argument("--translate", type=float, default=0.1,
                       help="Translation augmentation")
    parser.add_argument("--scale", type=float, default=0.5,
                       help="Scale augmentation")
    parser.add_argument("--flipud", type=float, default=0.0,
                       help="Vertical flip probability")
    parser.add_argument("--fliplr", type=float, default=0.5,
                       help="Horizontal flip probability")
    parser.add_argument("--mosaic", type=float, default=1.0,
                       help="Mosaic augmentation")
    parser.add_argument("--mixup", type=float, default=0.1,
                       help="Mixup augmentation")
    
    # Other training options
    parser.add_argument("--patience", type=int, default=20,
                       help="Early stopping patience")
    parser.add_argument("--save-period", type=int, default=-1,
                       help="Save checkpoint every N epochs (-1 = never)")
    parser.add_argument("--project", type=str, default="runs/pothole",
                       help="Project directory")
    parser.add_argument("--name", type=str, default="yolov12_original",
                       help="Run name")
    parser.add_argument("--exist-ok", action="store_true",
                       help="Overwrite existing project/name")
    parser.add_argument("--seed", type=int, default=0,
                       help="Random seed")
    parser.add_argument("--verbose", action="store_true",
                       help="Verbose output")
    
    return parser.parse_args()


def main() -> None:
    """Main training pipeline."""
    args = parse_args()
    
    model_yaml = Path(args.model)
    data_yaml = Path(args.data)
    
    if not model_yaml.exists():
        raise FileNotFoundError(f"Model YAML not found: {model_yaml}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Data YAML not found: {data_yaml}")
    
    print(f"\n{'='*80}")
    print(f"YOLOv12 ORIGINAL - POTHOLE DETECTION TRAINING")
    print(f"{'='*80}")
    print(f"Model config : {model_yaml}")
    print(f"Data config  : {data_yaml}")
    print(f"Epochs       : {args.epochs}")
    print(f"Batch size   : {args.batch}")
    print(f"Image size   : {args.imgsz}")
    print(f"Device       : {args.device}")
    print(f"{'='*80}\n")
    
    # Initialize model from YAML
    model = YOLO(str(model_yaml))
    
    # Train
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        
        # Learning rate
        lr0=args.lr0,
        lrf=args.lrf,
        
        # Optimizer
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        
        # Augmentation
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        flipud=args.flipud,
        fliplr=args.fliplr,
        mosaic=args.mosaic,
        mixup=args.mixup,
        
        # Early stopping
        patience=args.patience,
        
        # Project
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        
        # Seed
        seed=args.seed,
        
        # Verbose
        verbose=args.verbose,
    )
    
    print(f"\n{'='*80}")
    print(f"✅ Training completed!")
    print(f"   Results saved to: {results.save_dir}")
    print(f"   Best weights   : {results.save_dir}/weights/best.pt")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
