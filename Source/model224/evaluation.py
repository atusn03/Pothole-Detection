"""
evaluation.py
=============
Evaluate YOLOv12 Original (không EVC, không SelfAttn) pothole detection model.

Metrics:
  - Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95
  - Multi-split evaluation: val and/or test
  - Confidence threshold sweep
  - Inference speed summary and report export (txt/json)

Example:
    python evaluation.py
    python evaluation.py --weights best.pt --split both
    python evaluation.py --conf-sweep --conf-min 0.1 --conf-max 0.9 --conf-step 0.1
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import yaml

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
    
    default_weights = "D:\\Side_Project\\Tuan\\Báo cháy\\Source\\model224\\runs\\detect\\runs\\pothole\\yolov12_original4\\weights\\best.pt"
    default_data = _SOURCE_ROOT.parent / "dataset_processed" / "data_processed.yaml"

    parser = argparse.ArgumentParser(description="Evaluate YOLOv12 Original pothole model")
    parser.add_argument("--weights", type=str, default=str(default_weights), 
                       help="Path to .pt weights")
    parser.add_argument("--data", type=str, default=str(default_data), 
                       help="Path to dataset yaml")
    parser.add_argument("--imgsz", type=int, default=640, 
                       help="Validation image size")
    parser.add_argument("--batch", type=int, default=16, 
                       help="Validation batch size")
    parser.add_argument("--device", type=str, default="0", 
                       help="Device: 0,1,... or cpu")
    parser.add_argument("--workers", type=int, default=0, 
                       help="Data loader workers (Windows: recommend 0)")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test", "both"],
        help="Dataset split to evaluate",
    )
    parser.add_argument("--conf", type=float, default=0.25, 
                       help="Confidence threshold for validation")
    parser.add_argument("--iou", type=float, default=0.6, 
                       help="IoU threshold for NMS in validation")
    parser.add_argument("--verbose", action="store_true", 
                       help="Verbose validation output")
    parser.add_argument("--save-json", action="store_true", 
                       help="Save COCO-style json predictions if supported")
    parser.add_argument("--project", type=str, default="runs/evaluate", 
                       help="Output project directory")
    parser.add_argument("--name", type=str, default="yolov12_original_eval", 
                       help="Output run name")

    # Confidence sweep options
    parser.add_argument("--conf-sweep", action="store_true", 
                       help="Run confidence threshold sweep")
    parser.add_argument("--conf-min", type=float, default=0.1, 
                       help="Minimum confidence for sweep")
    parser.add_argument("--conf-max", type=float, default=0.9, 
                       help="Maximum confidence for sweep")
    parser.add_argument("--conf-step", type=float, default=0.1, 
                       help="Step of confidence for sweep")

    return parser.parse_args()


def load_data_info(data_yaml: Path) -> Dict:
    """Load dataset information from YAML file."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"data yaml not found: {data_yaml}")
    with data_yaml.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def f1_score(p: float, r: float) -> float:
    """Calculate F1-score from precision and recall."""
    return 2.0 * p * r / (p + r + 1e-8)


def metrics_to_dict(metrics) -> Dict:
    """Convert YOLO metrics object to dictionary."""
    p = float(getattr(metrics.box, "p", 0.0))
    r = float(getattr(metrics.box, "r", 0.0))
    map50 = float(getattr(metrics.box, "map50", 0.0))
    map5095 = float(getattr(metrics.box, "map", 0.0))

    speed = getattr(metrics, "speed", {}) or {}
    speed_pre = float(speed.get("preprocess", 0.0))
    speed_inf = float(speed.get("inference", 0.0))
    speed_post = float(speed.get("postprocess", 0.0))

    fps = 1000.0 / speed_inf if speed_inf > 0 else 0.0

    result = {
        "precision": p,
        "recall": r,
        "f1": f1_score(p, r),
        "map50": map50,
        "map50_95": map5095,
        "speed_ms": {
            "preprocess": speed_pre,
            "inference": speed_inf,
            "postprocess": speed_post,
        },
        "fps": fps,
    }

    maps = getattr(metrics.box, "maps", None)
    if maps is not None:
        try:
            result["per_class_map50_95"] = [float(x) for x in maps]
        except Exception:
            pass

    return result


def evaluate_one_split(model, args: argparse.Namespace, split: str, 
                       run_name_suffix: str = "") -> Dict:
    """Evaluate model on a single split (val/test)."""
    run_name = args.name if not run_name_suffix else f"{args.name}_{run_name_suffix}"

    t0 = time.time()
    metrics = model.val(
        data=args.data,
        split=split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        conf=args.conf,
        iou=args.iou,
        plots=True,
        verbose=args.verbose,
        save_json=args.save_json,
        project=args.project,
        name=run_name,
        exist_ok=True,
    )
    elapsed = time.time() - t0

    out = metrics_to_dict(metrics)
    out["split"] = split
    out["elapsed_sec"] = elapsed
    out["save_dir"] = str(getattr(metrics, "save_dir", ""))
    return out


def run_conf_sweep(model, args: argparse.Namespace, split: str) -> List[Dict]:
    """Run confidence threshold sweep."""
    rows = []
    conf = args.conf_min
    while conf <= args.conf_max + 1e-9:
        metrics = model.val(
            data=args.data,
            split=split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            conf=round(conf, 4),
            iou=args.iou,
            plots=False,
            verbose=False,
            project=args.project,
            name=f"{args.name}_{split}_conf_{conf:.2f}",
            exist_ok=True,
        )
        m = metrics_to_dict(metrics)
        rows.append(
            {
                "conf": round(conf, 4),
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "map50": m["map50"],
                "map50_95": m["map50_95"],
            }
        )
        conf += args.conf_step
    return rows


def format_summary(results: Dict, class_names: List[str]) -> str:
    """Format evaluation results as human-readable summary."""
    lines = []
    lines.append("=" * 80)
    lines.append("YOLOv12 ORIGINAL - POTHOLE DETECTION EVALUATION REPORT")
    lines.append("=" * 80)
    lines.append(f"Model Architecture: YOLOv12 (Original - No EVC, No SelfAttn)")
    lines.append(f"Classes: {class_names}")
    lines.append("")

    for split_key in ["val", "test"]:
        if split_key not in results:
            continue
        r = results[split_key]
        lines.append("-" * 80)
        lines.append(f"Split: {split_key.upper()}")
        lines.append(f"  Precision      : {r['precision']:.4f}")
        lines.append(f"  Recall         : {r['recall']:.4f}")
        lines.append(f"  F1-score       : {r['f1']:.4f}")
        lines.append(f"  mAP@0.5        : {r['map50']:.4f}")
        lines.append(f"  mAP@0.5:0.95   : {r['map50_95']:.4f}")
        lines.append(f"  FPS            : {r['fps']:.2f}")
        lines.append(f"  Inference (ms) : {r['speed_ms']['inference']:.2f}")
        lines.append(f"  Elapsed (sec)  : {r['elapsed_sec']:.2f}")
        lines.append(f"  Artifacts      : {r['save_dir']}")

    if "conf_sweep" in results:
        lines.append("-" * 80)
        lines.append("Confidence Sweep (sorted by F1, top 5):")
        top5 = sorted(results["conf_sweep"], key=lambda x: x["f1"], reverse=True)[:5]
        for i, row in enumerate(top5, 1):
            lines.append(
                f"  {i}. conf={row['conf']:.2f} | P={row['precision']:.4f} | "
                f"R={row['recall']:.4f} | F1={row['f1']:.4f} | "
                f"mAP50={row['map50']:.4f} | mAP50-95={row['map50_95']:.4f}"
            )

    lines.append("=" * 80)
    return "\n".join(lines)


def main() -> None:
    """Main evaluation pipeline."""
    args = parse_args()
    weights = Path(args.weights)
    data_yaml = Path(args.data)

    if not weights.exists():
        raise FileNotFoundError(f"weights not found: {weights}")

    print(f"\n{'='*80}")
    print(f"Loading model from: {weights}")
    print(f"Dataset YAML:       {data_yaml}")
    print(f"{'='*80}\n")

    data_info = load_data_info(data_yaml)
    class_names = data_info.get("names", ["pothole"])

    # Load model
    model = YOLO(str(weights))

    results = {
        "weights": str(weights),
        "data": str(data_yaml),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "classes": class_names,
        "model_type": "YOLOv12 Original",
    }

    splits = ["val", "test"] if args.split == "both" else [args.split]

    # Evaluate on splits
    for split in splits:
        print(f"\nEvaluating on {split} split...")
        results[split] = evaluate_one_split(model, args, split, run_name_suffix=split)

    # Confidence sweep if requested
    if args.conf_sweep:
        sweep_split = "test" if "test" in splits else splits[0]
        print(f"\nRunning confidence sweep on {sweep_split} split...")
        results["conf_sweep"] = run_conf_sweep(model, args, split=sweep_split)

    # Save results
    report_dir = Path(args.project) / args.name
    report_dir.mkdir(parents=True, exist_ok=True)
    report_txt = report_dir / "evaluation_results.txt"
    report_json = report_dir / "evaluation_results.json"

    summary_text = format_summary(results, class_names)
    print("\n" + summary_text)

    report_txt.write_text(summary_text + "\n", encoding="utf-8")
    report_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n✅ Saved text report : {report_txt}")
    print(f"✅ Saved json report : {report_json}\n")


if __name__ == "__main__":
    main()
