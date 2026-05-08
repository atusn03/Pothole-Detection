"""
compare_models.py
=================
So sánh kết quả giữa các phiên bản mô hình khác nhau.

So sánh:
  - Model224 (YOLOv12 Original) - Baseline
  - Model164 (YOLOv12 + R_ELAN + EVC + SelfAttn)
  - Model184 (YOLOv12 + EVC + SelfAttn P2)
"""

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


def load_eval_results(json_path: Path) -> Dict:
    """Load evaluation results from JSON."""
    if not json_path.exists():
        return {}
    
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_model_metrics(eval_dir: Path) -> Dict:
    """Extract key metrics from model evaluation directory."""
    json_file = eval_dir / "evaluation_results.json"
    
    if not json_file.exists():
        return None
    
    data = load_eval_results(json_file)
    
    # Extract test split metrics
    if "test" not in data:
        return None
    
    test_metrics = data["test"]
    
    return {
        "precision": test_metrics.get("precision", 0),
        "recall": test_metrics.get("recall", 0),
        "f1": test_metrics.get("f1", 0),
        "map50": test_metrics.get("map50", 0),
        "map50_95": test_metrics.get("map50_95", 0),
        "fps": test_metrics.get("fps", 0),
        "inference_time_ms": test_metrics.get("speed_ms", {}).get("inference", 0),
    }


def compare_models() -> None:
    """Compare all models."""
    base_path = Path(__file__).parent.parent
    
    models = {
        "Model224 (YOLOv12 Original)": base_path / "model224" / "runs" / "evaluate",
        "Model164 (EVC+SA)": base_path / "model164" / "runs" / "evaluate",
        "Model184 (EVC+SA P2)": base_path / "model184" / "runs" / "evaluate",
    }
    
    results = {}
    
    print("\n" + "="*100)
    print("MODEL COMPARISON - YOLOv12 Pothole Detection")
    print("="*100 + "\n")
    
    for model_name, eval_path in models.items():
        print(f"Loading {model_name}...")
        
        # Find latest evaluation
        if eval_path.exists():
            eval_dirs = sorted(eval_path.glob("*"))
            if eval_dirs:
                latest_eval = eval_dirs[-1]
                metrics = get_model_metrics(latest_eval)
                if metrics:
                    results[model_name] = metrics
                    print(f"  ✓ Found evaluation at {latest_eval}")
                else:
                    print(f"  ✗ No metrics found")
            else:
                print(f"  ✗ No evaluation directories found")
        else:
            print(f"  ✗ Path not found: {eval_path}")
    
    if not results:
        print("\n❌ No evaluation results found!")
        return
    
    # Create comparison table
    df = pd.DataFrame(results).T
    df = df.round(4)
    
    print("\n" + "-"*100)
    print("DETAILED COMPARISON TABLE")
    print("-"*100)
    print(df.to_string())
    
    # Highlight improvements
    print("\n" + "-"*100)
    print("KEY OBSERVATIONS")
    print("-"*100)
    
    if len(results) > 1:
        baseline = results.get("Model224 (YOLOv12 Original)")
        if baseline:
            print(f"\nBaseline (Model224):")
            print(f"  mAP50:        {baseline['map50']:.4f}")
            print(f"  mAP50-95:     {baseline['map50_95']:.4f}")
            print(f"  F1-score:     {baseline['f1']:.4f}")
            print(f"  FPS:          {baseline['fps']:.2f}")
            print(f"  Inference:    {baseline['inference_time_ms']:.2f} ms")
            
            # Compare with other models
            for model_name, metrics in results.items():
                if model_name == "Model224 (YOLOv12 Original)":
                    continue
                
                print(f"\n{model_name}:")
                improvement_f1 = (metrics['f1'] - baseline['f1']) / baseline['f1'] * 100
                improvement_map50 = (metrics['map50'] - baseline['map50']) / baseline['map50'] * 100
                improvement_fps = (metrics['fps'] - baseline['fps']) / baseline['fps'] * 100
                
                print(f"  F1 improvement:       {improvement_f1:+.2f}%")
                print(f"  mAP50 improvement:    {improvement_map50:+.2f}%")
                print(f"  FPS change:           {improvement_fps:+.2f}%")
    
    print("\n" + "="*100 + "\n")


if __name__ == "__main__":
    compare_models()
