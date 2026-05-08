"""
train_upgraded.py
=================
Upgraded training entrypoint for pothole detection.

Goals:
1) Better support for small potholes (default to P2 head model if available).
2) Faster epoch time on RTX 3050 6GB via a dedicated fast profile.
3) Keep stage1/stage2 flow for quality when needed.

Examples:
    python train_upgraded.py --profile fast
    python train_upgraded.py --profile stage1 --epochs 120
    python train_upgraded.py --profile stage2 --weights runs/pothole/exp/weights/best.pt
"""

import argparse
import gc
import importlib
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import yaml
from rich.console import Console
from rich.table import Table


_THIS_FILE = Path(__file__).resolve()
_SOURCE_ROOT = _THIS_FILE.parent.parent
_YOLOV12_ROOT = _SOURCE_ROOT / "yolov12"

if _YOLOV12_ROOT.exists():
    _yolo_root_str = str(_YOLOV12_ROOT)
    if _yolo_root_str not in sys.path:
        sys.path.insert(0, _yolo_root_str)

import custom_yolo  # noqa: F401

YOLO = importlib.import_module("ultralytics").YOLO
console = Console()


def cleanup_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def check_env() -> None:
    console.rule("[bold cyan]Environment")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column(style="bold yellow")
    table.add_column(style="white")
    table.add_row("Python", sys.version.split()[0])
    table.add_row("PyTorch", torch.__version__)
    table.add_row("CUDA", torch.version.cuda or "N/A")
    table.add_row("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        table.add_row("VRAM", f"{vram:.1f} GB")
    console.print(table)
    console.print()


def parse_data_yaml(data_yaml: str) -> dict:
    with open(data_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def print_data_info(cfg: dict) -> None:
    console.rule("[bold cyan]Dataset")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column(style="bold cyan")
    table.add_column(style="white")
    table.add_row("train", str(cfg.get("train", "N/A")))
    table.add_row("val", str(cfg.get("val", "N/A")))
    table.add_row("test", str(cfg.get("test", "N/A")))
    table.add_row("nc", str(cfg.get("nc", "N/A")))
    table.add_row("names", str(cfg.get("names", "N/A")))
    console.print(table)
    console.print()


class EpochLogger:
    def __init__(self, log_file: str):
        self.log_file = log_file
        self._header_written = False

    def on_train_epoch_end(self, trainer):
        epoch = trainer.epoch + 1
        metrics = getattr(trainer, "metrics", {}) or {}
        loss = trainer.loss.item() if hasattr(trainer.loss, "item") else float(trainer.loss)

        prec = float(metrics.get("metrics/precision(B)", 0.0) or 0.0)
        rec = float(metrics.get("metrics/recall(B)", 0.0) or 0.0)
        map50 = float(metrics.get("metrics/mAP50(B)", 0.0) or 0.0)
        map95 = float(metrics.get("metrics/mAP50-95(B)", 0.0) or 0.0)

        console.print(
            f"[dim]Epoch {epoch:>4d} | Loss {loss:.4f} | "
            f"P {prec:.3f} | R {rec:.3f} | mAP50 {map50:.3f} | mAP50-95 {map95:.3f}[/dim]"
        )

        if not self._header_written:
            with open(self.log_file, "w", encoding="utf-8") as f:
                f.write("epoch,loss,precision,recall,mAP50,mAP50-95\n")
            self._header_written = True

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{loss:.6f},{prec:.6f},{rec:.6f},{map50:.6f},{map95:.6f}\n")


def validate_paths(args) -> None:
    data_path = Path(args.data)
    model_path = Path(args.model)
    if not data_path.exists():
        raise FileNotFoundError(f"Data YAML not found: {data_path}")
    if not model_path.exists() and not args.weights and not args.resume:
        raise FileNotFoundError(f"Model YAML not found: {model_path}")
    if args.weights:
        weights_path = Path(args.weights)
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights not found: {weights_path}")


def build_profile(profile: str, close_mosaic: int) -> dict:
    if profile == "fast":
        return {
            "close_mosaic": 8,
            "multi_scale": False,
            "mosaic": 0.2,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "degrees": 2.0,
            "translate": 0.04,
            "scale": 0.30,
            "shear": 0.0,
            "perspective": 0.0,
            "hsv_h": 0.010,
            "hsv_s": 0.45,
            "hsv_v": 0.30,
            "erasing": 0.0,
            "box": 7.5,
            "cls": 0.40,
            "dfl": 1.5,
            "cos_lr": False,
            "val": False,
            "plots": False,
            "save_period": -1,
            "verbose": False,
        }

    if profile == "stage1":
        return {
            "close_mosaic": max(close_mosaic, 12),
            "multi_scale": True,
            "mosaic": 0.7,
            "mixup": 0.1,
            "copy_paste": 0.15,
            "degrees": 4.0,
            "translate": 0.10,
            "scale": 0.70,
            "shear": 2.0,
            "perspective": 0.0005,
            "hsv_h": 0.020,
            "hsv_s": 0.80,
            "hsv_v": 0.50,
            "erasing": 0.20,
            "box": 8.0,
            "cls": 0.4,
            "dfl": 1.8,
            "cos_lr": False,
            "val": True,
            "plots": False,
            "save_period": -1,
            "verbose": False,
        }

    return {
        "close_mosaic": 0,
        "multi_scale": False,
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "degrees": 1.0,
        "translate": 0.02,
        "scale": 0.25,
        "shear": 0.0,
        "perspective": 0.0,
        "hsv_h": 0.010,
        "hsv_s": 0.50,
        "hsv_v": 0.30,
        "erasing": 0.0,
        "box": 9.0,
        "cls": 0.35,
        "dfl": 2.0,
        "cos_lr": True,
        "val": True,
        "plots": False,
        "save_period": -1,
        "verbose": False,
    }


def parse_args() -> argparse.Namespace:
    default_data = _SOURCE_ROOT.parent / "dataset_processed" / "data_processed.yaml"
    default_model_p2 = _THIS_FILE.parent / "yolov12_evc_sa_p2.yaml"
    default_model = default_model_p2 if default_model_p2.exists() else _THIS_FILE.parent / "yolov12_evc_sa.yaml"

    parser = argparse.ArgumentParser(description="Upgraded YOLOv12 training for small potholes")
    parser.add_argument("--data", type=str, default=str(default_data))
    parser.add_argument("--model", type=str, default=str(default_model))
    parser.add_argument("--weights", type=str, default="")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--project", type=str, default="runs/pothole")
    parser.add_argument("--name", type=str, default="yolov12_evc_sa_p2_upgraded")
    parser.add_argument("--resume", action="store_true")

    parser.add_argument(
        "--profile",
        type=str,
        default="fast",
        choices=["fast", "stage1", "stage2"],
        help="fast=shorter epoch, stage1=strong aug, stage2=fine-tune",
    )

    parser.add_argument("--optimizer", type=str, default="AdamW", choices=["SGD", "Adam", "AdamW", "auto"])
    parser.add_argument("--lr0", type=float, default=8e-4)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--cache", type=str, default="disk", choices=["ram", "disk", ""])
    parser.add_argument("--close-mosaic", type=int, default=12)
    parser.add_argument("--log-file", type=str, default="train_upgraded_log.csv")
    parser.add_argument(
        "--skip-final-val",
        action="store_true",
        help="Skip final validation pass when profile fast disables per-epoch validation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if os.name == "nt" and args.workers < 0:
        args.workers = 0

    if args.batch == -1:
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            args.batch = 4 if vram_gb >= 6.0 else 2
        else:
            args.batch = 2

    validate_paths(args)
    check_env()
    data_cfg = parse_data_yaml(args.data)
    print_data_info(data_cfg)

    if args.profile == "stage2" and not args.weights and not args.resume:
        console.print(
            "[yellow]stage2 should start from trained weights. Use --weights path/to/best.pt[/yellow]"
        )

    profile_cfg = build_profile(args.profile, args.close_mosaic)

    model = None
    try:
        console.rule("[bold cyan]Model Initialization")
        cleanup_gpu_memory()

        if args.resume:
            last_ckpt = Path(args.project) / args.name / "weights" / "last.pt"
            if not last_ckpt.exists():
                raise FileNotFoundError(f"Checkpoint not found: {last_ckpt}")
            model = YOLO(str(last_ckpt))
            console.print(f"[green]Resume from: {last_ckpt}[/green]")
        elif args.weights:
            model = YOLO(args.weights)
            console.print(f"[green]Load weights: {args.weights}[/green]")
        else:
            model = YOLO(args.model)
            console.print(f"[green]Build from YAML: {args.model}[/green]")

        logger = EpochLogger(args.log_file)
        model.add_callback("on_train_epoch_end", logger.on_train_epoch_end)

        console.rule("[bold cyan]Training Start")
        console.print(
            f"profile={args.profile}, epochs={args.epochs}, imgsz={args.imgsz}, "
            f"batch={args.batch}, workers={args.workers}, device={args.device}"
        )

        t0 = time.time()
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=args.project,
            name=args.name,
            resume=args.resume,
            optimizer=args.optimizer,
            lr0=args.lr0,
            lrf=args.lrf,
            warmup_epochs=args.warmup,
            patience=args.patience,
            amp=args.amp,
            cache=args.cache if args.cache else False,
            close_mosaic=profile_cfg["close_mosaic"],
            multi_scale=profile_cfg["multi_scale"],
            mosaic=profile_cfg["mosaic"],
            mixup=profile_cfg["mixup"],
            copy_paste=profile_cfg["copy_paste"],
            degrees=profile_cfg["degrees"],
            translate=profile_cfg["translate"],
            scale=profile_cfg["scale"],
            shear=profile_cfg["shear"],
            perspective=profile_cfg["perspective"],
            fliplr=0.5,
            flipud=0.0,
            hsv_h=profile_cfg["hsv_h"],
            hsv_s=profile_cfg["hsv_s"],
            hsv_v=profile_cfg["hsv_v"],
            erasing=profile_cfg["erasing"],
            box=profile_cfg["box"],
            cls=profile_cfg["cls"],
            dfl=profile_cfg["dfl"],
            cos_lr=profile_cfg["cos_lr"],
            val=profile_cfg["val"],
            plots=profile_cfg["plots"],
            save=True,
            save_period=profile_cfg["save_period"],
            verbose=profile_cfg["verbose"],
        )

        elapsed = time.time() - t0
        h = int(elapsed // 3600)
        m = int((elapsed % 3600) // 60)
        s = int(elapsed % 60)
        console.print(f"\n[bold green]Training completed in {h}h {m}m {s}s[/bold green]")

        best_pt = Path(args.project) / args.name / "weights" / "best.pt"
        console.print(f"Best weights: [cyan]{best_pt}[/cyan]")
        console.print(f"Log file: [cyan]{args.log_file}[/cyan]")

        if not profile_cfg["val"] and not args.skip_final_val and best_pt.exists():
            console.rule("[bold cyan]Final Validation")
            val_out = model.val(
                data=args.data,
                split="val",
                imgsz=args.imgsz,
                batch=max(1, min(args.batch, 8)),
                device=args.device,
                workers=max(0, min(args.workers, 2)),
                plots=False,
                verbose=False,
                project=args.project,
                name=f"{args.name}_final_val",
                exist_ok=True,
            )
            map50 = float(getattr(val_out.box, "map50", 0.0))
            map95 = float(getattr(val_out.box, "map", 0.0))
            console.print(f"[green]Final val mAP50={map50:.4f}, mAP50-95={map95:.4f}[/green]")

        _ = results

    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
            console.print(f"[red]OOM/CUDA error: {e}[/red]")
            console.print(
                f"[yellow]Try: --batch {max(1, args.batch // 2)} --imgsz {max(384, args.imgsz - 64)}[/yellow]"
            )
        else:
            console.print(f"[red]Runtime error: {e}[/red]")
        console.print(traceback.format_exc())
    except KeyboardInterrupt:
        console.print("[yellow]Training interrupted by user.[/yellow]")
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        console.print(traceback.format_exc())
    finally:
        cleanup_gpu_memory()
        if model is not None:
            try:
                del model
            except Exception:
                pass
        console.print("[cyan]Cleanup done.[/cyan]")


if __name__ == "__main__":
    main()
