"""
train.py
========
Huấn luyện mô hình YOLOv12 + R-ELAN + EVCBlock + SelfAttention
cho bài toán phát hiện ổ gà (Pothole Detection).

Cách chạy:
    python train.py
    python train.py --data path/to/data.yaml --epochs 100 --imgsz 640 --batch 16

Yêu cầu:
    pip install ultralytics>=8.3.0 torch torchvision
    pip install matplotlib seaborn pandas pyyaml rich
"""

import argparse
import importlib
import os
import sys
import time
import traceback
import gc
from pathlib import Path

import torch
import yaml
from rich.console import Console
from rich.table import Table

# ── Đảm bảo dùng bản yolov12 local trong Source/yolov12 ──────────────────────
_THIS_FILE = Path(__file__).resolve()
_SOURCE_ROOT = _THIS_FILE.parent.parent
_YOLOV12_ROOT = _SOURCE_ROOT / "yolov12"

if _YOLOV12_ROOT.exists():
    _yolo_root_str = str(_YOLOV12_ROOT)
    if _yolo_root_str not in sys.path:
        sys.path.insert(0, _yolo_root_str)

# ── Import module tùy chỉnh TRƯỚC KHI tạo model ──────────────────────────────
import custom_yolo  # noqa: F401  — tự động đăng ký R_ELAN, EVCBlock, SelfAttn

YOLO = importlib.import_module("ultralytics").YOLO

console = Console()


# =============================================================================
# Validation & Safety Checks
# =============================================================================

def validate_training_config(args) -> bool:
    """Kiểm tra toàn bộ cấu hình trước khi train."""
    console.rule("[bold yellow]✓ Kiểm tra cấu hình")
    errors = []
    
    # 1. Kiểm tra file YAML
    data_yaml = Path(args.data)
    if not data_yaml.exists():
        errors.append(f"❌ Data YAML không tồn tại: {data_yaml}")
    
    model_yaml = Path(args.model)
    if not model_yaml.exists():
        errors.append(f"❌ Model YAML không tồn tại: {model_yaml}")
    
    # 2. Kiểm tra weights nếu dùng pretrained
    if args.weights and args.weights.strip():
        weights_path = Path(args.weights)
        if not weights_path.exists():
            errors.append(f"❌ Weights không tồn tại: {weights_path}")
    
    # 3. Kiểm tra GPU/CUDA
    if args.device != "cpu":
        if not torch.cuda.is_available():
            console.print("[yellow]⚠️  CUDA không khả dụng. Sẽ dùng CPU (chậm hơn).[/yellow]")
            args.device = "cpu"
        else:
            try:
                gpu_mem_total = torch.cuda.get_device_properties(0).total_memory / 1e9
                gpu_mem_reserved = torch.cuda.memory_reserved(0) / 1e9
                console.print(f"[cyan]GPU Memory: {gpu_mem_total:.1f}GB (reserved: {gpu_mem_reserved:.1f}GB)[/cyan]")
                
                # Cảnh báo nếu batch size quá lớn cho GPU
                if args.batch > 16 and gpu_mem_total < 6:
                    console.print(
                        f"[yellow]⚠️  Batch {args.batch} có thể quá lớn cho GPU {gpu_mem_total:.1f}GB. "
                        "Giữ nguyên theo thiết lập của bạn.[/yellow]"
                    )
            except Exception as e:
                errors.append(f"❌ Lỗi kiểm tra GPU: {e}")
    
    # 4. Kiểm tra imgsz hợp lý
    if args.imgsz < 320 or args.imgsz > 1280:
        errors.append(f"❌ imgsz={args.imgsz} không hợp lệ. Nên dùng 320-1280")
    
    # 5. Kiểm tra dataset directories từ YAML
    if data_yaml.exists():
        try:
            with open(data_yaml) as f:
                data_cfg = yaml.safe_load(f) or {}
            
            for split in ["train", "val", "test"]:
                split_path = data_cfg.get(split)
                if split_path:
                    full_path = Path(split_path) if Path(split_path).is_absolute() else data_yaml.parent / split_path
                    if not full_path.exists():
                        errors.append(f"⚠️  {split} path không tồn tại: {full_path}")
        except Exception as e:
            console.print(f"[yellow]⚠️  Không thể parse data.yaml: {e}[/yellow]")
    
    if errors:
        console.print("[red]Các lỗi tìm thấy:[/red]")
        for err in errors:
            console.print(f"  {err}")
        return False
    
    console.print("[green]✅ Toàn bộ cấu hình hợp lệ[/green]\n")
    return True


def cleanup_gpu_memory():
    """Xóa cache GPU để tránh OOM."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def adjust_imgsz_to_stride(imgsz: int, stride: int = 32, min_size: int = 320, max_size: int = 1280) -> int:
    """Đảm bảo imgsz nằm trong range và chia hết cho stride."""
    imgsz = max(min_size, min(max_size, int(imgsz)))
    if stride <= 1:
        return imgsz
    if imgsz % stride == 0:
        return imgsz

    # Ưu tiên làm tròn lên để giữ nhiều chi tiết cho object nhỏ.
    adjusted = ((imgsz + stride - 1) // stride) * stride
    return max(min_size, min(max_size, adjusted))


# =============================================================================
# Helpers
# =============================================================================

def check_env():
    """In thông tin môi trường trước khi train."""
    console.rule("[bold cyan]🔍 Kiểm tra môi trường")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column(style="bold yellow")
    table.add_column(style="white")

    table.add_row("Python",  sys.version.split()[0])
    table.add_row("PyTorch", torch.__version__)
    table.add_row("CUDA",    torch.version.cuda or "Không có")
    table.add_row(
        "GPU",
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    )
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        table.add_row("VRAM", f"{vram:.1f} GB")

    console.print(table)
    console.print()


def load_data_config(data_yaml: str) -> dict:
    """Đọc và in thông tin data.yaml."""
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    console.rule("[bold cyan]📂 Cấu hình Dataset")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column(style="bold yellow")
    table.add_column(style="white")

    table.add_row("Train",  str(cfg.get("train", "N/A")))
    table.add_row("Val",    str(cfg.get("val",   "N/A")))
    table.add_row("Test",   str(cfg.get("test",  "N/A")))
    table.add_row("nc",     str(cfg.get("nc",    "N/A")))
    table.add_row("names",  str(cfg.get("names", "N/A")))

    console.print(table)
    console.print()
    return cfg


def print_train_summary(results):
    """In bảng tóm tắt kết quả sau khi train xong."""
    console.rule("[bold green]📊 Kết quả Huấn luyện")

    # Lấy metrics từ results object của Ultralytics
    try:
        metrics = results.results_dict
    except Exception:
        metrics = {}

    table = Table(title="Metrics cuối epoch", style="green")
    table.add_column("Metric",    style="bold cyan", justify="left")
    table.add_column("Giá trị",   style="white",     justify="right")

    metric_map = {
        "metrics/precision(B)":   "Precision",
        "metrics/recall(B)":      "Recall",
        "metrics/mAP50(B)":       "mAP@0.5",
        "metrics/mAP50-95(B)":    "mAP@0.5:0.95",
        "train/box_loss":         "Box Loss (train)",
        "train/cls_loss":         "Cls Loss (train)",
        "train/dfl_loss":         "DFL Loss (train)",
        "val/box_loss":           "Box Loss (val)",
        "val/cls_loss":           "Cls Loss (val)",
    }

    for key, label in metric_map.items():
        val = metrics.get(key, None)
        if val is not None:
            table.add_row(label, f"{val:.4f}")

    console.print(table)


def get_small_pothole_focus_params() -> dict:
    """Cấu hình augment cố định, nhẹ hơn để giảm độ phức tạp cho bài toán pothole nhỏ."""
    return {
        "close_mosaic": 4,
        "multi_scale": False,
        "mosaic": 0.10,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "degrees": 0.0,
        "translate": 0.02,
        "scale": 0.15,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.5,
        "flipud": 0.0,
        "hsv_h": 0.005,
        "hsv_s": 0.30,
        "hsv_v": 0.20,
        "erasing": 0.0,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
    }


# =============================================================================
# Callback: in log sau mỗi epoch
# =============================================================================

class EpochLogger:
    """Callback đơn giản: in metrics sau mỗi epoch."""

    def __init__(self, log_file: str = "train_log.csv"):
        self.log_file = log_file
        self._header_written = False

    def on_train_epoch_end(self, trainer):
        try:
            epoch   = trainer.epoch + 1
            metrics = trainer.metrics if hasattr(trainer, 'metrics') else {}
            
            # Lấy loss một cách an toàn
            loss = 0.0
            if hasattr(trainer, 'loss'):
                try:
                    loss = trainer.loss.item() if hasattr(trainer.loss, "item") else float(trainer.loss)
                except:
                    loss = 0.0

            # Lấy các metric quan trọng
            prec  = float(metrics.get("metrics/precision(B)", 0.0) or 0.0)
            rec   = float(metrics.get("metrics/recall(B)", 0.0) or 0.0)
            map50 = float(metrics.get("metrics/mAP50(B)", 0.0) or 0.0)
            map95 = float(metrics.get("metrics/mAP50-95(B)", 0.0) or 0.0)

            # Kiểm tra NaN/Inf
            if any(x != x for x in [loss, prec, rec, map50, map95]):  # NaN check
                console.print(f"[yellow]⚠️  Epoch {epoch}: Tìm thấy NaN trong metrics, bỏ qua log[/yellow]")
                return

            line = (
                f"Epoch {epoch:>4d} | "
                f"Loss {loss:.4f} | "
                f"P {prec:.3f} | R {rec:.3f} | "
                f"mAP50 {map50:.3f} | mAP50-95 {map95:.3f}"
            )
            console.print(f"[dim]{line}[/dim]")

            # Ghi vào CSV với error handling
            try:
                if not self._header_written:
                    with open(self.log_file, "w") as f:
                        f.write("epoch,loss,precision,recall,mAP50,mAP50-95\n")
                    self._header_written = True

                with open(self.log_file, "a") as f:
                    f.write(f"{epoch},{loss:.6f},{prec:.6f},{rec:.6f},{map50:.6f},{map95:.6f}\n")
            except Exception as e:
                console.print(f"[yellow]⚠️  Lỗi ghi log CSV: {e}[/yellow]")

        except Exception as e:
            console.print(f"[yellow]⚠️  Lỗi trong EpochLogger: {e}[/yellow]")


# =============================================================================
# Main
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv12 + EVC + SA – Pothole")
    
    # Compute relative paths
    _data_default = _SOURCE_ROOT.parent / "dataset_processed" / "data_processed.yaml"
    _model_default = _THIS_FILE.parent / "yolov12_evc_sa.yaml"
    
    parser.add_argument("--data",       type=str, default=str(_data_default),
                        help="Đường dẫn tới file data.yaml")
    parser.add_argument("--model",      type=str, default=str(_model_default),
                        help="Đường dẫn tới file YAML kiến trúc mô hình")
    parser.add_argument("--weights",    type=str, default="",
                        help="Pretrained weights (.pt). Để trống = train from scratch")
    parser.add_argument("--epochs",     type=int, default=100,
                        help="Số epoch huấn luyện")
    parser.add_argument("--imgsz",      type=int, default=640,
                        help="Kích thước ảnh đầu vào (khuyến nghị cho cấu hình hiện tại: 640)")
    parser.add_argument("--batch",      type=int, default=16,
                        help="Batch size (khuyến nghị cho RTX 5070 12GB: 16)")
    parser.add_argument("--device",     type=str, default="0",
                        help="0 = GPU 0, cpu = chạy CPU")
    parser.add_argument("--workers",    type=int, default=2,
                        help="Số worker dataloader")
    parser.add_argument("--project",    type=str, default="runs/pothole")
    parser.add_argument("--name",       type=str, default="yolov12_evc_sa")
    parser.add_argument("--patience",   type=int, default=10,
                        help="Early stopping patience (0 = tắt)")
    parser.add_argument("--optimizer",  type=str, default="AdamW",
                        choices=["SGD", "Adam", "AdamW", "auto"])
    parser.add_argument("--lr0",        type=float, default=0.001)
    parser.add_argument("--lrf",        type=float, default=0.01,
                        help="Tỉ lệ learning rate cuối = lr0 * lrf")
    parser.add_argument("--warmup",     type=int,   default=3,
                        help="Số epoch warm-up")
    parser.add_argument("--amp",        action="store_true", default=True,
                        help="Dùng mixed precision (AMP) – giảm VRAM")
    parser.add_argument("--cache",      type=str,   default="disk",
                        choices=["ram", "disk", ""],
                        help="Cache ảnh: ram, disk hoặc tắt")
    parser.add_argument("--resume",     action="store_true",
                        help="Tiếp tục train từ checkpoint cuối")
    parser.add_argument("--log_file",   type=str,   default="train_log.csv")
    return parser.parse_args()


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    args = parse_args()
    focus_params = get_small_pothole_focus_params()

    # Tránh lỗi input tensor không tương thích stride ngay từ đầu.
    original_imgsz = args.imgsz
    args.imgsz = adjust_imgsz_to_stride(args.imgsz, stride=32)
    if args.imgsz != original_imgsz:
        console.print(
            f"[yellow]⚠️ imgsz={original_imgsz} không chia hết cho stride 32. "
            f"Tự động đổi thành {args.imgsz}.[/yellow]"
        )

    if args.cache == "ram":
        console.print("[yellow]⚠️ Cache RAM có thể gây thiếu bộ nhớ. Đang chuyển sang cache disk.[/yellow]")
        args.cache = "disk"

    # Giữ patience trong ngưỡng hợp lý để tránh dừng quá trễ.
    if args.patience > 10:
        args.patience = 10

    # ── KIỂM TRA TRƯỚC KHI TRAIN ──────────────────────────────────────────────
    check_env()
    if not validate_training_config(args):
        console.print("[red]❌ Cấu hình không hợp lệ. Thoát.[/red]")
        return

    load_data_config(args.data)

    model = None
    best_pt = None
    
    try:
        # ── Khởi tạo model ────────────────────────────────────────────────────────
        console.rule("[bold cyan]🏗️  Khởi tạo Model")
        cleanup_gpu_memory()

        try:
            if args.resume:
                # Tìm checkpoint cuối
                last_ckpt = Path(args.project) / args.name / "weights" / "last.pt"
                if not last_ckpt.exists():
                    raise FileNotFoundError(f"Không tìm thấy checkpoint: {last_ckpt}")
                model = YOLO(str(last_ckpt))
                console.print(f"[green]✔ Resume từ: {last_ckpt}[/green]")
            elif args.weights and args.weights.strip():
                model = YOLO(args.weights)
                console.print(f"[green]✔ Load pretrained: {args.weights}[/green]")
            else:
                model = YOLO(args.model)
                console.print(f"[green]✔ Tạo model từ YAML: {args.model}[/green]")

            # Đồng bộ imgsz với stride thực tế của model.
            try:
                model_stride = int(max(model.model.stride)) if hasattr(model.model, "stride") else 32
            except Exception:
                model_stride = 32
            aligned_imgsz = adjust_imgsz_to_stride(args.imgsz, stride=model_stride)
            if aligned_imgsz != args.imgsz:
                console.print(
                    f"[yellow]⚠️ imgsz={args.imgsz} không phù hợp stride {model_stride}. "
                    f"Tự động đổi thành {aligned_imgsz}.[/yellow]"
                )
                args.imgsz = aligned_imgsz
        except Exception as e:
            console.print(f"[red]❌ Lỗi khởi tạo model: {e}[/red]")
            console.print(traceback.format_exc())
            return

        # Thêm callback ghi log epoch
        logger_cb = EpochLogger(log_file=args.log_file)
        model.add_callback("on_train_epoch_end", logger_cb.on_train_epoch_end)

        # ── Bắt đầu train ─────────────────────────────────────────────────────────
        console.rule("[bold cyan]🚀 Bắt đầu Huấn luyện")
        console.print(f"  Epochs   : {args.epochs}")
        console.print(f"  Batch    : {'auto' if args.batch == -1 else args.batch}")
        console.print(f"  ImgSize  : {args.imgsz}")
        console.print(f"  AMP      : {args.amp}")
        console.print(f"  Device   : {args.device}")
        console.print(f"  Workers  : {args.workers}")
        console.print(
            f"  SmallObj : mosaic={focus_params['mosaic']}, copy_paste={focus_params['copy_paste']}, "
            f"scale={focus_params['scale']}, box={focus_params['box']}, dfl={focus_params['dfl']}"
        )
        console.print(f"  SpeedMem : multi_scale={focus_params['multi_scale']}, cache={'off' if not args.cache else args.cache}")
        console.print()

        t0 = time.time()

        def train_once():
            return model.train(
                data       = args.data,
                epochs     = args.epochs,
                imgsz      = args.imgsz,
                batch      = args.batch,
                device     = args.device,
                workers    = args.workers,
                project    = args.project,
                name       = args.name,
                patience   = args.patience,
                optimizer  = args.optimizer,
                lr0        = args.lr0,
                lrf        = args.lrf,
                warmup_epochs = args.warmup,
                amp        = args.amp,
                cache      = args.cache if args.cache else False,
                resume     = args.resume,
                # Augmentation: ưu tiên tăng recall cho pothole nhỏ
                close_mosaic = focus_params["close_mosaic"],
                multi_scale = focus_params["multi_scale"],
                mosaic     = focus_params["mosaic"],
                mixup      = focus_params["mixup"],
                copy_paste = focus_params["copy_paste"],
                degrees    = focus_params["degrees"],
                translate  = focus_params["translate"],
                scale      = focus_params["scale"],
                shear      = focus_params["shear"],
                perspective = focus_params["perspective"],
                fliplr     = focus_params["fliplr"],
                flipud     = focus_params["flipud"],
                hsv_h      = focus_params["hsv_h"],
                hsv_s      = focus_params["hsv_s"],
                hsv_v      = focus_params["hsv_v"],
                erasing    = focus_params["erasing"],

                # Loss weights
                box        = focus_params["box"],
                cls        = focus_params["cls"],
                dfl        = focus_params["dfl"],
                # Misc
                plots      = False,   # tắt plot để giảm I/O và tăng tốc
                save       = True,
                save_period= -1,      # chỉ lưu best/last để giảm I/O
                val        = True,
                verbose    = False,
            )

        try:
            results = train_once()
        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "cuda out of memory" in str(e).lower():
                console.print(f"[red]❌ Lỗi VRAM/CUDA: {e}[/red]")
                console.print("[yellow]Giữ đúng cấu hình đã yêu cầu (imgsz=640, batch=16). Nếu cần, hãy giảm thủ công batch xuống 12 hoặc 8.[/yellow]")
            else:
                console.print(f"[red]❌ Lỗi trong quá trình training: {e}[/red]")
            console.print(traceback.format_exc())
            return
        except KeyboardInterrupt:
            console.print("[yellow]\n⚠️  Training bị gián đoạn bởi người dùng (Ctrl+C)[/yellow]")
            # Checkpoint cuối sẽ được lưu bởi Ultralytics
            return
        except Exception as e:
            console.print(f"[red]❌ Lỗi không xác định: {e}[/red]")
            console.print(traceback.format_exc())
            return

        elapsed = time.time() - t0
        h, m, s = int(elapsed // 3600), int((elapsed % 3600) // 60), int(elapsed % 60)

        print_train_summary(results)

        # Đường dẫn best weights
        best_pt = Path(args.project) / args.name / "weights" / "best.pt"
        console.print(f"\n[bold green]✅ Huấn luyện hoàn tất sau {h}h {m}m {s}s[/bold green]")
        console.print(f"   Best weights : [cyan]{best_pt}[/cyan]")
        console.print(f"   Log CSV      : [cyan]{args.log_file}[/cyan]")
        
        if best_pt.exists():
            console.print(
                "\n💡 Tiếp theo: chạy [bold]python evaluation.py "
                f"--weights {best_pt} --data {args.data}[/bold]"
            )
    
    except Exception as e:
        console.print(f"[red]❌ Lỗi không mong muốn: {e}[/red]")
        console.print(traceback.format_exc())
    
    finally:
        # ── Cleanup ────────────────────────────────────────────────────────────
        cleanup_gpu_memory()
        if model is not None:
            try:
                del model
            except:
                pass
        console.print("[cyan]✓ Cleanup hoàn tất[/cyan]")


if __name__ == "__main__":
    main()