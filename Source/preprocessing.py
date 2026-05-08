"""
PIPELINE THỐNG KÊ DỮ LIỆU NÂNG CAO – PHÁT HIỆN Ổ GÀ (YOLOv12)
Dành cho bài báo khoa học / luận văn
- Chỉ thống kê, KHÔNG resize, KHÔNG CLAHE, KHÔNG lưu ảnh mới
- Tạo 5 biểu đồ publication-ready (dpi=200)
"""

# ─────────────────────────────────────────────────────────────────────
# 0. IMPORT
# ─────────────────────────────────────────────────────────────────────
import yaml, time, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import cv2
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────
# 1. CẤU HÌNH
# ─────────────────────────────────────────────────────────────────────
class Config:
    # Use relative paths - works on any machine
    _THIS_FILE = Path(__file__).resolve()
    _SOURCE_ROOT = _THIS_FILE.parent
    DATASET_ROOT = _SOURCE_ROOT.parent / "dataset_processed"
    REPORT_DIR   = Path("../preprocessing_report")
    MIN_IMG_DIM  = 32
    SPLITS       = ["train", "valid", "test"]
CFG = Config()

# ─────────────────────────────────────────────────────────────────────
# TIỆN ÍCH
# ─────────────────────────────────────────────────────────────────────
def ensure_dirs(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)

def get_split_paths(split):
    return (CFG.DATASET_ROOT / split / "images",
            CFG.DATASET_ROOT / split / "labels")

def get_images(img_dir):
    files = []
    for ext in ("*.jpg","*.jpeg","*.png","*.JPG","*.JPEG","*.PNG"):
        files.extend(Path(img_dir).glob(ext))
    return sorted(set(files))

def read_label(lbl_path):
    boxes = []
    if Path(lbl_path).exists():
        for line in open(lbl_path, encoding="utf-8"):
            p = line.strip().split()
            if len(p) == 5:
                boxes.append([int(p[0])] + [float(x) for x in p[1:]])
    return boxes

# ─────────────────────────────────────────────────────────────────────
# BƯỚC 1 – KIỂM TRA & THỐNG KÊ DATASET
# ─────────────────────────────────────────────────────────────────────
def step1_audit():
    print("\n" + "═"*80)
    print(" BƯỚC 1 › KIỂM TRA & THỐNG KÊ DATASET GỐC")
    print("═"*80)
    report = {}
    img_sizes = {}                     # stem -> (h, w) cho từng split
    for split in CFG.SPLITS:
        img_dir, lbl_dir = get_split_paths(split)
        if not img_dir.exists():
            print(f" [SKIP] {split}: không tìm thấy thư mục")
            continue

        imgs = get_images(img_dir)
        lbls = sorted(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        i_stems = {f.stem for f in imgs}
        l_stems = {f.stem for f in lbls}

        corrupt_list, sizes, n_boxes = [], [], 0
        split_sizes = {}
        for p in tqdm(imgs, desc=f" Audit {split:5s}", ncols=80):
            img = cv2.imread(str(p))
            if img is None:
                corrupt_list.append(p.name)
                continue
            h, w = img.shape[:2]
            sizes.append((h, w))
            split_sizes[p.stem] = (h, w)
            n_boxes += len(read_label(lbl_dir / (p.stem + ".txt")))

        img_sizes[split] = split_sizes
        report[split] = {
            "total": len(imgs),
            "n_boxes": n_boxes,
            "corrupt": corrupt_list,           # ← giữ list để kiểm tra sau
            "orphan_imgs": list(i_stems - l_stems),
            "orphan_lbls": list(l_stems - i_stems),
            "sizes": sizes,
        }

        hs = [s[0] for s in sizes]
        ws = [s[1] for s in sizes]
        print(f"\n [{split.upper()}]")
        print(f" Ảnh   : {len(imgs):6d} | Label : {len(lbls):6d} | Bbox : {n_boxes}")
        print(f" Corrupt: {len(corrupt_list)} | Orphan ảnh: {len(i_stems-l_stems)} | Orphan lbl: {len(l_stems-i_stems)}")
        if ws:
            print(f" Width : min={min(ws):4d}  max={max(ws):4d}  mean={int(np.mean(ws))}")
            print(f" Height: min={min(hs):4d}  max={max(hs):4d}  mean={int(np.mean(hs))}")
    return report, img_sizes

# ─────────────────────────────────────────────────────────────────────
# BƯỚC 2 – LỌC ẢNH LỖI (chỉ ghi log)
# ─────────────────────────────────────────────────────────────────────
def step2_filter(audit):
    print("\n" + "═"*80)
    print(" BƯỚC 2 › LỌC ẢNH LỖI")
    print("═"*80)
    ensure_dirs(CFG.REPORT_DIR)
    log = open(CFG.REPORT_DIR / "bad_images.log", "w", encoding="utf-8")
    log.write("split/file\treason\n")

    valid_map = {}
    for split in CFG.SPLITS:
        if split not in audit:
            continue
        rep = audit[split]
        imgs = get_images(get_split_paths(split)[0])
        valid, n_bad = [], 0

        for p in imgs:
            reason = None
            if p.name in rep["corrupt"]:
                reason = "CORRUPT"
            elif p.stem in rep["orphan_imgs"]:
                reason = "NO_LABEL"
            else:
                img = cv2.imread(str(p))
                if img is not None and min(img.shape[:2]) < CFG.MIN_IMG_DIM:
                    reason = "TOO_SMALL"

            if reason:
                log.write(f"{split}/{p.name}\t{reason}\n")
                n_bad += 1
            else:
                valid.append(p)

        valid_map[split] = valid
        print(f" [{split.upper()}] Giữ lại {len(valid)}/{len(imgs)} ảnh (bỏ {n_bad})")

    log.close()
    print(f" Log lỗi chi tiết: {CFG.REPORT_DIR / 'bad_images.log'}")
    return valid_map

# ─────────────────────────────────────────────────────────────────────
# BƯỚC 3 – PHÂN TÍCH BBOX + TẠO BIỂU ĐỒ CHO BÀI BÁO
# ─────────────────────────────────────────────────────────────────────
def step3_analyze_bbox(img_sizes):
    print("\n" + "═"*80)
    print(" BƯỚC 3 › PHÂN TÍCH BOUNDING BOX & THỐNG KÊ KHOA HỌC")
    print("═"*80)

    lbl_dir = CFG.DATASET_ROOT / "train" / "labels"
    if not lbl_dir.exists():
        print(" [SKIP] Không tìm thấy thư mục labels/train")
        return None

    cx_all, cy_all, w_all, h_all, area_abs_all = [], [], [], [], []
    boxes_per_image = []
    aspect_ratios = []

    for lf in tqdm(list(lbl_dir.glob("*.txt")), desc="Đọc label train", ncols=80):
        stem = lf.stem
        boxes = read_label(lf)
        boxes_per_image.append(len(boxes))

        if stem in img_sizes.get("train", {}):
            orig_h, orig_w = img_sizes["train"][stem]
        else:
            continue

        for b in boxes:
            _, cx, cy, bw, bh = b
            cx_all.append(cx)
            cy_all.append(cy)
            w_all.append(bw)
            h_all.append(bh)
            abs_w = bw * orig_w
            abs_h = bh * orig_h
            area_abs_all.append(abs_w * abs_h)
            aspect_ratios.append(abs_w / abs_h if abs_h > 0 else 1.0)

    if not cx_all:
        print(" [SKIP] Không có bounding box")
        return None

    areas_norm = [w * h for w, h in zip(w_all, h_all)]
    total = len(areas_norm)

    print(f" Tổng bbox train      : {total}")
    print(f" Ổ gà / ảnh           : mean = {np.mean(boxes_per_image):.2f} | median = {np.median(boxes_per_image):.1f} | max = {max(boxes_per_image)}")
    print(f" Aspect ratio (w/h)   : mean = {np.mean(aspect_ratios):.3f} ± {np.std(aspect_ratios):.3f}")
    print(f" Diện tích tuyệt đối  : mean = {np.mean(area_abs_all):.0f} px² | median = {np.median(area_abs_all):.0f} px²")

    # Tạo 5 biểu đồ publication-ready
    ensure_dirs(CFG.REPORT_DIR)

    # 1. Số ảnh theo split
    splits = CFG.SPLITS
    counts = [audit.get(s, {}).get("total", 0) for s in splits]
    plt.figure(figsize=(8, 5))
    plt.bar(splits, counts, color=["#2E86C1", "#28B463", "#F39C12"])
    plt.title("Số lượng ảnh theo tập dữ liệu", fontsize=14, fontweight="bold")
    plt.ylabel("Số lượng ảnh")
    for i, v in enumerate(counts):
        plt.text(i, v + 30, str(v), ha='center', fontsize=11, fontweight='bold')
    plt.savefig(str(CFG.REPORT_DIR / "summary_split_bar.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # 2. Số ổ gà trên mỗi ảnh
    plt.figure(figsize=(8, 5))
    plt.hist(boxes_per_image, bins=range(0, max(boxes_per_image) + 2), color="#E67E22", edgecolor="black")
    plt.title("Phân bố số lượng ổ gà trên mỗi ảnh (train)", fontsize=14, fontweight="bold")
    plt.xlabel("Số ổ gà trên 1 ảnh")
    plt.ylabel("Số lượng ảnh")
    plt.savefig(str(CFG.REPORT_DIR / "boxes_per_image_hist.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # 3. Aspect ratio
    plt.figure(figsize=(8, 5))
    plt.hist(aspect_ratios, bins=50, color="#8E44AD", edgecolor="white")
    plt.title("Phân bố tỷ lệ khung hình của bbox", fontsize=14, fontweight="bold")
    plt.xlabel("Aspect ratio (width/height)")
    plt.ylabel("Số lượng bbox")
    plt.axvline(1.0, color="red", linestyle="--", label="Hình vuông")
    plt.legend()
    plt.savefig(str(CFG.REPORT_DIR / "bbox_aspect_ratio_hist.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # 4. Diện tích tuyệt đối
    plt.figure(figsize=(8, 5))
    plt.hist(area_abs_all, bins=60, color="#3498DB", edgecolor="white")
    plt.title("Phân bố diện tích tuyệt đối của ổ gà (pixel²)", fontsize=14, fontweight="bold")
    plt.xlabel("Diện tích (px²)")
    plt.ylabel("Số lượng bbox")
    plt.savefig(str(CFG.REPORT_DIR / "bbox_absolute_area_hist.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # 5. 4 biểu đồ gốc (full analysis)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("Phân tích Bounding Box – Dataset Ổ Gà (Train)", fontsize=16, fontweight="bold")
    axes[0,0].hist(areas_norm, bins=60, color="#4A90D9", edgecolor="white")
    axes[0,0].set_title("(a) Phân phối diện tích bbox (normalized)")
    h2d, _, _ = np.histogram2d(cx_all, cy_all, bins=30, range=[[0,1],[0,1]])
    im = axes[0,1].imshow(h2d.T, origin="upper", extent=[0,1,0,1], cmap="YlOrRd")
    axes[0,1].set_title("(b) Mật độ vị trí tâm bbox")
    fig.colorbar(im, ax=axes[0,1], shrink=0.8)
    axes[1,0].scatter(w_all, h_all, alpha=0.15, s=4, color="#8E44AD")
    axes[1,0].plot([0,1],[0,1],"r--", lw=1, label="W = H")
    axes[1,0].set_title("(c) Width × Height")
    axes[1,0].legend()
    small = sum(1 for a in areas_norm if a < 0.02)
    medium = sum(1 for a in areas_norm if 0.02 <= a < 0.1)
    large = sum(1 for a in areas_norm if a >= 0.1)
    axes[1,1].pie([small, medium, large],
                  labels=[f"Small\n({small})", f"Medium\n({medium})", f"Large\n({large})"],
                  colors=["#E74C3C","#F39C12","#3498DB"], autopct="%1.1f%%")
    axes[1,1].set_title("(d) Tỷ lệ kích thước ổ gà")
    plt.tight_layout()
    plt.savefig(str(CFG.REPORT_DIR / "bbox_analysis_full.png"), dpi=200, bbox_inches="tight")
    plt.close()

    return {"total": total, "small": small, "medium": medium, "large": large}

# ─────────────────────────────────────────────────────────────────────
# BƯỚC 4 – TẠO FILE CONFIG
# ─────────────────────────────────────────────────────────────────────
def step4_write_configs():
    ensure_dirs(CFG.DATASET_ROOT)
    data_yaml = CFG.DATASET_ROOT / "data.yaml"
    with open(data_yaml, "w", encoding="utf-8") as f:
        yaml.dump({
            "path": str(CFG.DATASET_ROOT.resolve()),
            "train": "train/images",
            "val": "valid/images",
            "test": "test/images",
            "nc": 1,
            "names": ["Pothole"]
        }, f, allow_unicode=True, default_flow_style=False)
    print(f" data.yaml → {data_yaml}")

# ─────────────────────────────────────────────────────────────────────
# TỔNG KẾT
# ─────────────────────────────────────────────────────────────────────
def print_summary(audit, bbox_stats):
    print("\n" + "╔" + "═"*78 + "╗")
    print("║                 TỔNG KẾT THỐNG KÊ (DÀNH CHO BÀI BÁO)                    ║")
    print("╠" + "═"*78 + "╣")
    for s in CFG.SPLITS:
        if s not in audit: continue
        a = audit[s]
        print(f"║ {s.upper():6s} → {a['total']:5d} ảnh | {a['n_boxes']:6d} bbox                  ║")
    if bbox_stats:
        print(f"║ Train bbox: {bbox_stats['total']} tổng │ Small:{bbox_stats['small']} | Medium:{bbox_stats['medium']} | Large:{bbox_stats['large']} ║")
    print("╚" + "═"*78 + "╝")
    print(f"\n Các biểu đồ publication-ready đã lưu trong thư mục:")
    print(f"   {CFG.REPORT_DIR}")
    print("   • summary_split_bar.png")
    print("   • boxes_per_image_hist.png")
    print("   • bbox_aspect_ratio_hist.png")
    print("   • bbox_absolute_area_hist.png")
    print("   • bbox_analysis_full.png")

# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────
def main():
    print("\n╔" + "═"*78 + "╗")
    print("║   PIPELINE THỐNG KÊ DỮ LIỆU NÂNG CAO – PHÁT HIỆN Ổ GÀ     ║")
    print("║               Publication-ready plots (dpi=200)            ║")
    print("╚" + "═"*78 + "╝")

    t0 = time.time()
    audit, img_sizes = step1_audit()
    step2_filter(audit)
    bbox_stats = step3_analyze_bbox(img_sizes)
    step4_write_configs()
    print_summary(audit, bbox_stats)
    print(f"\n Hoàn thành trong {time.time()-t0:.1f} giây\n")

if __name__ == "__main__":
    main()