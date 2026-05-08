"""
custom_yolo.py
==============
Định nghĩa các module tùy chỉnh cho YOLOv12 pothole detection:
  - R_ELAN       : Residual ELAN block
  - EVCBlock     : Enhanced Visual Context Block
  - SelfAttn     : Self-Attention block (dùng sau SPPF)

Các module này được ĐĂNG KÝ vào Ultralytics thông qua
    from ultralytics.nn.tasks import attempt_load_weights
hoặc thêm vào __init__ của ultralytics.nn.modules.

Cách dùng nhanh (không cần sửa source Ultralytics):
    import custom_yolo  # import 1 lần trước khi tạo YOLO model
    model = YOLO("yolov12_evc_sa.yaml")
"""

import math
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Import các primitive đã có sẵn trong Ultralytics ──────────────────────────
_THIS_FILE = Path(__file__).resolve()
_SOURCE_ROOT = _THIS_FILE.parent.parent
_YOLOV12_ROOT = _SOURCE_ROOT / "yolov12"

# Ưu tiên Ultralytics local trong Source/yolov12 khi chạy trực tiếp custom_yolo.py.
if _YOLOV12_ROOT.exists():
    _yolo_root_str = str(_YOLOV12_ROOT)
    if _yolo_root_str not in sys.path:
        sys.path.insert(0, _yolo_root_str)

from ultralytics.nn.modules.conv import Conv, DWConv
from ultralytics.nn.modules.block import C2f, SPPF

# ── Đăng ký module vào namespace Ultralytics ──────────────────────────────────
import ultralytics.nn.tasks as _tasks
import ultralytics.nn.modules as _modules


# =============================================================================
# 1.  R_ELAN  –  Residual ELAN Block
# =============================================================================
class R_ELAN(nn.Module):
    """
    Residual ELAN (Efficient Layer Aggregation Network).

    Giữ nguyên thông tin qua skip-connection, kết hợp nhiều nhánh conv
    song song rồi concat lại.

    Args:
        c1  : số channel đầu vào
        c2  : số channel đầu ra
        n   : số nhánh trung gian (mặc định 4)
        e   : tỉ lệ mở rộng channel bên trong (mặc định 0.5)
    """

    def __init__(self, c1: int, c2: int, n: int = 4, e: float = 0.5):
        super().__init__()
        c_mid = int(c2 * e)

        # Projection đầu vào → c_mid
        self.cv_in = Conv(c1, c_mid, 1, 1)

        # n nhánh conv 3×3 xếp chồng
        self.branches = nn.ModuleList(
            [Conv(c_mid, c_mid, 3, 1) for _ in range(n)]
        )

        # Gộp tất cả nhánh (n+1 tensor × c_mid) → c2
        self.cv_out = Conv((n + 1) * c_mid, c2, 1, 1)

        # Skip connection: điều chỉnh channel nếu c1 ≠ c2
        self.shortcut = Conv(c1, c2, 1, 1) if c1 != c2 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Nhánh chính
        y = self.cv_in(x)
        features = [y]
        for branch in self.branches:
            y = branch(y)
            features.append(y)
        out = self.cv_out(torch.cat(features, dim=1))

        # Cộng skip
        return out + self.shortcut(x)


# =============================================================================
# 2.  EVCBlock  –  Enhanced Visual Context Block
# =============================================================================
class EVCBlock(nn.Module):
    """
    Enhanced Visual Context Block.

    Kết hợp:
      - Depthwise conv để thu ngữ cảnh cục bộ
      - Channel Attention (SE-like) để tái cân bằng channel
      - Spatial Attention để tập trung vào vùng quan trọng

    Args:
        c1  : số channel đầu vào
        c2  : số channel đầu ra (thường bằng c1)
        k   : kernel size của depthwise conv (mặc định 3)
        r   : tỉ lệ rút gọn của channel attention (mặc định 4)
    """

    def __init__(self, c1: int, c2: int, k: int = 3, r: int = 4):
        super().__init__()
        c_mid = max(c1 // r, 16)

        # --- Depthwise + Pointwise conv ---
        self.dw_conv = DWConv(c1, c1, k)          # giữ H×W, c1 → c1
        self.pw_conv = Conv(c1, c2, 1)             # c1 → c2

        # --- Channel Attention (Squeeze-and-Excitation) ---
        self.ca_pool = nn.AdaptiveAvgPool2d(1)
        self.ca_fc   = nn.Sequential(
            nn.Linear(c2, c_mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_mid, c2, bias=False),
            nn.Sigmoid(),
        )

        # --- Spatial Attention ---
        self.sa_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

        # Skip connection
        self.shortcut = Conv(c1, c2, 1) if c1 != c2 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Depthwise feature
        feat = self.pw_conv(self.dw_conv(x))          # B, c2, H, W

        # Channel Attention
        b, c, _, _ = feat.shape
        ca_w = self.ca_pool(feat).view(b, c)
        ca_w = self.ca_fc(ca_w).view(b, c, 1, 1)
        feat = feat * ca_w                             # scale theo channel

        # Spatial Attention
        avg_out = feat.mean(dim=1, keepdim=True)
        max_out, _ = feat.max(dim=1, keepdim=True)
        sa_w = self.sa_conv(torch.cat([avg_out, max_out], dim=1))
        feat = feat * sa_w                             # scale theo không gian

        return feat + self.shortcut(x)


# =============================================================================
# 3.  SelfAttn  –  Multi-Head Self-Attention Block (sau SPPF)
# =============================================================================
class SelfAttn(nn.Module):
    """
    Lightweight Multi-Head Self-Attention dùng cho feature map 2D.

    Flatten spatial → sequence, chạy MHA, reshape lại.
    Thêm Positional Encoding dạng sinusoidal.

    Args:
        c1      : số channel đầu vào (phải bằng c2)
        c2      : số channel đầu ra
        num_heads: số attention head (mặc định 8)
        dropout : dropout rate (mặc định 0.0)
    """

    def __init__(self, c1: int, c2: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        assert c1 == c2, "SelfAttn yêu cầu c1 == c2"
        self.c = c1

        self.norm   = nn.LayerNorm(c1)
        self.attn   = nn.MultiheadAttention(
            embed_dim=c1,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        # Feed-forward nhỏ
        self.ff = nn.Sequential(
            nn.Linear(c1, c1 * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(c1 * 2, c1),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(c1)

    @staticmethod
    def _pos_enc(seq_len: int, d_model: int, device: torch.device) -> torch.Tensor:
        """Sinusoidal positional encoding."""
        pe = torch.zeros(seq_len, d_model, device=device)
        pos = torch.arange(0, seq_len, device=device).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2, device=device).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)  # 1, seq_len, d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        orig_dtype = x.dtype
        attn_dtype = self.norm.weight.dtype
        
        # Flatten spatial → sequence: B, H*W, C
        seq = x.flatten(2).transpose(1, 2)
        seq = seq.to(attn_dtype)

        # Positional encoding
        seq = seq + self._pos_enc(H * W, C, x.device).to(attn_dtype)

        # Self-Attention + residual
        try:
            normed = self.norm(seq)
            # Clamp để tránh numerical instability
            normed = torch.clamp(normed, min=-10, max=10)
            attn_out, _ = self.attn(normed, normed, normed)
            attn_out = torch.clamp(attn_out, min=-10, max=10)
            seq = seq + attn_out
        except RuntimeError as e:
            # Fallback: nếu attention có vấn đề, bỏ qua
            if "nan" in str(e).lower() or "attention" in str(e).lower():
                import warnings
                warnings.warn(f"Attention forward pass failed: {e}. Using identity.", RuntimeWarning)
                # Trả về input không thay đổi
                return x
            raise

        # Feed-forward + residual
        seq = seq + self.ff(self.norm2(seq))
        seq = torch.clamp(seq, min=-10, max=10)

        # Reshape lại B, C, H, W
        out = seq.transpose(1, 2).view(B, C, H, W)
        return out.to(orig_dtype)


# =============================================================================
# 4.  Đăng ký module vào Ultralytics
# =============================================================================
def _register():
    """Thêm các module vào dict/namespace của Ultralytics."""
    custom = {
        "R_ELAN":   R_ELAN,
        "EVCBlock": EVCBlock,
        "SelfAttn": SelfAttn,
    }
    
    # Cách 1: Đăng ký vào module nn.modules trực tiếp
    for name, cls in custom.items():
        setattr(_modules, name, cls)
        setattr(_tasks, name, cls)
    
    # Cách 2: Thêm vào __all__ nếu nó là list (không phải tuple)
    if hasattr(_modules, "__all__") and isinstance(_modules.__all__, list):
        for name in custom.keys():
            if name not in _modules.__all__:
                _modules.__all__.append(name)


# Tự động đăng ký khi import file này, với error handling
try:
    _register()
except Exception as e:
    import warnings
    warnings.warn(f"⚠️  Cảnh báo: {e}", RuntimeWarning)


# =============================================================================
# 5.  Quick smoke-test
# =============================================================================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    dummy = torch.randn(2, 256, 40, 40).to(device)

    # R_ELAN
    m1 = R_ELAN(256, 512).to(device)
    o1 = m1(dummy)
    print(f"R_ELAN   : {dummy.shape} → {o1.shape}")

    dummy2 = torch.randn(2, 256, 80, 80).to(device)
    m2 = EVCBlock(256, 256).to(device)
    o2 = m2(dummy2)
    print(f"EVCBlock : {dummy2.shape} → {o2.shape}")

    dummy3 = torch.randn(2, 1024, 20, 20).to(device)
    m3 = SelfAttn(1024, 1024, num_heads=8).to(device)
    o3 = m3(dummy3)
    print(f"SelfAttn : {dummy3.shape} → {o3.shape}")

    print("\n✅ Tất cả module hoạt động bình thường.")