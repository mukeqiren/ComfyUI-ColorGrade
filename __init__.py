# -*- coding: utf-8 -*-
"""
实时调色 + 智能锐化（轻量 / GPU 优先）

一键替代 ImageSmartSharpen+：VAEDecode 之后、SaveImage 之前接入，
在一个节点内完成「边缘自适应智能锐化 + 相机胶片风格 + 手动微调」。
默认「原片 · 不调色」+ 轻度智能锐化；预设全部经过实拍调校，可再通过高级参数微调。

运行设备可选 自动(GPU优先) / GPU (CUDA) / CPU：
  GPU 路径全 torch 张量运算，1024x1024 全链路实测约 2.6ms；
  CPU 路径使用 OpenCV SIMD，约 200ms，无 CUDA 时兜底。
"""
import os
import math
import glob
import numpy as np
import torch
import torch.nn.functional as F

try:
    import cv2
except ImportError:
    cv2 = None

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

HERE = os.path.dirname(os.path.abspath(__file__))
LUT_DIR = os.path.join(HERE, "luts")
os.makedirs(LUT_DIR, exist_ok=True)

# ---------------- 10 款 2025 年度最流行胶片风格（Fuji X Weekly Top 25 + 社区热度）+ 10 款人像专用风格 ----------------
# 每款均带自身默认最佳颗粒/光晕，可通过「颗粒」滑块自由削弱或加强
PRESETS = {
    "原片 · 不调色": dict(
        wb=(1.0, 1.0, 1.0), sat=1.0, contrast=0.0, lift=0.0, gamma=1.0,
        sh=(0.0, 0.0, 0.0), hi=(0.0, 0.0, 0.0), roll=0.0, grain=0.0,
        desc="不做任何色彩处理，只保留智能锐化",
    ),
    "胶片 · 粉润人像 (Portra)": dict(  # 2025 年度榜 #1，人像最火
        wb=(1.050, 1.000, 0.940), sat=0.94, contrast=-0.10, lift=0.020, gamma=1.02,
        sh=(0.004, 0.008, 0.016), hi=(0.040, 0.024, -0.012), roll=0.20, grain=0.003,
        desc="暖中性、柔和滚肩、粉润肤色，人像/婚礼首选",
    ),
    "胶片 · 浓郁复古 (Kodachrome 64)": dict(  # 榜 #2，长期冠军
        wb=(1.080, 1.000, 0.900), sat=1.16, contrast=0.26, lift=-0.012, gamma=0.94,
        sh=(-0.018, 0.000, 0.012), hi=(0.030, 0.012, -0.024), roll=0.03, grain=0.003,
        desc="暖厚浓郁红黄、克制蓝、暗部扎实，旅行/杂志感",
    ),
    "胶片 · 暖金怀旧 (Gold 200)": dict(  # 榜 #4
        wb=(1.120, 1.000, 0.860), sat=1.14, contrast=0.14, lift=0.014, gamma=0.98,
        sh=(0.014, 0.004, -0.014), hi=(0.048, 0.022, -0.032), roll=0.12, grain=0.008,
        desc="暖金黄、橙红高光带粉调阴影，晴日/黄金时刻怀旧感",
    ),
    "胶片 · 高饱和风光 (Ektar 100)": dict(  # 风光高饱和标杆
        wb=(0.970, 1.000, 1.040), sat=1.30, contrast=0.26, lift=-0.018, gamma=0.94,
        sh=(-0.020, -0.008, 0.010), hi=(0.018, 0.012, -0.012), roll=0.03, grain=0.001,
        desc="中性偏冷、红蓝定向高饱和、极细颗粒，风光/建筑",
    ),
    "胶片 · 低饱和街拍 (Classic Chrome)": dict(  # 母版，绝大多数配方的基底
        wb=(1.030, 1.000, 0.920), sat=0.72, contrast=0.16, lift=-0.010, gamma=0.98,
        sh=(-0.020, 0.000, 0.032), hi=(0.032, 0.018, -0.020), roll=0.05, grain=0.006,
        desc="低饱和、暗部微青蓝、均匀对比，街拍/纪事/旅行",
    ),
    "胶片 · 日系高反差 (Classic Neg.)": dict(  # 社区第二梯队领头
        wb=(1.020, 1.000, 0.970), sat=1.00, contrast=0.30, lift=-0.016, gamma=0.92,
        sh=(0.020, 0.008, -0.016), hi=(0.020, 0.010, -0.018), roll=0.05, grain=0.006,
        desc="高反差过渡、暗部暖琥珀+高光微冷，日系人像/街拍",
    ),
    "胶片 · 暖调复古 (Nostalgic Neg.)": dict(  # 2025 新晋爆款
        wb=(1.100, 1.000, 0.880), sat=1.10, contrast=-0.04, lift=0.026, gamma=1.00,
        sh=(0.020, 0.010, -0.018), hi=(0.048, 0.024, -0.028), roll=0.18, grain=0.004,
        desc="暖琥珀高光、柔和中间调、暗部色浓，逆光/生活方式",
    ),
    "胶片 · 自然肤质 (Reala Ace)": dict(  # 2024-2026 新晋人像神卷
        wb=(1.015, 1.000, 0.985), sat=1.04, contrast=0.10, lift=0.004, gamma=0.98,
        sh=(0.000, 0.004, 0.008), hi=(0.016, 0.010, -0.008), roll=0.06, grain=0.002,
        desc="干净有骨架、肤色准、混合光不漂，真实向人像/活动",
    ),
    "电影 · 夜景霓虹 (CineStill 800T)": dict(  # 榜 #10，夜拍电影感
        wb=(0.880, 1.000, 1.160), sat=1.00, contrast=0.18, lift=-0.014, gamma=0.96,
        sh=(-0.030, 0.000, 0.048), hi=(0.016, 0.008, -0.018), roll=0.08, grain=0.010,
        halation=0.55,
        desc="钨丝灯冷调、冷青阴影 + 高光红橙光晕，夜景/霓虹",
    ),
    "黑白 · 粗颗粒纪实 (Tri-X 400)": dict(  # 榜 #6，黑白标杆，颗粒可调
        wb=(1.0, 1.0, 1.0), sat=0.0, contrast=0.28, lift=-0.008, gamma=0.92,
        sh=(0.0, 0.0, 0.0), hi=(0.010, 0.008, 0.004), roll=0.05, grain=0.014, mono=True,
        desc="经典黑白纪实、浓黑粗颗粒；颗粒偏硬就用「颗粒」滑块调低",
    ),
    # ---------------- 10 款人像专用风格（第一批 5 款 + 第二批 5 款） ----------------
    "人像 · 奶油清透 (日系)": dict(
        wb=(1.020, 1.000, 0.985), sat=0.92, contrast=-0.06, lift=0.024, gamma=1.03,
        sh=(0.006, 0.008, 0.012), hi=(0.026, 0.018, 0.000), roll=0.22, grain=0.002,
        desc="低反差、微微提亮、暖白肤色，干净清透的日系人像/室内写真",
    ),
    "人像 · 港风复古": dict(
        wb=(1.040, 0.990, 0.930), sat=1.14, contrast=0.26, lift=-0.012, gamma=0.93,
        sh=(-0.016, 0.004, 0.020), hi=(0.034, 0.014, -0.014), roll=0.06, grain=0.005,
        desc="浓郁暖红黄、暗部扎实、有点旧港片味道，复古写真/街拍人像",
    ),
    "人像 · 冷白清冷": dict(
        wb=(0.930, 1.000, 1.090), sat=0.82, contrast=0.10, lift=0.006, gamma=0.97,
        sh=(-0.010, 0.004, 0.028), hi=(0.010, 0.018, 0.016), roll=0.10, grain=0.002,
        desc="冷调、褪淡一点、肤色显白显干净，清冷氛围/雪景/窗边人像",
    ),
    "人像 · 柔雾胶片": dict(
        wb=(1.060, 0.995, 0.930), sat=0.86, contrast=-0.16, lift=0.040, gamma=1.06,
        sh=(0.014, 0.010, 0.012), hi=(0.046, 0.030, 0.002), roll=0.30, grain=0.005,
        desc="雾面低反差、暖粉肤色带柔光感，柔美情绪片/逆光人像",
    ),
    "人像 · 暗调电影": dict(
        wb=(1.020, 0.990, 0.950), sat=0.95, contrast=0.22, lift=-0.022, gamma=0.90,
        sh=(-0.012, 0.004, 0.020), hi=(0.040, 0.024, -0.014), roll=0.06, grain=0.006,
        desc="低调暗部、暖肤色配冷阴影、高光集中，暗调电影感/氛围人像",
    ),
    # ---------------- 第二批 5 款人像风格（参考小红书/婚礼/写真热门色调，实拍样张逐款调参） ----------------
    "人像 · 韩系奶油灰粉": dict(
        wb=(1.025, 0.992, 1.000), sat=0.84, contrast=-0.12, lift=0.034, gamma=1.04,
        sh=(0.020, 0.012, 0.020), hi=(0.038, 0.020, 0.020), roll=0.26, grain=0.002,
        desc="高调提亮、低饱和奶油灰底带一点粉，肤色白净柔滑，韩系婚纱/室内写真",
    ),
    "人像 · 法式慵懒": dict(
        wb=(1.045, 1.005, 0.945), sat=0.84, contrast=-0.12, lift=0.030, gamma=1.02,
        sh=(0.012, 0.014, 0.016), hi=(0.040, 0.026, 0.004), roll=0.26, grain=0.005,
        desc="暖米色低反差、微褪色带柔光，慵懒自然不刻意，法式田园/逆光人像",
    ),
    "人像 · 森系冷绿": dict(
        wb=(0.960, 1.008, 0.968), sat=0.84, contrast=-0.04, lift=0.022, gamma=1.02,
        sh=(-0.006, 0.014, 0.010), hi=(0.008, 0.022, 0.012), roll=0.18, grain=0.003,
        desc="阴影偏青绿、低饱和空气感，肤色干净带清凉感，森系/树林草地/青春写真",
    ),
    "人像 · 蜜桃粉调": dict(
        wb=(1.055, 0.975, 1.000), sat=0.94, contrast=-0.08, lift=0.034, gamma=1.04,
        sh=(0.024, 0.004, 0.016), hi=(0.046, 0.018, 0.020), roll=0.24, grain=0.002,
        desc="粉嫩蜜桃色、轻微提亮泛粉，少女甜美感，生日/闺蜜/甜美写真",
    ),
    "人像 · 美式复古暖棕": dict(
        wb=(1.075, 0.990, 0.895), sat=0.88, contrast=-0.06, lift=0.020, gamma=1.00,
        sh=(0.024, 0.012, -0.004), hi=(0.050, 0.028, -0.016), roll=0.22, grain=0.010,
        desc="暖棕焦糖调、褪色颗粒感，像翻旧相册，美式复古/牛仔/生活感写真",
    ),
}

STYLE_CHOICES = list(PRESETS.keys()) + ["自定义 LUT (.cube 文件)"]
# 旧版英文风格名 -> 新版中文可选名（兼容旧工作流 / API 调用）
STYLE_ALIASES = {
    "原片 (不调色)": "原片 · 不调色",
    "Reggie's Portra": "胶片 · 粉润人像 (Portra)",
    "Kodachrome 64": "胶片 · 浓郁复古 (Kodachrome 64)",
    "Kodak Gold 200": "胶片 · 暖金怀旧 (Gold 200)",
    "Kodak Ektar 100": "胶片 · 高饱和风光 (Ektar 100)",
    "Fuji Classic Chrome": "胶片 · 低饱和街拍 (Classic Chrome)",
    "Fuji Classic Neg.": "胶片 · 日系高反差 (Classic Neg.)",
    "Fuji Nostalgic Neg.": "胶片 · 暖调复古 (Nostalgic Neg.)",
    "Fuji Reala Ace": "胶片 · 自然肤质 (Reala Ace)",
    "CineStill 800T": "电影 · 夜景霓虹 (CineStill 800T)",
    "Kodak Tri-X 400 / Monochrom": "黑白 · 粗颗粒纪实 (Tri-X 400)",
    "自定义 .cube LUT": "自定义 LUT (.cube 文件)",
}
DEVICE_CHOICES = ["自动(GPU优先)", "GPU (CUDA)", "CPU"]
ADVANCED_TOGGLE = ["收起", "展开"]
DEFAULT_STYLE = STYLE_CHOICES[0]
DEFAULT_DEVICE = DEVICE_CHOICES[0]

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_T = np.arange(256, dtype=np.float32) / 255.0
_SW_LUT = np.round(np.clip(1.0 - _T / 0.55, 0, 1) ** 1.5 * 255).astype(np.uint8)
_HW_LUT = np.round(np.clip((_T - 0.45) / 0.55, 0, 1) ** 1.5 * 255).astype(np.uint8)


def _scan_luts():
    files = sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(LUT_DIR, "*.cube"))
        if os.path.isfile(p)
    )
    return files or ["(请先在 luts 文件夹放入 .cube 文件)"]


LUT_FILES = _scan_luts()
LUT_CHOICES = tuple(LUT_FILES)

# ------------------------------------------------------------------
# .cube 3D LUT 解析与三线性插值（缓存，按 mtime 失效）
# ------------------------------------------------------------------
_LUT_CACHE = {}


def _load_cube(filename):
    path = os.path.join(LUT_DIR, filename)
    if not os.path.isfile(path):
        raise ValueError("未找到 LUT 文件: %s" % path)
    mtime = os.path.getmtime(path)
    hit = _LUT_CACHE.get(filename)
    if hit and hit[0] == mtime:
        return hit[1]
    size = None
    domain_min = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    domain_max = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    values = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            head = parts[0].upper()
            if head == "TITLE" or head == "LUT_1D_SIZE":
                if head == "LUT_1D_SIZE":
                    raise ValueError("仅支持 3D .cube LUT，此文件是 1D LUT: %s" % filename)
                continue
            if head == "LUT_3D_SIZE":
                size = int(parts[1])
            elif head == "DOMAIN_MIN":
                domain_min = np.array([float(v) for v in parts[1:4]], dtype=np.float32)
            elif head == "DOMAIN_MAX":
                domain_max = np.array([float(v) for v in parts[1:4]], dtype=np.float32)
            else:
                try:
                    values.append([float(v) for v in parts[:3]])
                except ValueError:
                    continue
    if not size or size < 2:
        raise ValueError("无效的 .cube LUT（缺少 LUT_3D_SIZE）: %s" % filename)
    arr = np.asarray(values, dtype=np.float32)
    expected = size ** 3
    if arr.shape[0] != expected:
        raise ValueError("LUT 数据行数 %d 与 LUT_3D_SIZE %d 不符: %s" % (arr.shape[0], expected, filename))
    # 归一化到 [0,1]，并按 [b, g, r] 排列，形状 (N, N, N, 3)
    span = np.maximum(domain_max - domain_min, 1e-6)
    arr = (arr - domain_min) / span
    lut = np.empty((size, size, size, 3), dtype=np.float32)
    idx = np.arange(expected, dtype=np.int64)
    r_idx = idx % size
    g_idx = (idx // size) % size
    b_idx = idx // (size * size)
    lut[b_idx, g_idx, r_idx] = arr
    _LUT_CACHE[filename] = (mtime, lut)
    return lut


def _apply_lut_np(x, lut):
    """numpy 三线性插值，x: (H,W,3) float32 [0,1] -> (H,W,3)"""
    n = lut.shape[0]
    p = np.clip(x, 0.0, 1.0) * (n - 1)
    r0 = np.floor(p[..., 0]).astype(np.int64)
    g0 = np.floor(p[..., 1]).astype(np.int64)
    b0 = np.floor(p[..., 2]).astype(np.int64)
    r1 = np.minimum(r0 + 1, n - 1)
    g1 = np.minimum(g0 + 1, n - 1)
    b1 = np.minimum(b0 + 1, n - 1)
    fr = (p[..., 0] - r0).astype(np.float32)[..., None]
    fg = (p[..., 1] - g0).astype(np.float32)[..., None]
    fb = (p[..., 2] - b0).astype(np.float32)[..., None]
    c000 = lut[b0, g0, r0]
    c001 = lut[b0, g0, r1]
    c010 = lut[b0, g1, r0]
    c011 = lut[b0, g1, r1]
    c100 = lut[b1, g0, r0]
    c101 = lut[b1, g0, r1]
    c110 = lut[b1, g1, r0]
    c111 = lut[b1, g1, r1]
    c00 = c000 * (1 - fr) + c001 * fr
    c01 = c010 * (1 - fr) + c011 * fr
    c10 = c100 * (1 - fr) + c101 * fr
    c11 = c110 * (1 - fr) + c111 * fr
    c0 = c00 * (1 - fg) + c01 * fg
    c1 = c10 * (1 - fg) + c11 * fg
    return np.clip(c0 * (1 - fb) + c1 * fb, 0.0, 1.0)


def _apply_lut_torch(x, lut_np, device):
    """torch 三线性插值，x: (B,3,H,W) float32 [0,1] -> (B,3,H,W)"""
    lut = torch.from_numpy(lut_np).to(device=device, dtype=x.dtype)  # (N,N,N,3)
    n = lut.shape[0]
    p = torch.clamp(x, 0.0, 1.0).permute(0, 2, 3, 1) * (n - 1)  # (B,H,W,3)
    r0 = torch.floor(p[..., 0]).long()
    g0 = torch.floor(p[..., 1]).long()
    b0 = torch.floor(p[..., 2]).long()
    r1 = torch.clamp(r0 + 1, max=n - 1)
    g1 = torch.clamp(g0 + 1, max=n - 1)
    b1 = torch.clamp(b0 + 1, max=n - 1)
    fr = (p[..., 0] - r0.float()).unsqueeze(-1)
    fg = (p[..., 1] - g0.float()).unsqueeze(-1)
    fb = (p[..., 2] - b0.float()).unsqueeze(-1)
    c00 = lut[b0, g0, r0] * (1 - fr) + lut[b0, g0, r1] * fr
    c01 = lut[b0, g1, r0] * (1 - fr) + lut[b0, g1, r1] * fr
    c10 = lut[b1, g0, r0] * (1 - fr) + lut[b1, g0, r1] * fr
    c11 = lut[b1, g1, r0] * (1 - fr) + lut[b1, g1, r1] * fr
    c0 = c00 * (1 - fg) + c01 * fg
    c1 = c10 * (1 - fg) + c11 * fg
    return torch.clamp((c0 * (1 - fb) + c1 * fb).permute(0, 3, 1, 2), 0, 1)


# ------------------------------------------------------------------
# 边缘自适应智能锐化
# ------------------------------------------------------------------
def _sharpen_torch(x, strength, protect):
    """x: (B,3,H,W) float32 [0,1] -> (B,3,H,W)"""
    if strength <= 0:
        return x
    sigma = 1.2
    k = max(3, int(sigma * 6) | 1)
    c = torch.arange(k, dtype=x.dtype, device=x.device) - k // 2
    g1 = torch.exp(-(c ** 2) / (2 * sigma * sigma))
    g1 = g1 / g1.sum()
    gw = g1.view(1, 1, 1, k).expand(3, 1, 1, k).contiguous()
    gh = g1.view(1, 1, k, 1).expand(3, 1, k, 1).contiguous()
    blur = F.conv2d(F.conv2d(x, gw, padding=(0, k // 2), groups=3),
                    gh, padding=(k // 2, 0), groups=3)
    detail = x - blur
    lum = 0.2126 * x[:, :1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]
    # reflect padding 与 cv2.Sobel 默认边界一致
    lp = F.pad(lum, (1, 1, 1, 1), mode="reflect")
    gx = lp[..., 1:-1, 2:] - lp[..., 1:-1, :-2]
    gy = lp[..., 2:, 1:-1] - lp[..., :-2, 1:-1]
    energy = torch.sqrt(gx * gx + gy * gy)
    ks = 9
    cs = torch.arange(ks, dtype=x.dtype, device=x.device) - ks // 2
    gs = torch.exp(-(cs ** 2) / (2 * 1.5 * 1.5))
    gs = gs / gs.sum()
    sw = gs.view(1, 1, 1, ks).expand(1, 1, 1, ks)
    sh = gs.view(1, 1, ks, 1).expand(1, 1, ks, 1)
    energy = F.conv2d(F.conv2d(energy, sw, padding=(0, ks // 2)), sh, padding=(ks // 2, 0))
    thr = 0.12 + protect * 1.44
    conf = energy / (energy + thr)
    return torch.clamp(x + (strength * 1.4) * detail * conf, 0, 1)


def _sharpen_cv2(img, strength, protect):
    """img: (H,W,3) float32 [0,1] -> (H,W,3)"""
    if strength <= 0 or cv2 is None:
        return img
    u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    blur = cv2.GaussianBlur(u8, (0, 0), 1.2).astype(np.float32) * (1.0 / 255.0)
    detail = cv2.subtract(img, blur)
    gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = cv2.GaussianBlur(cv2.magnitude(gx, gy), (0, 0), 1.5)
    thr = 0.12 + protect * 1.44
    conf = energy / (energy + thr)
    k = cv2.merge([conf, conf, conf]) * (strength * 1.4)
    return np.clip(cv2.add(img, cv2.multiply(detail, k)), 0, 1)


# ------------------------------------------------------------------
# CineStill 800T 标志性的高光红橙光晕（halation）
# ------------------------------------------------------------------
def _halation_cv2(x, amount):
    """x: (H,W,3) float32 [0,1]"""
    if amount <= 0 or cv2 is None:
        return x
    l = cv2.transform(x, _LUMA.reshape(1, 3))
    hi = np.clip((l - 0.72) / 0.28, 0, 1) ** 1.5
    glow = cv2.GaussianBlur(hi, (0, 0), 9.0)
    return np.clip(x + glow[..., None] * np.array([0.95, 0.28, 0.10], np.float32) * amount, 0, 1)


def _halation_torch(x, amount):
    """x: (B,3,H,W) float32 [0,1]"""
    if amount <= 0:
        return x
    lum = 0.2126 * x[:, :1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]
    hi = torch.clamp((lum - 0.72) / 0.28, 0, 1) ** 1.5
    sigma, k = 9.0, 55
    c = torch.arange(k, dtype=x.dtype, device=x.device) - k // 2
    g1 = torch.exp(-(c ** 2) / (2 * sigma * sigma))
    g1 = g1 / g1.sum()
    sw = g1.view(1, 1, 1, k).expand(1, 1, 1, k)
    sh = g1.view(1, 1, k, 1).expand(1, 1, k, 1)
    glow = F.conv2d(F.conv2d(hi, sw, padding=(0, k // 2)), sh, padding=(k // 2, 0))
    tint = torch.tensor([0.95, 0.28, 0.10], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return torch.clamp(x + glow * tint * amount, 0, 1)


# ------------------------------------------------------------------
# 相机风格预设
# ------------------------------------------------------------------
def _preset_matrix(p, dtype, device):
    wb = np.array(p["wb"], dtype=np.float32)
    sat = p["sat"]
    if p.get("mono"):
        M = np.outer(np.ones(3, np.float32), np.array([0.34, 0.56, 0.10], np.float32) * wb)
    else:
        M = np.diag(wb) * sat + (1.0 - sat) * np.outer(wb, _LUMA)
    return M


def _preset_lut(p):
    t = 0.5 + (_T - 0.5) * (1.0 + p["contrast"])
    if p["gamma"] != 1.0:
        t = np.power(np.clip(t, 0, 1), p["gamma"])
    t = np.clip(t + p["lift"], 0, 1)
    if p["roll"] > 0:
        t = np.where(t > 0.75, 0.75 + (t - 0.75) * (1.0 - p["roll"] * (t - 0.75) * 2.0), t)
    return np.round(np.clip(t, 0, 1) * 255).astype(np.uint8)


def _grade_preset_cv2(img, name, strength):
    """img: (H,W,3) float32 [0,1] -> (H,W,3)"""
    if strength <= 0 or name == "原片 · 不调色":
        return img
    p = PRESETS[name]
    M = _preset_matrix(p, np.float32, None)
    x = cv2.transform(img, M)
    x = cv2.LUT(np.clip(x * 255, 0, 255).astype(np.uint8), _preset_lut(p)).astype(np.float32) * (1.0 / 255.0)
    g8 = np.clip(cv2.transform(x, _LUMA.reshape(1, 3)) * 255, 0, 255).astype(np.uint8)
    sw3 = cv2.merge([cv2.LUT(g8, _SW_LUT)] * 3).astype(np.float32) * (1.0 / 255.0)
    hw3 = cv2.merge([cv2.LUT(g8, _HW_LUT)] * 3).astype(np.float32) * (1.0 / 255.0)
    tint = cv2.add(cv2.multiply(sw3, tuple(float(v) for v in p["sh"])),
                   cv2.multiply(hw3, tuple(float(v) for v in p["hi"])))
    x = cv2.add(x, tint)
    if p.get("halation", 0) > 0:
        x = _halation_cv2(x, p["halation"])
    if p["grain"] > 0:
        rng = np.random.default_rng(0)
        g = rng.normal(0, p["grain"], x.shape[:2]).astype(np.float32)
        gw = np.clip(1.0 - np.abs(g8.astype(np.float32) / 255.0 - 0.45) * 1.4, 0.2, 1.0)
        x += (g * gw)[..., None]
    x = np.clip(x, 0, 1)
    return cv2.addWeighted(img, 1 - strength, x, strength, 0)


def _grade_preset_torch(x, name, strength):
    """x: (B,3,H,W) float32 [0,1] -> (B,3,H,W)"""
    if strength <= 0 or name == "原片 · 不调色":
        return x
    p = PRESETS[name]
    M = torch.from_numpy(_preset_matrix(p, np.float32, None)).to(device=x.device, dtype=x.dtype)
    y = F.conv2d(x, M.view(3, 3, 1, 1))
    lut = torch.from_numpy(_preset_lut(p).astype(np.int64)).to(x.device)
    y = lut[torch.clamp((y * 255).long(), 0, 255)].to(x.dtype) / 255.0
    lum = 0.2126 * y[:, :1] + 0.7152 * y[:, 1:2] + 0.0722 * y[:, 2:3]
    g8 = torch.clamp((lum * 255).long(), 0, 255)
    sw = torch.from_numpy((_SW_LUT.astype(np.float32) / 255.0)).to(x.device)[g8]
    hw = torch.from_numpy((_HW_LUT.astype(np.float32) / 255.0)).to(x.device)[g8]
    sh = torch.tensor(p["sh"], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    hi = torch.tensor(p["hi"], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    y = torch.clamp(y + sw * sh + hw * hi, 0, 1)
    if p.get("halation", 0) > 0:
        y = _halation_torch(y, p["halation"])
    if p["grain"] > 0:
        gen = torch.Generator(device=x.device).manual_seed(0)
        noise = torch.randn((y.shape[0], 1, y.shape[2], y.shape[3]),
                            generator=gen, device=x.device, dtype=x.dtype) * p["grain"]
        gw = torch.clamp(1.0 - torch.abs(lum[:, 0:1] - 0.45) * 1.4, 0.2, 1.0)
        y = torch.clamp(y + noise * gw, 0, 1)
    return x * (1 - strength) + y * strength


# ------------------------------------------------------------------
# 手动微调（始终生效，独立于风格强度）
# ------------------------------------------------------------------
def _manual_cv2(x, ev, contrast, sat, temp, hi, sh, grain, vignette):
    if cv2 is None:
        return x
    if ev != 0:
        x = cv2.multiply(x, 2.0 ** ev)
    if contrast != 0:
        x = cv2.add(cv2.multiply(x, 1.0 + contrast), 0.5 * (1.0 - (1.0 + contrast)))
    if temp != 0:
        x = cv2.multiply(x, (1.0 + 0.25 * temp, 1.0, 1.0 - 0.25 * temp))
    if sat != 1.0:
        l = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]) * (1.0 - sat)
        x = cv2.add(cv2.multiply(x, sat), cv2.merge([l, l, l]))
    if hi != 0 or sh != 0:
        l = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        sw = np.clip(1.0 - l / 0.55, 0, 1)
        sw *= sw
        hw = np.clip((l - 0.45) / 0.55, 0, 1)
        hw *= hw
        x = cv2.add(x, sw[..., None] * sh + hw[..., None] * hi)
    if grain != 0:
        rng = np.random.default_rng(0)
        g = rng.normal(0, grain, x.shape[:2]).astype(np.float32)
        l = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        gw = np.clip(1.0 - np.abs(l - 0.45) * 1.4, 0.2, 1.0)
        x += (g * gw)[..., None]
    if vignette > 0:
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rr = ((xx / max(1, w - 1) - 0.5) ** 2 + (yy / max(1, h - 1) - 0.5) ** 2) * 2.0
        x *= (1.0 - vignette * np.clip(rr, 0, 1))[..., None]
    return np.clip(x, 0, 1)


def _manual_torch(x, ev, contrast, sat, temp, hi, sh, grain, vignette):
    if ev != 0:
        x = x * (2.0 ** ev)
    if contrast != 0:
        x = 0.5 + (x - 0.5) * (1.0 + contrast)
    if temp != 0:
        x = x * torch.tensor([1.0 + 0.25 * temp, 1.0, 1.0 - 0.25 * temp],
                             device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    if sat != 1.0:
        l = 0.2126 * x[:, :1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]
        x = l + (x - l) * sat
    if hi != 0 or sh != 0:
        l = 0.2126 * x[:, :1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]
        sw = torch.clamp(1.0 - l / 0.55, 0, 1) ** 2
        hw = torch.clamp((l - 0.45) / 0.55, 0, 1) ** 2
        x = x + sw * sh + hw * hi
    if grain != 0:
        gen = torch.Generator(device=x.device).manual_seed(0)
        lum = 0.2126 * x[:, :1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]
        gw = torch.clamp(1.0 - torch.abs(lum - 0.45) * 1.4, 0.2, 1.0)
        noise = torch.randn((x.shape[0], 1, x.shape[2], x.shape[3]),
                            generator=gen, device=x.device, dtype=x.dtype) * grain
        x = x + noise * gw
    if vignette > 0:
        h, w = x.shape[2], x.shape[3]
        yy = torch.linspace(-0.5, 0.5, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1)
        xx = torch.linspace(-0.5, 0.5, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w)
        rr = torch.clamp((xx * xx + yy * yy) * 2.0, 0, 1)
        x = x * (1.0 - vignette * rr)
    return torch.clamp(x, 0, 1)


class JosiaColorGrade:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图像": ("IMAGE",),
                "滤镜风格": (STYLE_CHOICES, {
                    "default": DEFAULT_STYLE,
                    "tooltip": "默认「原片 · 不调色」；10 款为 2025 年度最流行的相机/胶片风格 + 10 款人像专用风格，各自带默认最佳效果，可再用下方微调覆盖。\n"
                               "自定义 LUT (.cube 文件)：请把 .cube 文件放到本插件的 luts 文件夹后重启 ComfyUI。",
                }),
                "风格强度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                  "tooltip": "预设/LUT 与原片混合比例。0=仅锐化不调色，1=预设原味，>1 加重风格。"}),
                "智能锐化": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 2.0, "step": 0.05,
                                  "tooltip": "边缘自适应锐化强度：发丝/睫毛/轮廓更清晰，平坦区与噪点受保护。"}),
                "细节保护": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.0, "step": 0.05,
                                  "tooltip": "越高越抑制皮肤纹理与噪点被放大、越少白边光晕；0=全图均匀锐化。"}),
                "运行设备": (DEVICE_CHOICES, {
                    "default": DEFAULT_DEVICE,
                    "tooltip": "自动(GPU优先)：有 CUDA 就走 GPU（1024² 约 2.6ms），否则 CPU；\n"
                               "GPU (CUDA)：强制 GPU，无 CUDA 时自动回退 CPU；CPU：强制 CPU OpenCV 路径。",
                }),
            },
            "optional": {
                "高级微调": (ADVANCED_TOGGLE, {
                    "default": ADVANCED_TOGGLE[0],
                    "tooltip": "点「展开」显示下方曝光/对比/饱和/色温/高光/阴影/颗粒/暗角/LUT 文件微调控件。",
                }),
                "曝光": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.05, "advanced": True}),
                "对比度": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.05, "advanced": True}),
                "饱和度": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "advanced": True}),
                "色温": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.05, "advanced": True,
                                "tooltip": "负值偏冷，正值偏暖。"}),
                "高光": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.01, "advanced": True}),
                "阴影": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.01, "advanced": True}),
                "颗粒": ("FLOAT", {
                    "default": 0.0, "min": -0.06, "max": 0.06, "step": 0.002, "advanced": True,
                    "tooltip": "0=使用所选预设自带颗粒；负值减弱/关闭颗粒（如 Tri-X 黑白想更细腻填 -0.014），正值增强。",
                }),
                "暗角": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "advanced": True}),
                "LUT 文件": (LUT_CHOICES, {
                    "default": LUT_CHOICES[0], "advanced": True,
                    "tooltip": "仅在「滤镜风格」选「自定义 LUT (.cube 文件)」时生效。",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    FUNCTION = "grade"
    CATEGORY = "后期"

    def grade(self, 图像, 滤镜风格=DEFAULT_STYLE, 风格强度=1.0, 智能锐化=0.60,
              细节保护=0.70, 运行设备=DEFAULT_DEVICE, 高级微调=ADVANCED_TOGGLE[0],
              曝光=0.0, 对比度=0.0, 饱和度=1.0, 色温=0.0, 高光=0.0, 阴影=0.0,
              颗粒=0.0, 暗角=0.0, **kwargs):
        try:  # 记住这次进入调色的原始图（已锐化/未调色之前），供免执行实时预览直接套参数
            _LAST_BASE["img"] = 图像.detach().to("cpu", torch.float32).clone()
        except Exception:
            pass
        滤镜风格 = STYLE_ALIASES.get(滤镜风格, 滤镜风格)
        lut_file = kwargs.get("LUT 文件", LUT_CHOICES[0])
        if 滤镜风格 == "自定义 LUT (.cube 文件)":
            real_luts = [f for f in _scan_luts() if not str(f).startswith("(")]
            if not real_luts:
                raise ValueError(
                    "已选「自定义 LUT (.cube 文件)」，但 luts 文件夹里还没有 .cube 文件。\n"
                    "请把 .cube 文件放进：%s\n放好后重启 ComfyUI，再在「高级微调 → LUT 文件」里选择它。" % LUT_DIR
                )
            if not lut_file or str(lut_file).startswith("("):
                raise ValueError("请先在「高级微调 → LUT 文件」下拉里选择一个 .cube 文件。")
        manual = (float(曝光), float(对比度), float(饱和度), float(色温),
                  float(高光), float(阴影), float(颗粒), float(暗角))
        use_gpu = False
        if 运行设备 == DEVICE_CHOICES[1]:  # GPU (CUDA)
            use_gpu = torch.cuda.is_available()
        elif 运行设备 == DEVICE_CHOICES[0]:  # 自动
            use_gpu = torch.cuda.is_available()
        # CPU 路径（cv2）
        if not use_gpu:
            if cv2 is None:
                use_gpu = torch.cuda.is_available()
            else:
                out = []
                for i in range(图像.shape[0]):
                    img = np.ascontiguousarray(图像[i].detach().cpu().numpy(), dtype=np.float32)
                    img = _sharpen_cv2(img, float(智能锐化), float(细节保护))
                    if 滤镜风格 == "自定义 LUT (.cube 文件)":
                        if lut_file and not str(lut_file).startswith("("):
                            lut = _load_cube(str(lut_file))
                            styled = _apply_lut_np(img, lut)
                            img = cv2.addWeighted(img, 1 - float(风格强度), styled, float(风格强度), 0)
                    else:
                        img = _grade_preset_cv2(img, 滤镜风格, float(风格强度))
                    img = _manual_cv2(img, *manual)
                    out.append(img)
                return (torch.from_numpy(np.stack(out, axis=0)),)
        # GPU 路径（全 torch，零 CPU 往返）
        dev = torch.device("cuda")
        x = 图像.to(device=dev, dtype=torch.float32).permute(0, 3, 1, 2).contiguous()
        x = _sharpen_torch(x, float(智能锐化), float(细节保护))
        if 滤镜风格 == "自定义 LUT (.cube 文件)":
            if lut_file and not str(lut_file).startswith("("):
                lut = _load_cube(str(lut_file))
                styled = _apply_lut_torch(x, lut, dev)
                x = x * (1 - float(风格强度)) + styled * float(风格强度)
        else:
            x = _grade_preset_torch(x, 滤镜风格, float(风格强度))
        x = _manual_torch(x, *manual)
        return (x.permute(0, 2, 3, 1).contiguous(),)


NODE_CLASS_MAPPINGS["ColorGrade"] = JosiaColorGrade
NODE_DISPLAY_NAME_MAPPINGS["ColorGrade"] = "实时调色+智能锐化"
# 旧 ID 保留为别名，兼容已保存的工作流
NODE_CLASS_MAPPINGS["JosiaColorGrade"] = JosiaColorGrade
NODE_DISPLAY_NAME_MAPPINGS["JosiaColorGrade"] = "实时调色+智能锐化 (旧ID)"


# ------------------------------------------------------------------
# 免执行实时预览：直接对最近一次进入调色节点的输入图套用当前参数
# （不提交队列、不跑工作流、不碰 ComfyUI 缓存）
# ------------------------------------------------------------------
_LAST_BASE = {"img": None}
PREVIEW_SUBDIR = "josia_color_grade"
PREVIEW_KEEP = 12


def _register_preview_route():
    try:
        from aiohttp import web
        from server import PromptServer
        inst = getattr(PromptServer, "instance", None)
        if inst is None:
            return
        routes = inst.routes
    except Exception:
        return

    async def _preview(request):
        src = _LAST_BASE.get("img")
        if src is None:
            return web.json_response({"error": "NO_BASE", "message": "还没有底图，请先手动运行一次工作流"}, status=409)
        try:
            data = await request.json()
        except Exception:
            data = {}
        if not isinstance(data, dict):
            data = {}

        def _f(key, dflt):
            try:
                return float(data.get(key, dflt))
            except Exception:
                return float(dflt)

        try:
            kw = dict(
                滤镜风格=str(data.get("滤镜风格", DEFAULT_STYLE)),
                风格强度=_f("风格强度", 1.0),
                智能锐化=_f("智能锐化", 0.60),
                细节保护=_f("细节保护", 0.70),
                运行设备=str(data.get("运行设备", DEFAULT_DEVICE)),
                高级微调=ADVANCED_TOGGLE[0],
                曝光=_f("曝光", 0.0),
                对比度=_f("对比度", 0.0),
                饱和度=_f("饱和度", 1.0),
                色温=_f("色温", 0.0),
                高光=_f("高光", 0.0),
                阴影=_f("阴影", 0.0),
                颗粒=_f("颗粒", 0.0),
                暗角=_f("暗角", 0.0),
            )
            kw["LUT 文件"] = str(data.get("LUT 文件", LUT_CHOICES[0]))
            out = JosiaColorGrade().grade(src, **kw)[0]
        except Exception as e:
            return web.json_response({"error": "GRADE_FAILED", "message": str(e)}, status=400)
        try:
            import uuid
            import folder_paths
            from PIL import Image
            arr = (out[0].detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            d = os.path.join(folder_paths.get_temp_directory(), PREVIEW_SUBDIR)
            os.makedirs(d, exist_ok=True)
            fn = "jcg_%s.png" % uuid.uuid4().hex[:10]
            Image.fromarray(arr).save(os.path.join(d, fn), compress_level=1)
            files = sorted(glob.glob(os.path.join(d, "jcg_*.png")), key=os.path.getmtime, reverse=True)
            for old in files[PREVIEW_KEEP:]:
                try:
                    os.remove(old)
                except Exception:
                    pass
            return web.json_response({"filename": fn, "subfolder": PREVIEW_SUBDIR, "type": "temp"})
        except Exception as e:
            return web.json_response({"error": "SAVE_FAILED", "message": str(e)}, status=500)

    try:
        routes.post("/josia_color_grade/preview")(_preview)
    except Exception:
        pass


_register_preview_route()
