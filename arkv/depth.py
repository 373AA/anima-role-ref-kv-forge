"""姿势槽深度图：图库素材优先用自带 depth，其余走 DepthAnything V2 推理。

调用方（scripts/anima_role_ref_kv.py）负责先判断图库素材有没有 full_depth，
本模块只做「给一张图，出灰阶深度图」这一件事。

约定
----
* 输出灰阶（RGB 三通道同值），近亮远暗，与 ai-pose-gallery-zh 的 img/depth 观感一致。
* 默认先用 person 分割把人抠出来、背景压黑；keep_bg=True 时保留整图深度。
* 权重放 arkv/models/depth/、结果缓存放 arkv/cache/depth/，两者都在 .gitignore 里。
"""

from __future__ import annotations

import hashlib
import os
import threading

import numpy as np
from PIL import Image, ImageFilter

EXT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_REPO = "depth-anything/Depth-Anything-V2-Base-hf"
MODEL_DIR = os.path.join(EXT_DIR, "arkv", "models", "depth", "DepthAnythingV2-Base-hf")
CACHE_DIR = os.path.join(EXT_DIR, "arkv", "cache", "depth")

# 按优先级找分割权重，都是 ultralytics 的 person 实例分割
PERSON_MODELS = ("person_yolov8m-seg.pt", "person_yolov8s-seg.pt", "person_yolov8n-seg.pt")

_LOCK = threading.RLock()
_STATE = {"model": None, "processor": None, "device": ""}


def log(msg):
    print(f"[ARKV Depth] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 权重
# ---------------------------------------------------------------------------


def model_present():
    return os.path.isfile(os.path.join(MODEL_DIR, "model.safetensors")) or os.path.isfile(
        os.path.join(MODEL_DIR, "pytorch_model.bin")
    )


def ensure_model():
    """权重不在就从镜像拉；HF 直连 TLS 会被重置，默认走 hf-mirror。"""
    if model_present():
        return MODEL_DIR
    from huggingface_hub import snapshot_download

    endpoint = (
        os.environ.get("ARKV_HF_ENDPOINT")
        or os.environ.get("HF_ENDPOINT")
        or "https://hf-mirror.com"
    )
    os.makedirs(MODEL_DIR, exist_ok=True)
    log(f"下载深度模型 {MODEL_REPO} → {MODEL_DIR}（endpoint={endpoint}，约 390 MB）")
    snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=MODEL_DIR,
        endpoint=endpoint,
        allow_patterns=("*.json", "*.safetensors", "*.txt"),
        max_workers=4,
    )
    if not model_present():
        raise RuntimeError(f"下载完成但没有权重文件：{MODEL_DIR}")
    return MODEL_DIR


def load():
    """懒加载单例：Base 约 391 MB，常驻不吃亏，不做过期卸载。"""
    with _LOCK:
        if _STATE["model"] is not None:
            return _STATE["model"], _STATE["processor"], _STATE["device"]
        ensure_model()
        import torch
        from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoImageProcessor.from_pretrained(MODEL_DIR)
        model = DepthAnythingForDepthEstimation.from_pretrained(MODEL_DIR)
        model.to(device).eval()
        _STATE.update(model=model, processor=processor, device=device)
        log(f"深度模型就绪 device={device}")
        return model, processor, device


def release():
    """显存吃紧时手动卸（预留，界面上暂不给按钮）。"""
    import torch

    with _LOCK:
        _STATE.update(model=None, processor=None, device="")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 推理
# ---------------------------------------------------------------------------


def _raw_depth(img):
    """整图相对深度 → PIL L（0-255，近亮远暗）。"""
    import torch

    model, processor, device = load()
    w, h = img.size
    with torch.no_grad():
        inputs = processor(images=img.convert("RGB"), return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        out = model(**inputs)
        pred = out.predicted_depth
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1).float(), size=(h, w), mode="bicubic", align_corners=False
        )
    arr = pred.squeeze(1).squeeze(0).float().cpu().numpy()
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        arr = np.zeros_like(arr)
    else:
        arr = (arr - lo) / (hi - lo) * 255.0
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode="L")


def _default_model_dirs():
    dirs = []
    try:
        from modules import paths  # Forge 运行时可用

        dirs.append(os.path.join(paths.models_path, "adetailer"))
        dirs.append(os.path.join(paths.models_path, "ultralytics"))
    except Exception:
        pass
    # 独立跑脚本时的兜底：<forge>/webui/models
    dirs.append(os.path.join(os.path.dirname(os.path.dirname(EXT_DIR)), "models", "adetailer"))
    dirs.append(os.path.join(os.path.dirname(os.path.dirname(EXT_DIR)), "models", "ultralytics"))
    return dirs


def person_mask(img, model_dirs=None, confidence=0.3):
    """取最大那个人物的 mask（PIL L，0/255），找不到返回 None。"""
    from . import face_detect

    for root in model_dirs or _default_model_dirs():
        if not os.path.isdir(root):
            continue
        for name in PERSON_MODELS:
            path = os.path.join(root, name)
            if not os.path.isfile(path):
                continue
            try:
                res = face_detect.detect(path, img, confidence=confidence)
            except Exception as exc:
                log(f"person 分割失败（{name}）：{exc}")
                break
            if not res.masks:
                break
            best, best_area = None, -1.0
            for box, mask in zip(res.bboxes, res.masks):
                area = max(0.0, (box[2] - box[0])) * max(0.0, (box[3] - box[1]))
                if area > best_area:
                    best, best_area = mask, area
            if best is None:
                break
            return best.point(lambda v: 255 if v > 127 else 0).filter(ImageFilter.MaxFilter(5))
    return None


def _apply_mask(depth_l, mask):
    arr = np.asarray(depth_l, dtype=np.float32)
    m = np.asarray(mask, dtype=np.float32) / 255.0
    arr = arr * m
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode="L")


# ---------------------------------------------------------------------------
# 对外
# ---------------------------------------------------------------------------


def _cache_path(img, keep_bg, tagged):
    digest = hashlib.sha1()
    digest.update(img.convert("RGB").tobytes())
    digest.update(f"|{img.width}x{img.height}|bg={int(bool(keep_bg))}|{tagged}".encode())
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, digest.hexdigest()[:24] + ".png")


def estimate(img, keep_bg=False, use_cache=True):
    """返回 (灰阶深度图 RGB, 说明文字)。

    keep_bg=False 时先抠人、背景压黑；分割不可用就退化成整图并说明。
    """
    if img is None:
        raise ValueError("没有输入图")
    img = img.convert("RGB")
    key = _cache_path(img, keep_bg, "v2-base-m1")
    if use_cache and os.path.isfile(key):
        try:
            return Image.open(key).convert("RGB"), _note(keep_bg, cached=True)
        except Exception:
            pass

    depth_l = _raw_depth(img)
    note_suffix = ""
    if not keep_bg:
        mask = person_mask(img)
        if mask is None:
            note_suffix = "，没找到人物分割，按整图算"
        else:
            depth_l = _apply_mask(depth_l, mask)

    out = Image.merge("RGB", (depth_l, depth_l, depth_l))
    if use_cache:
        try:
            depth_l.save(key)
        except Exception as exc:
            log(f"写深度缓存失败：{exc}")
    return out, _note(keep_bg, cached=False) + note_suffix


def _note(keep_bg, cached=False):
    body = "连背景" if keep_bg else "抠人+黑底"
    tail = " · 缓存命中" if cached else ""
    return f"DepthAnything V2 Base（{body}）{tail}"