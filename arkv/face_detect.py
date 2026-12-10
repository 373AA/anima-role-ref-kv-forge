"""插件自带的 YOLO 检测/分割推理（不再依赖 ADetailer 扩展）。

复刻自 ADetailer 的 ultralytics_predict 精简路径：
  - 直接 `from ultralytics import YOLO` 加载本地 .pt；
  - 输出检测框（xyxy）与分割掩码（PIL L 图）；
  - 预览图、类别过滤、mediapipe 等本插件用不到，这里不做。

模型权重仍从 `models/adetailer`、`models/ultralytics` 目录读取，路径约定不变。
"""

from __future__ import annotations

import numpy as np
from PIL import Image


class DetectResult:
    """轻量结果对象：bboxes 为 [[x1, y1, x2, y2], ...]，masks 为 PIL L 图列表或 None。"""

    def __init__(self, bboxes=None, masks=None):
        self.bboxes = bboxes or []
        self.masks = masks


def _masks_to_pil(mask_tensor, size):
    """(N, H, W) 掩码张量 → PIL L 图列表，resize 到原图 (W, H)。"""
    arr = (mask_tensor.cpu().numpy() * 255).astype(np.uint8)
    return [Image.fromarray(m, mode="L").resize(size) for m in arr]


def detect(model_path, image, confidence=0.3, device=""):
    """跑一次 YOLO 检测/分割。

    Parameters
    ----------
    model_path : str
        本地 .pt 模型绝对路径。
    image : PIL.Image.Image
        原图。
    confidence : float
        置信度阈值。
    device : str
        推理设备，空串交给 ultralytics 自动选择。
    """
    from ultralytics import YOLO

    model = YOLO(model_path)
    pred = model(image, conf=confidence, device=device)
    res = pred[0]

    bboxes = []
    if res.boxes is not None and res.boxes.xyxy is not None:
        b = res.boxes.xyxy.cpu().numpy()
        if b.size:
            bboxes = b.tolist()

    masks = None
    if res.masks is not None and res.masks.data is not None:
        masks = _masks_to_pil(res.masks.data, image.size)

    return DetectResult(bboxes=bboxes, masks=masks)
