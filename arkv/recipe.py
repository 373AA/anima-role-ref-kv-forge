"""三槽位配方 → 提示词组装。

对齐 ai-pose-gallery-zh Web Studio 的做法：
  人像槽 / 姿势槽 / 服装槽各选一份素材，选中的服装带英文关键词，
  叠加一层「画风预设」前缀，再和用户自己写的提示词拼成最终提示词。

与 studio 的差别（也是本移植的取舍）：
  人像槽与姿势槽**不进提示词**，它们走 Anima 的 KV 双路（frame 10 / frame 20），
  只有服装槽和画风预设会写成文字。这样姿势不会被语言描述和视觉参考互相拉扯。
"""

from __future__ import annotations

# 12 种画风预设：key 是显示名，值是 (正向前缀, 负向前缀)
STYLE_PRESETS = {
    "无预设（跟随参考图）": ("", ""),
    "写实人像写真": (
        "photorealistic portrait photo, natural skin texture, soft window light, 85mm lens, shallow depth of field, fine detail",
        "cartoon, illustration, painting, over-smoothed skin",
    ),
    "日韩杂志画报": (
        "editorial fashion photography, magazine cover style, clean composition, stylish outfit, crisp studio lighting, high fashion",
        "casual snapshot, cluttered background",
    ),
    "复古胶片写真": (
        "vintage film photography, kodak portra 400, visible grain, warm faded tones, analog color shift, soft contrast",
        "digital sharpness, neon, hdr",
    ),
    "2.5D 游戏原画立绘": (
        "2.5D game character illustration, semi-realistic anime style, clean lineart with soft rendering, cinematic rim light, full body stand pose",
        "flat cel shading only, low detail",
    ),
    "日系二次元插画": (
        "japanese anime illustration, clean lineart, cel shading, vibrant colors, detailed expressive eyes, soft gradient background",
        "photorealistic, 3d render, sketchy lines",
    ),
    "新海诚感动画电影": (
        "makoto shinkai style anime film still, dramatic sky, lens flare, highly detailed background, emotional lighting, cinematic composition",
        "flat lighting, plain background",
    ),
    "日式黑白漫画网点": (
        "japanese black and white manga, screentone shading, ink lineart, monochrome, high contrast",
        "color, grayscale photo, 3d",
    ),
    "3D 次世代角色渲染": (
        "3d character render, next-gen game asset, subsurface scattering, rim light, physically based materials, octane render, 8k",
        "flat illustration, sketch, low poly",
    ),
    "3D 潮玩手办质感": (
        "designer toy figure, vinyl toy texture, glossy plastic, studio product shot, soft shadow, collectible statue",
        "flat 2d, anime lineart",
    ),
    "赛博朋克霓虹": (
        "cyberpunk neon lighting, magenta and cyan rim light, futuristic city night, wet reflective surfaces, volumetric haze",
        "daylight, pastel, rustic",
    ),
    "角色设定集立绘": (
        "character design sheet, full body, pure white background, clean presentation, front view, neutral pose, reference sheet",
        "complex background, scenery, cropped body",
    ),
}

DEFAULT_STYLE = "无预设（跟随参考图）"
STYLE_NAMES = list(STYLE_PRESETS.keys())

# 姿势槽不进提示词，但保留一句可选的弱提示（默认关闭）
POSE_HINT = ""


def _clean(text):
    return " ".join(str(text or "").split())


def _dedupe_join(parts):
    seen, out = set(), []
    for part in parts:
        part = _clean(part)
        if not part:
            continue
        key = part.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(part)
    return ", ".join(out)


def costume_keywords(selected, override=""):
    """服装槽 → 英文关键词。override（用户手填）优先。"""
    if override and override.strip():
        return override.strip()
    item = (selected or {}).get("costume") or {}
    for key in ("prompt", "name"):
        value = (item.get(key) or "").strip()
        if value:
            return value
    return ""


def build_recipe(base_prompt, base_negative, style, selected, costume_override=""):
    """返回 (正向提示词, 负向提示词, 配方摘要)。"""
    prefix, neg_prefix = STYLE_PRESETS.get(style, STYLE_PRESETS[DEFAULT_STYLE])
    costume = costume_keywords(selected, costume_override)

    positive = _dedupe_join([prefix, base_prompt, costume, POSE_HINT])
    negative = _dedupe_join([neg_prefix, base_negative])

    names = []
    for slot, label in (("role", "人像"), ("costume", "服装"), ("pose", "姿势")):
        item = (selected or {}).get(slot) or {}
        if item.get("name"):
            names.append(f"{label}:{item['name']}")
    summary = " ／ ".join(names) if names else "未使用图库素材"
    if style and style != DEFAULT_STYLE:
        summary += f" ／ 画风:{style}"
    return positive, negative, summary


def describe_style(style):
    prefix, _neg = STYLE_PRESETS.get(style, STYLE_PRESETS[DEFAULT_STYLE])
    return prefix or "（不加画风前缀，完全跟随参考图与你的提示词）"