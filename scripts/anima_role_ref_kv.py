"""Anima 参考三槽（Ref Slots）—— Forge Neo 移植版

对应 ComfyUI 的 anima-role-ref-kv 3.1：
  1. adapter 是一组 per-block LoRA（rank 128 / alpha 128 → scale 1.0），
     作用于 self_attn 的 q/k/v/output_proj 与 mlp 的 layer1/layer2；
  2. 参考图 VAE 编码后，用 timesteps=0 与 adapter 内置的空 prompt context 跑一遍，
     在每块 self_attn 上抓归一化后的 k/v；
  3. 采样时把参考 k/v 拼到当前序列的 k/v 前面（序列维）；
  4. v3.x 的两路参考都读 adapter 里存的空 prompt context。

第一版范围：角色参考可用；姿势参考留接口（v3.0 的独立 RoPE frame 尚未接）。
"""

import contextlib
import hashlib
import math
import os
import sys
import time
import traceback

import numpy as np
import torch
from PIL import Image

import gradio as gr

import modules.scripts as scripts
from modules import shared, paths

_EXT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EXT_DIR not in sys.path:
    sys.path.insert(0, _EXT_DIR)

from arkv import depth as arkv_depth  # noqa: E402
from arkv import face_detect  # noqa: E402
from arkv import gallery as arkv_gallery  # noqa: E402
from arkv import recipe as arkv_recipe  # noqa: E402

TARGETS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.output_proj",
    "mlp.layer1",
    "mlp.layer2",
)

EMPTY_CONTEXT_KEY = "anima_role_ref_kv.empty_context"
ADAPTER_PREFIX = "diffusion_model.blocks."

STATE = {
    "enabled": False,
    "ref_kv": None,
    # 按 token 网格索引的参考 KV：{(h_tokens, w_tokens): [每块 (k, v) 或 None]}
    # 高清修复（Hires.fix）第二遍的分辨率不同，RoPE 位置必须按那一遍的网格重建，
    # 否则参考图会被按基础分辨率的位置塞进更大画布，引导偏掉。
    "ref_kv_map": None,
    "seen_seq": None,
    "nan_logged": False,
    "adapter_path": None,
    "applied": 0,
    "message": "",
    "hooks": [],
    "capture": None,
    # 人脸提取：原图 / 矩形裁脸 / 仅脸 / 头发 / 全身 多图缓存，界面循环切换
    "role_orig": None,
    "role_bbox": None,
    "role_face": None,
    "role_headhair": None,
    "role_person": None,
    "role_view": 0,
    # 姿势槽深度切换：原图 / 深度图 两份缓存，view 决定按钮文案与 KV 实际喂哪张
    "pose_orig": None,
    "pose_depth": None,
    "pose_view": "orig",
    "pose_depth_sig": None,
    # 参考 KV 自检：哪一路出现了 NaN/Inf（"人像"/"姿势"），用于给界面提示
    "kv_bad": None,
}

_PATCHED = {"done": False}
_LOG_PATH = None


def _log_path():
    """日志同时落盘：控制台重定向经常失效，黑图这类偶发故障只能靠文件回查。"""
    global _LOG_PATH
    if _LOG_PATH is None:
        try:
            cache = os.path.join(_EXT_DIR, "arkv", "cache")
            os.makedirs(cache, exist_ok=True)
            _LOG_PATH = os.path.join(cache, "arkv.log")
        except Exception:
            _LOG_PATH = ""
    return _LOG_PATH


def log(msg):
    print(f"[Anima RoleRefKV] {msg}", flush=True)
    try:
        path = _log_path()
        if path:
            if os.path.isfile(path) and os.path.getsize(path) > 2 * 1024 * 1024:
                try:
                    os.replace(path, path + ".1")
                except Exception:
                    pass
            with open(path, "a", encoding="utf-8") as fh:
                fh.write("{0} {1}\n".format(time.strftime("%Y-%m-%d %H:%M:%S"), msg))
    except Exception:
        pass


# ----------------------------------------------------------------------------
# 适配器
# ----------------------------------------------------------------------------


def list_adapters():
    root = os.path.join(paths.models_path, "Lora")
    out = []
    if os.path.isdir(root):
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                if name.endswith(".safetensors") and "role-ref-kv" in name.lower():
                    out.append(os.path.relpath(os.path.join(dirpath, name), root).replace("\\", "/"))
    return sorted(out)


def load_adapter(path):
    from safetensors import safe_open

    blocks, empty = {}, None
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
        ver = meta.get("anima_role_ref_kv_version", "")
        if not ver.startswith("3"):
            raise ValueError(f"adapter 版本 {ver or '未知'}，需要 3.x")
        keys = list(f.keys())
        if EMPTY_CONTEXT_KEY in keys:
            empty = f.get_tensor(EMPTY_CONTEXT_KEY)
        for key in keys:
            if not key.startswith(ADAPTER_PREFIX):
                continue
            rest = key[len(ADAPTER_PREFIX):]
            idx_str, _, tail = rest.partition(".")
            if not idx_str.isdigit():
                continue
            idx = int(idx_str)
            for mod in TARGETS:
                prefix = mod + "."
                if not tail.startswith(prefix):
                    continue
                side = tail[len(prefix):]
                slot = blocks.setdefault(idx, {}).setdefault(mod, {})
                if side == "lora_down.weight":
                    slot["down"] = f.get_tensor(key)
                elif side == "lora_up.weight":
                    slot["up"] = f.get_tensor(key)
                elif side == "alpha":
                    slot["alpha"] = f.get_tensor(key)
                break

    for idx, mods in blocks.items():
        for mod, slot in mods.items():
            if "down" not in slot or "up" not in slot:
                raise ValueError(f"{idx}.{mod} 缺少 down/up")
            if "alpha" not in slot:
                slot["alpha"] = torch.tensor(float(slot["down"].shape[0]))
    return blocks, empty


def _module(net, idx, name):
    m = net.blocks[idx]
    for part in name.split("."):
        m = getattr(m, part)
    return m


def validate(net, blocks):
    problems = []
    n = len(getattr(net, "blocks", ()))
    if n not in (28, 40):
        problems.append(f"block 数 {n} 不是 Anima 2B(28)/2.9B(40)")
        return problems
    if blocks and max(blocks) >= n:
        problems.append(f"adapter 最大 block {max(blocks)} ≥ 模型 {n}")
    for idx in sorted(blocks):
        if idx >= n:
            continue
        for mod, slot in blocks[idx].items():
            try:
                m = _module(net, idx, mod)
            except AttributeError:
                problems.append(f"{idx}.{mod} 模型里不存在")
                continue
            if slot["down"].shape[1] != m.in_features:
                problems.append(f"{idx}.{mod} down 列数 {slot['down'].shape[1]} ≠ in_features {m.in_features}")
            if slot["up"].shape[0] != m.out_features:
                problems.append(f"{idx}.{mod} up 行数 {slot['up'].shape[0]} ≠ out_features {m.out_features}")
    return problems


def _make_lora_hook(down, up, scale):
    def hook(module, inputs, output):
        x = inputs[0]
        d = down.to(device=x.device, dtype=x.dtype)
        u = up.to(device=x.device, dtype=x.dtype)
        delta = torch.nn.functional.linear(torch.nn.functional.linear(x, d), u) * scale
        return output + delta.to(output.dtype)

    return hook


def apply_lora(net, blocks, strength=1.0):
    """用 forward hook 注入 LoRA 增量，不改权重（推理态张量不支持原地写）。"""
    restore_lora(net)
    hooks = []
    for idx, mods in blocks.items():
        for mod, slot in mods.items():
            m = _module(net, idx, mod)
            down, up = slot["down"], slot["up"]
            alpha = float(slot["alpha"].reshape(-1)[0])
            scale = (alpha / max(down.shape[0], 1)) * strength
            hooks.append(m.register_forward_hook(_make_lora_hook(down, up, scale)))
    STATE["hooks"] = hooks
    return len(hooks)


def restore_lora(net):
    for h in STATE.get("hooks") or []:
        try:
            h.remove()
        except Exception:
            pass
    STATE["hooks"] = []

    for block in getattr(net, "blocks", ()):
        for mod in TARGETS:
            obj = block
            for part in mod.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is None:
                continue
            backup = getattr(obj, "_arkv_backup", None)
            if backup is not None:
                obj.weight.data = backup.to(obj.weight.device, obj.weight.dtype)
                delattr(obj, "_arkv_backup")


# ----------------------------------------------------------------------------
# SelfCrossAttention 补丁：记录 / 注入参考 k/v
# ----------------------------------------------------------------------------


def _patch_attention():
    if _PATCHED["done"]:
        return
    try:
        from backend.nn.anima import SelfCrossAttention
    except Exception as exc:
        log(f"无法导入 SelfCrossAttention: {exc}")
        return

    original = SelfCrossAttention.forward

    def forward(self, x, context=None, rope_emb=None, transformer_options={}):
        q, k, v = self.compute_qkv(x, context, rope_emb=rope_emb)

        idx = getattr(self, "_arkv_idx", None)
        if idx is not None:
            record = STATE.get("capture")
            if record is not None:
                record[idx] = (k.detach(), v.detach())
            seq = int(k.shape[1])
            kv_map = STATE.get("ref_kv_map")
            ref_kv = None
            if kv_map:
                seen = STATE.get("seen_seq")
                if seen is not None and seq not in seen:
                    seen.add(seq)
                    known = any(h * w == seq for (h, w) in kv_map)
                    log(f"注意力 token {seq}（{len(kv_map)} 套参考 KV："
                        f"{'命中' if known else '不匹配，本次不注入'}）")
                for (gh, gw), kv in kv_map.items():
                    if gh * gw == seq:
                        ref_kv = kv
                        break
            elif STATE.get("ref_kv") is not None:
                ref_kv = STATE.get("ref_kv")
            if ref_kv is not None and idx < len(ref_kv) and ref_kv[idx] is not None:
                rk, rv = ref_kv[idx]
                if rk.device != k.device:
                    rk, rv = rk.to(k.device), rv.to(k.device)
                if rk.shape[0] != k.shape[0]:
                    rk = rk.expand(k.shape[0], -1, -1, -1)
                    rv = rv.expand(v.shape[0], -1, -1, -1)
                k = torch.cat([rk.to(k.dtype), k], dim=1)
                v = torch.cat([rv.to(v.dtype), v], dim=1)

        return self.compute_attention(q, k, v, transformer_options=transformer_options)

    SelfCrossAttention.forward = forward
    SelfCrossAttention._arkv_original = original
    _PATCHED["done"] = True
    log("SelfCrossAttention 已打补丁")


def bind_indices(net):
    for i, block in enumerate(net.blocks):
        try:
            block.self_attn._arkv_idx = i
        except AttributeError:
            pass


def get_anima_net():
    model = getattr(shared, "sd_model", None)
    if model is None:
        return None
    try:
        net = model.forge_objects.unet.model.diffusion_model
    except Exception:
        return None
    return net if net.__class__.__name__ == "Anima" else None


# ----------------------------------------------------------------------------
# 参考 latent 与参考 K/V
# ----------------------------------------------------------------------------


def pil_to_latent(img, megapixels=0.5625):
    model = shared.sd_model
    w, h = img.size
    s = min(1.0, (megapixels * 1024 * 1024 / max(w * h, 1)) ** 0.5)
    size = (max(16, int(w * s) // 16 * 16), max(16, int(h * s) // 16 * 16))
    img = img.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    arr = np.asarray(img).astype("float32") / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    x = (x - 0.5) / 0.5

    from backend import args as backend_args

    saved = list(backend_args.dynamic_args.ref_latents)
    try:
        backend_args.dynamic_args.ref_latents.clear()
        latent = model.encode_first_stage(x.to(shared.device))
    finally:
        backend_args.dynamic_args.ref_latents = saved
    return latent.detach()


def _rope_positions(h_tokens, w_tokens, target_tokens, pose):
    """按 token 网格返回 (h 位置, w 位置)。pose=True 拉伸铺满画布，否则居中偏移。"""
    th, tw = target_tokens
    if pose:
        h = (torch.arange(h_tokens, dtype=torch.float32) + 0.5) * (th / h_tokens) - 0.5
        w = (torch.arange(w_tokens, dtype=torch.float32) + 0.5) * (tw / w_tokens) - 0.5
    else:
        h = torch.arange(h_tokens, dtype=torch.float32) + (th // 2 - h_tokens // 2)
        w = torch.arange(w_tokens, dtype=torch.float32) + (tw // 2 - w_tokens // 2)
    return h, w


def _make_rope(pe, h_pos, w_pos, frame, device):
    """按 Forge 的 (t h w) d 2 2 布局生成 RoPE，位置与时间帧可自定义。"""
    h_theta = 10000.0 * pe.h_ntk_factor
    w_theta = 10000.0 * pe.w_ntk_factor
    t_theta = 10000.0 * pe.t_ntk_factor
    h_f = 1.0 / (h_theta ** pe.dim_spatial_range.to(dtype=torch.float16, device=device))
    w_f = 1.0 / (w_theta ** pe.dim_spatial_range.to(dtype=torch.float16, device=device))
    t_f = 1.0 / (t_theta ** pe.dim_temporal_range.to(dtype=torch.float16, device=device))

    def _rot(freqs, pos):
        ang = torch.outer(pos.to(device=device, dtype=torch.float32), freqs)
        return torch.stack([torch.cos(ang), -torch.sin(ang), torch.sin(ang), torch.cos(ang)], dim=-1)

    H, W = int(h_pos.shape[0]), int(w_pos.shape[0])
    hb = _rot(h_f, h_pos).unsqueeze(0).unsqueeze(2)
    wb = _rot(w_f, w_pos).unsqueeze(0).unsqueeze(1)
    tb = _rot(t_f, torch.tensor([float(frame)], dtype=torch.float32)).unsqueeze(1).unsqueeze(1)

    em = torch.cat(
        [
            tb.expand(1, H, W, -1, -1),
            hb.expand(1, H, W, -1, -1),
            wb.expand(1, H, W, -1, -1),
        ],
        dim=-2,
    )
    return em.reshape(H * W, -1, 2, 2).float()


@contextlib.contextmanager
def _patched_rope(net, h_pos, w_pos, frame, device):
    pe = net.pos_embedder
    rope = _make_rope(pe, h_pos, w_pos, frame, device)
    original = pe.forward

    def fake(x, device=None):
        return rope

    pe.forward = fake
    try:
        yield rope
    finally:
        pe.forward = original


@torch.inference_mode()
def build_ref_kv(net, latent, empty_ctx, target_tokens, *, pose=False):
    """跑一遍参考图，抓每块 self_attn 的 (k, v)。参考图保持原尺寸，靠 RoPE 定位。"""
    from backend import args as backend_args

    if latent.ndim == 4:
        latent = latent.unsqueeze(2)

    try:
        net_dtype = next(net.parameters()).dtype
        if latent.dtype != net_dtype:
            latent = latent.to(dtype=net_dtype)
    except StopIteration:
        pass

    if empty_ctx is None:
        raise ValueError("adapter 里没有 anima_role_ref_kv.empty_context（v3.x 才有）")
    ctx = empty_ctx
    if ctx.ndim == 2:
        ctx = ctx.unsqueeze(0)
    ctx = ctx.to(latent.device, latent.dtype)

    h_tokens = latent.shape[-2] // 2
    w_tokens = latent.shape[-1] // 2
    h_pos, w_pos = _rope_positions(h_tokens, w_tokens, target_tokens, pose)
    frame = 20.0 if pose else 10.0
    log(f"{'姿势' if pose else '角色'}参考：latent {tuple(latent.shape)}，token {h_tokens}x{w_tokens}，frame {frame}")

    saved = list(backend_args.dynamic_args.ref_latents)
    saved_capture = STATE.get("capture")
    try:
        backend_args.dynamic_args.ref_latents.clear()
        STATE["capture"] = {}
        t = torch.zeros((latent.shape[0],), device=latent.device, dtype=latent.dtype)

        from backend import memory_management
        patcher = shared.sd_model.forge_objects.unet
        try:
            memory_management.load_model_gpu(patcher)
        except Exception as exc:
            log(f"load_model_gpu 失败（继续尝试）：{exc}")

        with _patched_rope(net, h_pos, w_pos, frame, latent.device):
            net(latent, t, ctx)
        capture = STATE["capture"]
    finally:
        STATE["capture"] = saved_capture
        backend_args.dynamic_args.ref_latents = saved

    if not capture:
        raise RuntimeError("参考前向没有抓到 k/v（补丁未生效？）")
    return [capture[i] for i in range(len(net.blocks))]


# ----------------------------------------------------------------------------
# Script
# ----------------------------------------------------------------------------


def _coerce_image(value):
    if value is None:
        return None
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict) and "path" in value:
        value = value["path"]
    if isinstance(value, str):
        if os.path.isfile(value):
            return Image.open(value).convert("RGB")
        if value.startswith("data:image"):
            import base64
            import io
            return Image.open(io.BytesIO(base64.b64decode(value.split(",", 1)[-1]))).convert("RGB")
    return value


def _summary_text():
    sel = arkv_gallery.STATE.get("selected") or {}
    parts = []
    for slot, label in (("role", "人像"), ("pose", "姿势"), ("costume", "服装")):
        item = sel.get(slot) or {}
        if item.get("name"):
            is_depth = item.get("selected_view") == "depth" or (
                slot == "pose" and STATE.get("pose_view") == "depth"
            )
            tag = "（深度）" if is_depth else ""
            parts.append(f"{label}：{item['name']}{tag}")
    return " ／ ".join(parts) if parts else "未选择图库素材"


def _slot_image(slot):
    path = arkv_gallery.selected_image_path(slot)
    if not path:
        return None
    try:
        return Image.open(path).convert("RGB")
    except Exception as exc:
        log(f"读取槽位图 {slot} 失败：{exc}")
        return None


def _apply_image_slot(slot):
    img = _slot_image(slot)
    if img is None:
        return gr.update(), gr.update(value="该槽位还没有从图库选中素材")
    msg = _summary_text()
    w, h = img.size
    if min(w, h) < 512:
        msg = f"⚠ 素材仅 {w}×{h}，参考面积过小，姿势很可能不跟随（请改用原图）｜{msg}"
    return gr.update(value=img), gr.update(value=msg)


def _apply_role():
    # 标记这次是图库回填：随后触发的 change 事件据此跳过 STATE 清理，
    # 避免刚选中的图库记录被本地换图逻辑误清掉。
    STATE["_role_applying"] = True
    _reset_role_face_cache()
    return _apply_image_slot("role")


def _on_slot_changed(slot, applying_key, value):
    """本地拖入/粘贴新图时，丢掉旧的图库选中记录。

    运行时槽位只认控件值、不从 gallery STATE 兜底捡图；这里清理记录只是
    为了配方摘要标签不残留旧素材名。图库回填由 apply 侧打标记跳过。
    """
    if not STATE.get(applying_key, False) and _coerce_image(value) is not None:
        arkv_gallery.clear_slot(slot)
    STATE[applying_key] = False
    return gr.update(value=_summary_text())


def _on_role_changed(value):
    # 本地换了新图：丢掉上一张提取出的原图/裁脸/抠脸，避免旧图残留
    if not STATE.get("_role_applying", False) and _coerce_image(value) is not None:
        _reset_role_face_cache()
    return _on_slot_changed("role", "_role_applying", value)


def _face_model_dirs():
    return [os.path.join(paths.models_path, "adetailer"), os.path.join(paths.models_path, "ultralytics")]


def _list_ad_models():
    """枚举 AD/ultralytics 目录下全部 .pt，返回 [(相对路径标签, 绝对路径)]。"""
    out = []
    for root in _face_model_dirs():
        if not os.path.isdir(root):
            continue
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if not fn.lower().endswith(".pt"):
                    continue
                abs_p = os.path.join(dp, fn)
                rel = os.path.relpath(abs_p, paths.models_path).replace(os.sep, "/")
                out.append((rel, abs_p))
    out.sort(key=lambda x: x[0])
    return out


def _resolve_face_bbox_model():
    """扫描本地 models 目录，找 YOLO 人脸框模型（yolov8m > s > n > v9c）。"""
    bad = ("nipple", "pussy", "anus", "pubic", "cameltoe", "eye", "lips", "mouth", "hand")
    scored = []
    for root in _face_model_dirs():
        if not os.path.isdir(root):
            continue
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if not fn.lower().endswith(".pt"):
                    continue
                stem = fn.lower()
                if "face" not in stem or any(b in stem for b in bad):
                    continue
                if "seg" in os.path.basename(dp).lower() or "seg" in stem:
                    continue
                rank = 0 if "yolov8m" in stem else 1 if "yolov8s" in stem else 2 if "yolov8n" in stem else 3
                scored.append((rank, os.path.join(dp, fn)))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0])
    return scored[0][1]


def _segm_models(keyword):
    """找分割模型：segm 目录或文件名含 seg，且文件名含关键字。"""
    hits = []
    for root in _face_model_dirs():
        if not os.path.isdir(root):
            continue
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if not fn.lower().endswith(".pt"):
                    continue
                stem = fn.lower()
                if keyword in stem and ("seg" in os.path.basename(dp).lower() or "seg" in stem):
                    hits.append(os.path.join(dp, fn))
    return hits


def _resolve_face_segm_model():
    hits = _segm_models("face")
    return hits[0] if hits else None


def _resolve_headhair_model():
    hits = _segm_models("head") + _segm_models("hair")
    return hits[0] if hits else None


def _resolve_person_model():
    hits = _segm_models("person")
    return hits[0] if hits else None


def _ad_yolo_predict(model_path, image, confidence=0.3):
    """插件自带 YOLO 推理（不依赖 ADetailer 扩展）。"""
    return face_detect.detect(model_path, image, confidence=confidence, device="")


def _crop_margin(img, bbox, mx=0.25, my=0.30):
    W, H = img.size
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    px, py = int(bw * mx), int(bh * my)
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(W, x2 + px), min(H, y2 + py)
    return img.crop((x1, y1, x2, y2)), (x1, y1, x2, y2)


def _reset_role_face_cache():
    for k in ("role_orig", "role_bbox", "role_face", "role_headhair", "role_person"):
        STATE[k] = None
    STATE["role_view"] = 0


def _extract_role_bbox(ref_image, face_model=""):
    """检测人脸框 → 矩形裁脸（不跑分割抠脸）。"""
    img = _coerce_image(ref_image)
    if img is None:
        return gr.update(), gr.update(value="人像槽还没有图，先放一张参考图")

    if face_model and os.path.isfile(face_model):
        bbox_model = face_model
    else:
        bbox_model = _resolve_face_bbox_model()
    if not bbox_model:
        return gr.update(), gr.update(value="未找到 YOLO 人脸模型（models/adetailer 下放 face_yolov8*.pt）")
    try:
        pred = _ad_yolo_predict(bbox_model, img, 0.3)
    except Exception as exc:
        log(f"人脸检测失败：{exc}")
        return gr.update(), gr.update(value=f"人脸检测失败：{exc}")
    if not pred.bboxes:
        return gr.update(), gr.update(value="未检测到正脸，换一张面部清晰的参考图")

    bbox_crop, _ = _crop_margin(img, pred.bboxes[0])
    STATE["role_orig"] = img
    STATE["role_bbox"] = bbox_crop
    # 换新图重裁，旧的分割结果全部作废
    STATE["role_face"] = None
    STATE["role_headhair"] = None
    STATE["role_person"] = None
    STATE["role_view"] = 1
    STATE["_role_applying"] = True
    return gr.update(value=bbox_crop), gr.update(value="已出矩形裁脸；再用下面的分割按钮出对应抠图")


def _composite_cutout(src, sp):
    cut, (sx1, sy1, sx2, sy2) = _crop_margin(src, sp.bboxes[0])
    mask = sp.masks[0].convert("L").crop((sx1, sy1, sx2, sy2))
    bg = Image.new("RGB", cut.size, (255, 255, 255))
    return Image.composite(cut, bg, mask)


def _segm_cutout(ref_image, model, resolver, store_key, label):
    """通用分割抠图：源图取原图，按所选/自动模型出白底抠图并切到该视图。"""
    src = STATE.get("role_orig") or _coerce_image(ref_image)
    if src is None:
        return gr.update(), gr.update(value="人像槽还没有图，先放一张参考图")

    segm_path = model if (model and os.path.isfile(model)) else resolver()
    if not segm_path:
        return gr.update(), gr.update(value=f"未找到{label}模型，在下拉里手动选一个对应 .pt")
    try:
        sp = _ad_yolo_predict(segm_path, src, 0.3)
    except Exception as exc:
        log(f"{label}失败：{exc}")
        return gr.update(), gr.update(value=f"{label}失败：{exc}")
    if not (sp.masks and sp.bboxes):
        return gr.update(), gr.update(value="该模型没出掩码，换对应分割模型试试")

    cut = _composite_cutout(src, sp)
    STATE["role_orig"] = src
    STATE[store_key] = cut
    labels = [k for k, _ in _role_views()]
    STATE["role_view"] = labels.index(label) if label in labels else len(labels) - 1
    STATE["_role_applying"] = True
    return gr.update(value=cut), gr.update(value=f"已生成{label}，点「切换」循环查看")


def _extract_role_face_seg(ref_image, model=""):
    return _segm_cutout(ref_image, model, _resolve_face_segm_model, "role_face", "仅脸")


def _extract_role_headhair(ref_image, model=""):
    return _segm_cutout(ref_image, model, _resolve_headhair_model, "role_headhair", "头发")


def _extract_role_person(ref_image, model=""):
    return _segm_cutout(ref_image, model, _resolve_person_model, "role_person", "全身")


def _role_views():
    views = [("原图", STATE.get("role_orig"))]
    if STATE.get("role_bbox") is not None:
        views.append(("矩形脸", STATE["role_bbox"]))
    if STATE.get("role_face") is not None:
        views.append(("仅脸", STATE["role_face"]))
    if STATE.get("role_headhair") is not None:
        views.append(("头发", STATE["role_headhair"]))
    if STATE.get("role_person") is not None:
        views.append(("全身", STATE["role_person"]))
    return [(k, v) for k, v in views if v is not None]


def _toggle_role_image():
    """在 原图 / 矩形脸 / 仅脸 / 头发 / 全身 之间循环；KV 用当前槽位显示的那张。"""
    views = _role_views()
    if len(views) <= 1:
        return gr.update(), gr.update(value="还没提取人脸，先点上面的按钮")
    nxt = (STATE.get("role_view", 0) + 1) % len(views)
    STATE["role_view"] = nxt
    label, img = views[nxt]
    STATE["_role_applying"] = True
    return gr.update(value=img), gr.update(value=f"当前显示：{label}")


_DEPTH_LABEL_OFF = "🔄 切深度图"
_DEPTH_LABEL_ON = "🔄 回原图"


def _reset_pose_depth():
    """槽位换图/清空时丢掉深度缓存，按钮回默认态。"""
    STATE["pose_orig"] = None
    STATE["pose_depth"] = None
    STATE["pose_view"] = "orig"
    STATE["pose_depth_sig"] = None


def _img_sig(img):
    """64×64 灰度指纹：判断槽里这张图是不是当初那张深度图。"""
    if img is None:
        return None
    try:
        small = img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        return hashlib.sha1(small.tobytes()).hexdigest()
    except Exception:
        return None


def _pose_depth_stale(img):
    """深度态是否已经作废：槽里显示的图不是当初切出来的那张深度图。"""
    if STATE.get("pose_view") != "depth":
        return False
    sig = STATE.get("pose_depth_sig")
    if not sig:
        return True
    return _img_sig(img) != sig


def _pose_depth_btn():
    label = _DEPTH_LABEL_ON if STATE.get("pose_view") == "depth" else _DEPTH_LABEL_OFF
    return gr.update(value=label)


def _apply_pose():
    STATE["_pose_applying"] = True
    _reset_pose_depth()
    img, msg = _apply_image_slot("pose")
    # 图库选的是深度视图：槽里已经是深度图，原图从素材 full 拿，按钮直接显示「回原图」
    item = (arkv_gallery.STATE.get("selected") or {}).get("pose") or {}
    if item.get("selected_view") == "depth":
        full = arkv_gallery.abs_path(item.get("full") or item.get("thumb"))
        if full and os.path.isfile(full):
            try:
                STATE["pose_orig"] = Image.open(full).convert("RGB")
                STATE["pose_depth"] = _slot_image("pose")
                STATE["pose_depth_sig"] = _img_sig(STATE["pose_depth"])
                STATE["pose_view"] = "depth"
            except Exception as exc:
                log(f"图库深度视图回填失败：{exc}")
    return img, msg, _pose_depth_btn()


def _toggle_pose_depth(value, keep_bg):
    """姿势槽 原图 ↔ 深度图；槽里显示哪张，KV 就喂哪张。"""
    img = _coerce_image(value)
    if img is None:
        return gr.update(), gr.update(), gr.update(value="姿势槽是空的，先放一张图")

    if STATE.get("pose_view") == "depth":
        orig = STATE.get("pose_orig")
        if orig is None:
            return gr.update(), gr.update(), gr.update(value="原图没留住，重新放一次图再切")
        STATE["pose_view"] = "orig"
        STATE["pose_depth_sig"] = None
        STATE["_pose_applying"] = True
        return gr.update(value=orig), gr.update(value=_DEPTH_LABEL_OFF), gr.update(
            value="已切回原图（KV 用原图）"
        )

    item = (arkv_gallery.STATE.get("selected") or {}).get("pose") or {}
    depth_img = None
    note = ""
    from_gallery = False

    # 图库素材自带 depth → 直接读，不跑模型
    rel = item.get("full_depth")
    if rel:
        path = arkv_gallery.abs_path(rel)
        if path and os.path.isfile(path):
            try:
                depth_img = Image.open(path).convert("RGB")
                note = "图库自带深度图"
                from_gallery = True
            except Exception as exc:
                log(f"读图库深度图失败：{exc}")

    if depth_img is None:
        try:
            depth_img, note = arkv_depth.estimate(img, keep_bg=bool(keep_bg))
        except Exception as exc:
            traceback.print_exc()
            return gr.update(), gr.update(), gr.update(value=f"❌ 深度图生成失败：{exc}")

    STATE["pose_orig"] = img
    STATE["pose_depth"] = depth_img
    STATE["pose_depth_sig"] = _img_sig(depth_img)
    STATE["pose_view"] = "depth"
    STATE["_pose_applying"] = True
    src = "（图库素材自带，没跑模型）" if from_gallery else f"（{note}）"
    return gr.update(value=depth_img), gr.update(value=_DEPTH_LABEL_ON), gr.update(
        value=f"已切到深度图{src}｜KV 用这张，再点一次回原图"
    )


def _on_pose_changed(value):
    img = _coerce_image(value)
    if img is not None:
        # 3D 回填 / 手动换图都可能不走 _pose_applying 标记，用指纹判定深度态是否作废
        if _pose_depth_stale(img) or not STATE.get("_pose_applying", False):
            if STATE.get("pose_view") == "depth":
                log("姿势槽换了新图，深度态作废，按钮回默认")
            _reset_pose_depth()
    return _on_slot_changed("pose", "_pose_applying", value), _pose_depth_btn()


def _apply_costume():
    item = arkv_gallery.STATE.get("selected", {}).get("costume") or {}
    keyword = (item.get("prompt") or item.get("name") or "").strip()
    if not keyword:
        return gr.update(), gr.update(value="服装槽还没有从图库选中素材")
    return gr.update(value=keyword), gr.update(value=_summary_text())


def _clear_slot(slot):
    """清空槽位时同步丢掉图库选中记录，保持摘要标签与控件一致。

    运行时槽位只认控件值，不再从 gallery STATE 兜底捡图；这里清理记录
    只是为了配方摘要里不残留旧素材名。
    """
    sel = arkv_gallery.STATE.get("selected")
    if isinstance(sel, dict) and slot in sel:
        sel.pop(slot, None)
        log(f"槽位 {slot} 已清空（图库选中记录一并移除）")
    return gr.update(value=_summary_text())


def _clear_role():
    return _clear_slot("role")


def _clear_pose():
    _reset_pose_depth()
    return _clear_slot("pose"), _pose_depth_btn()


def _costume_changed(text):
    """服装槽删空即视为关闭该槽，避免旧关键词一直粘在提示词里。"""
    if not (text or "").strip():
        return _clear_slot("costume")
    return gr.update(value=_summary_text())


_TUNING_TIP = """
<style>
.arkv-tip{font-size:12px;line-height:1.7;padding:8px 12px;border-radius:8px;
  background:rgba(120,170,255,.08);border:1px solid rgba(120,170,255,.28);
  color:#cfd6e4;margin:2px 0 6px}
.arkv-tip b{color:#8fc2ff}
.arkv-tip code{background:rgba(255,255,255,.10);padding:0 4px;border-radius:4px}
.arkv-slot .image-container,
.arkv-slot .image-frame{background:#0d1015}
.arkv-slot img,
.arkv-slot .image-container img,
.arkv-slot [data-testid="image"] img{
  object-fit:contain !important;
  object-position:center !important;
  background:#0d1015;
}
</style>
<div class="arkv-tip">
<b>三槽位可任意组合</b>（点槽位右上角 × 或删空文本框即关闭该槽）<br>
· 人像 → 角色流 KV（frame 10）；姿势 → 姿势流 KV（frame 20）；服装 → 只进提示词，不进 KV<br>
· 只放哪一槽都行：只放人像＝定长相；只放姿势＝定动作、外观交给提示词；只放服装＝只换衣服<br>
· 服装/画风属于提示词层，两个图槽都空时它们照样生效，只是不注入 KV<br><br>
<b>默认值已实测定档：参考强度 1.0 · MP 0.5625</b><br>
· 只放姿势时，姿势图建议用<code>深度图</code>或<code>素体白模</code>，写实照片会把材质一起带进来<br>
· 姿势不跟随 → 先加<code>参考强度</code>：0.6 基本失效，1.0 起效，超过 1.2 只增加失真、不再增强跟随<br>
· 不要把 MP 当强度用：MP 到 1.0 时参考图占满画布，主体被挤出构图，解剖崩坏概率明显上升<br>
· 俯卧双腿上抬这类极端姿势本身会崩，属模型泛化上限，调参解决不了
</div>
"""


class Script(scripts.Script):
    def title(self):
        return "Anima 参考三槽 (Ref Slots)"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        adapters = list_adapters()
        # gradio 的浮动标签默认压在图片左上角（深色胶囊挡住头部），
        # 这里把标签行让出 26px，图片整体下移，标题不再遮住画面上半部分。
        gr.HTML(
            "<style>"
            ".arkv-hidden{display:none !important}"
            ".arkv-slot > label.float{background:transparent !important;white-space:nowrap}"
            ".arkv-slot .upload-container{margin-top:26px !important;height:calc(100% - 66px) !important}"
            ".arkv-slot .image-frame{height:100% !important}"
            ".arkv-mini-btn{flex:0 0 44px !important;min-width:44px !important;padding:0 10px !important}"
            "</style>"
        )
        with gr.Accordion("Anima 参考三槽（人像 / 姿势 / 服装 · 任意组合）", open=True):
            enabled = gr.Checkbox(
                False,
                label="启用插件（三个槽位可任意单独或组合使用；关闭时完全不改提示词）",
            )
            with gr.Row():
                with gr.Column(min_width=180):
                    ref_image = gr.Image(type="pil", label="① 人像槽（角色流）", height=306,
                                         interactive=True, elem_classes=["arkv-slot"],
                                         elem_id="arkv_role_image")
                    role_btn = gr.Button("🎨 从图库选人像")
                    # 纯前端：把槽里图片的宽高比推到上面的「宽度/高度」控件（面积不变）
                    role_fit = gr.Button("📐 按参考图比例", elem_id="arkv_fit_role")
                    ad_choices = [("自动（按规则选对应模型）", "")] + _list_ad_models()
                    # 视图切换：无模型，放最前，图标短按钮
                    with gr.Row():
                        face_toggle = gr.Button("🔄", min_width=44, elem_classes=["arkv-mini-btn"])
                    with gr.Row():
                        face_btn = gr.Button("🔍", min_width=44, elem_classes=["arkv-mini-btn"])
                        face_model = gr.Dropdown(choices=ad_choices, value="",
                                                 label="框模型（人脸检测，如 face_yolov8m.pt）",
                                                 interactive=True)
                    with gr.Row():
                        face_seg_btn = gr.Button("✂️", min_width=44, elem_classes=["arkv-mini-btn"])
                        face_seg_model = gr.Dropdown(choices=ad_choices, value="",
                                                      label="脸部分割（仅脸，*_face_seg.pt）",
                                                      interactive=True)
                    with gr.Row():
                        head_btn = gr.Button("💇", min_width=44, elem_classes=["arkv-mini-btn"])
                        head_model = gr.Dropdown(choices=ad_choices, value="",
                                                  label="头+发分割（HeadHair 类，整头+发型）",
                                                  interactive=True)
                    with gr.Row():
                        person_btn = gr.Button("🧍", min_width=44, elem_classes=["arkv-mini-btn"])
                        person_model = gr.Dropdown(choices=ad_choices, value="",
                                                    label="人物分割（全身，person_*-seg.pt）",
                                                    interactive=True)
                    gr.HTML(
                        "<div style='font-size:11px;opacity:.72;line-height:1.5;margin-top:2px'>"
                        "模型存放：框/分割 .pt 放到 <code>models/adetailer</code> 或 <code>models/ultralytics</code>；"
                        "本插件不依赖 ADetailer 扩展，留「自动」按规则找对应模型。"
                        "</div>"
                    )
                with gr.Column(min_width=180):
                    pose_image = gr.Image(type="pil", label="② 姿势槽（姿势流 · 可切深度图）", height=306,
                                          interactive=True, elem_classes=["arkv-slot"],
                                          elem_id="arkv_pose_image")
                    with gr.Row():
                        pose_btn = gr.Button("🎨 从图库选姿势", scale=1)
                        pose3d_btn = gr.Button("🧍 3D 摆姿势", scale=1)
                    pose_fit = gr.Button("📐 按参考图比例", elem_id="arkv_fit_pose")
                    # 深度切换：槽里显示哪张，KV 就喂哪张（图库素材自带 depth 时直接读，不跑模型）
                    depth_btn = gr.Button(_DEPTH_LABEL_OFF, elem_id="arkv_pose_depth_btn")
                    depth_bg = gr.Checkbox(
                        value=False,
                        label="深度连背景一起算（默认只算人物、背景压黑）",
                        elem_id="arkv_depth_bg",
                    )
                    # 开关：姿势槽换图时自动把图送进 Pose Studio 摆姿势（关掉就只留手动按钮）
                    pose3d_auto = gr.Checkbox(
                        value=True,
                        label="外部图片自动送进 3D 摆姿势",
                        elem_id="arkv_pose_auto3d",
                    )
                    # 前端往这里塞提示条：姿势槽里是外部图时，问一句要不要改用白模
                    gr.HTML("", elem_id="arkv_pose_hint")
                # 换参考图时自动把宽度/高度改成参考图比例（面积不变）；默认手动点按钮
            fit_auto = gr.Checkbox(
                value=False,
                label="换参考图时自动同步宽度/高度比例（面积不变）",
                elem_id="arkv_fit_auto",
            )
            with gr.Row():
                costume_text = gr.Textbox(
                    label="③ 服装槽（英文关键词 → 进提示词，不进 KV）",
                    lines=2,
                    placeholder="从图库选服装会自动填英文关键词，也可以手写",
                    scale=4,
                )
                costume_btn = gr.Button("🎨 从图库选服装", scale=1)
            style = gr.Dropdown(
                choices=arkv_recipe.STYLE_NAMES,
                value=arkv_recipe.DEFAULT_STYLE,
                label="画风预设（12 种，对齐 studio）",
            )
            gr.HTML(_TUNING_TIP)
            with gr.Row():
                adapter = gr.Dropdown(choices=adapters, value=adapters[0] if adapters else None,
                                      label="Adapter（models/Lora）")
                strength = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="参考强度",
                                     info="0.6 失效 · 1.0 起效 · >1.2 只增失真不加跟随")
                megapixels = gr.Slider(0.1, 2.0, value=1.0, step=0.01, label="参考图面积上限（MP）",
                                       info="低于出图面积会被缩小丢细节；默认由设置里的「参考图不缩小」自动跟随出图")
            recipe_text = gr.Textbox(label="配方摘要", interactive=False, lines=1)
            status = gr.Textbox(label="状态", interactive=False, lines=2)

            apply_role = gr.Button("apply", elem_id="arkv_apply_role", elem_classes=["arkv-hidden"])
            apply_pose = gr.Button("apply", elem_id="arkv_apply_pose", elem_classes=["arkv-hidden"])
            apply_costume = gr.Button("apply", elem_id="arkv_apply_costume", elem_classes=["arkv-hidden"])

        role_btn.click(None, [], [], js="() => { window.arkvOpenGallery('role'); }")
        pose_btn.click(None, [], [], js="() => { window.arkvOpenGallery('pose'); }")
        pose3d_btn.click(None, [], [], js=(
            "() => { if (window.arkvOpenPoseStudio) { window.arkvOpenPoseStudio(); }"
            " else { alert('Pose Studio 还没加载，刷新页面再试'); } }"
        ))
        costume_btn.click(None, [], [], js="() => { window.arkvOpenGallery('costume'); }")

        apply_role.click(_apply_role, [], [ref_image, recipe_text])
        apply_pose.click(_apply_pose, [], [pose_image, recipe_text, depth_btn])
        apply_costume.click(_apply_costume, [], [costume_text, recipe_text])
        depth_btn.click(_toggle_pose_depth, [pose_image, depth_bg], [pose_image, depth_btn, status])
        face_btn.click(_extract_role_bbox, [ref_image, face_model], [ref_image, recipe_text])
        face_seg_btn.click(_extract_role_face_seg, [ref_image, face_seg_model], [ref_image, recipe_text])
        head_btn.click(_extract_role_headhair, [ref_image, head_model], [ref_image, recipe_text])
        person_btn.click(_extract_role_person, [ref_image, person_model], [ref_image, recipe_text])
        face_toggle.click(_toggle_role_image, [], [ref_image, recipe_text])

        # 三槽可任意单独/组合使用：清空即关闭该槽，不让之前的选中粘住
        try:
            ref_image.clear(_clear_role, [], [recipe_text])
            pose_image.clear(_clear_pose, [], [recipe_text, depth_btn])
            ref_image.change(_on_role_changed, [], [recipe_text])
            pose_image.change(_on_pose_changed, [], [recipe_text, depth_btn])
            log("已绑定 人像/姿势 槽的清除与换图事件")
        except Exception as exc:
            log(f"绑定 Image 事件失败（不影响生成）：{exc}")
        try:
            costume_text.change(_costume_changed, [costume_text], [recipe_text])
        except Exception as exc:
            log(f"绑定 服装槽 change 失败：{exc}")

        return [enabled, ref_image, pose_image, adapter, strength, megapixels, status,
                style, costume_text, recipe_text]

    def process(self, p, enabled, ref_image, pose_image, adapter, strength, megapixels, status,
                style, costume_text, recipe_text):
        log(f"process 开始 enabled={enabled} 遗留hooks={len(STATE.get('hooks') or [])} 遗留ref_kv={STATE.get('ref_kv') is not None or STATE.get('ref_kv_map') is not None}")
        STATE.update(enabled=False, ref_kv=None, ref_kv_map=None, seen_seq=None,
                     nan_logged=False, message="", kv_bad=None)
        net = get_anima_net()
        if net is not None:
            restore_lora(net)

        # 关闭时完全不碰提示词：不改正向/反向，不写 extra_params
        if not enabled:
            return None

        selected = dict(arkv_gallery.STATE.get("selected") or {})
        # 槽位只认控件值：有图就往下走，没图就是空，不从图库旧记录兜底
        try:
            ref_image = _coerce_image(ref_image)
            pose_image = _coerce_image(pose_image)
        except Exception as exc:
            log(f"读取槽位图失败（继续）：{exc}")
            ref_image = _coerce_image(ref_image)
            pose_image = _coerce_image(pose_image)

        positive, negative, summary = arkv_recipe.build_recipe(
            p.prompt, p.negative_prompt, style, selected, costume_text or "",
            pose_image=pose_image,
            auto_framing=bool(getattr(shared.opts, "arkv_auto_framing", True)),
        )
        # Forge 在 process 之前就生成了 all_prompts，只改 p.prompt 不生效，必须同步改批次提示词
        p.prompt = positive
        p.negative_prompt = negative
        if getattr(p, "all_prompts", None):
            p.all_prompts = [positive] * len(p.all_prompts)
        if getattr(p, "all_negative_prompts", None):
            p.all_negative_prompts = [negative] * len(p.all_negative_prompts)
        p.extra_generation_params["Anima Recipe"] = summary
        log(f"配方：{summary}")
        log(f"提示词：{positive[:220]}")

        with _script_error_catch("process"):
            _run_core(p, net, ref_image, pose_image, adapter, strength, megapixels)

    def postprocess(self, p, processed, enabled, ref_image, pose_image, adapter, strength, megapixels,
                    status, style, costume_text, recipe_text):
        log(f"postprocess 清理，移除 hooks={len(STATE.get('hooks') or [])}")
        bad = STATE.get("kv_bad")
        _report_black_images(processed, bad)
        STATE.update(enabled=False, ref_kv=None, ref_kv_map=None, seen_seq=None, capture=None)
        net = get_anima_net()
        if net is not None:
            restore_lora(net)


def _report_black_images(processed, kv_bad=None):
    """出图全黑时把原因写进日志，别让"黑图"变成无头案。

    实测：黑图不是白模/参考图造成的（同一张白模 12 组对照全部正常），
    而是采样中途 KV 注入把显存顶到 fp16 溢出 → 注意力全 NaN → 整张 0。
    这类故障是随机的，只靠"事前检查 KV"抓不全，所以生成后再验一次。
    """
    images = getattr(processed, "images", None) or []
    black = 0
    for im in images:
        try:
            arr = np.asarray(im.convert("RGB"))
            if int(arr.max()) <= 4:
                black += 1
        except Exception:
            continue
    if not black:
        return
    why = "姿势/人像 KV 注入把显存顶到临界（fp16 NaN）" if kv_bad is None else f"KV 数值异常（{kv_bad} 路）"
    log(f"本次 {black}/{len(images)} 张出图全黑：{why}，{_vram_note()}。"
        f"建议：降出图分辨率、减少同时挂的 LoRA、关掉多余的 3D/Forge 进程后重试")
    STATE["message"] = "本次出图全黑（显存临界 NaN），详见 arkv/cache/arkv.log"


@contextlib.contextmanager
def _script_error_catch(stage):
    try:
        yield
    except Exception as exc:
        log(f"[{stage}] {traceback.format_exc()}")
        STATE["message"] = f"{stage} 异常：{exc}"


def _pose_block_depth(total):
    """姿势流注入到第几块为止。DiT 浅层管几何、深层管语义纹理，截断可削掉发型/发色。"""
    try:
        value = int(getattr(shared.opts, "arkv_pose_block_depth", 28))
    except Exception:
        value = 28
    if total <= 0:
        return 0
    return max(1, min(value, total))


def _merge_ref_kv(role_kv, pose_kv, pose_depth):
    """按 block 合并两路参考；长度取两者较大值，某层两路都没有时为 None（该层不注入）。"""
    n = max(len(role_kv or []), len(pose_kv or []))
    merged = []
    for i in range(n):
        ks, vs = [], []
        if role_kv is not None and i < len(role_kv):
            rk, rv = role_kv[i]
            ks.append(rk)
            vs.append(rv)
        if pose_kv is not None and i < pose_depth:
            pk, pv = pose_kv[i]
            ks.append(pk)
            vs.append(pv)
        if not ks:
            merged.append(None)
        elif len(ks) == 1:
            merged.append((ks[0], vs[0]))
        else:
            merged.append((torch.cat(ks, dim=1), torch.cat(vs, dim=1)))
    return merged


def _kv_sanitize(kv, limit=6000.0):
    """把参考 KV 里的 NaN/Inf 就地修掉，并把幅值夹到有限范围。

    参考前向是在「显存刚好够用」时跑的：一旦 fp16 累加溢出，捕获到的 k/v 会出现
    NaN/Inf，注意力全 NaN → 出图纯黑。之前只能整路丢掉（表现为"姿势槽不起作用"
    或干脆黑图），这里先做一次 nan_to_num + clamp，把"丢整路"降级成"修数值"。
    返回 (修好的 kv, 修过的张量数)。
    """
    if kv is None:
        return kv, 0
    fixed = 0
    out = []
    for item in kv:
        if item is None:
            out.append(None)
            continue
        k, v = item
        pair = []
        for t in (k, v):
            if t is None:
                pair.append(None)
                continue
            if not torch.isfinite(t).all():
                fixed += 1
                t = torch.nan_to_num(t.detach().float(), nan=0.0,
                                     posinf=limit, neginf=-limit)
                t = t.clamp(-limit, limit)
            pair.append(t)
        out.append((pair[0], pair[1]))
    return out, fixed


def _kv_bad_block(kv):
    """参考 KV 里出现 NaN/Inf 时返回第一个出问题的 block 号，否则 None。

    参考前向是在「显存刚好够用」时跑的，一旦被别的进程挤爆（Forge 多开、
    3D 服务、别的扩展），捕获到的 k/v 会变成 NaN：注意力全是 NaN → 出图纯黑。
    这里先验一遍，把静默黑图变成可见的排查信息。
    """
    if kv is None:
        return None
    for i, item in enumerate(kv):
        if item is None:
            continue
        for t in item:
            if t is not None and not torch.isfinite(t).all():
                return i
    return None


def _vram_note():
    try:
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return f"显存 {free / 1024 ** 3:.1f}/{total / 1024 ** 3:.1f} GB"
    except Exception:
        pass
    return "显存信息不可用"


def _build_kv_checked(label, net, latent, empty, target_tokens, *, pose):
    """构建参考 KV；出现 NaN/Inf 先数值修复，修不好再清缓存重算，最后才放弃这一路。"""
    if latent is None:
        return None
    kv = build_ref_kv(net, latent, empty, target_tokens, pose=pose)
    kv, fixed = _kv_sanitize(kv)
    if fixed:
        log(f"{label}参考 KV 里有 {fixed} 个张量含 NaN/Inf，已按 nan_to_num+clamp 修好（{_vram_note()}）")
        if _kv_bad_block(kv) is None:
            return kv
    bad = _kv_bad_block(kv)
    if bad is None:
        return kv

    log(f"{label}参考 KV 出现 NaN/Inf（第 {bad} 块，{_vram_note()}），清缓存重算一次")
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    from backend import memory_management
    try:
        memory_management.load_model_gpu(shared.sd_model.forge_objects.unet)
    except Exception as exc:
        log(f"重算前重新加载模型失败（继续尝试）：{exc}")

    kv = build_ref_kv(net, latent, empty, target_tokens, pose=pose)
    kv, fixed = _kv_sanitize(kv)
    bad = _kv_bad_block(kv)
    if bad is None:
        log(f"{label}参考 KV 重算正常（修复 {fixed} 个张量，{_vram_note()}）")
        return kv

    STATE["kv_bad"] = label
    log(f"{label}参考 KV 仍是 NaN/Inf（第 {bad} 块，{_vram_note()}），本次跳过该路参考")
    return None


def _kv_peak(kv):
    """参考 KV 的最大绝对值：太大意味着注意力的 q·k 会在 fp16 下溢出成 NaN。"""
    peak = 0.0
    for item in kv or []:
        if item is None:
            continue
        for t in item:
            try:
                peak = max(peak, float(t.abs().max()))
            except Exception:
                pass
    return peak


def _watch_nan(p):
    """每步采样前瞄一眼 latent：出现 NaN/Inf 立刻记账，黑图才有据可查。"""
    if not STATE.get("enabled") or STATE.get("nan_logged"):
        return
    x = getattr(p, "x", None)
    if x is None:
        return
    try:
        if not torch.isfinite(x).all():
            STATE["nan_logged"] = True
            log("采样中 latent 出现 NaN/Inf（第 "
                f"{getattr(p, 'step', -1)} 步，网格 {tuple(x.shape[-2:])}，{_vram_note()}）")
    except Exception:
        pass


def _tokens_for(v):
    """给定像素边长，算 Anima 注意力实际用的 token 数。

    基础分辨率只按 8 对齐（界面滑条步长 8，如 840x1640）；Anima 的 PatchEmbed
    会把 latent 用 circular pad 补到 2 的倍数再切 2×2 patch
    （backend/utils.py pad_to_patch_size），所以 token 数是 ceil((v//8)/2)，
    不是 v//16。840x1640 → 53x103（5459 token）；用 // 会算成 52x102（5304），
    和注意力实际 seq 对不上，导致整遍采样「不匹配，本次不注入」。
    """
    lat = max(1, int(v) // 8)
    return max(1, (lat + 1) // 2)


def _target_grids(p):
    """本次要注入的 token 网格：(基础分辨率, 高清修复分辨率)。

    Forge 的高清修复是同一份 p 上的第二遍采样，token 网格比第一遍大；
    参考 K/V 是带 RoPE 位置烘焙出来的，第二遍必须按更大的网格重建，
    否则等于把参考图按基础分辨率的坐标塞进大画布。

    目标尺寸必须照抄 Forge 的 sRound（按 opts.res_step 对齐）和 Anima
    patch 的补齐规则（见 _tokens_for），否则 1344×1.5=2016 会被我们当成
    2016（实际 2048），或 840x1640 被算成 52x102（实际 53x103），网格对不上。
    """
    h = int(getattr(p, "height", 0) or 1024)
    w = int(getattr(p, "width", 0) or 1024)
    grids = [(_tokens_for(h), _tokens_for(w))]
    if getattr(p, "enable_hr", False):
        hx = int(getattr(p, "hr_upscale_to_x", 0) or 0)
        hy = int(getattr(p, "hr_upscale_to_y", 0) or 0)
        if not (hx and hy):
            step = int(getattr(shared.opts, "res_step", 8) or 8)

            def _round(v):
                return int(math.floor(v / step + 0.5) * step)

            scale = float(getattr(p, "hr_scale", 1.0) or 1.0)
            rx = int(getattr(p, "hr_resize_x", 0) or 0)
            ry = int(getattr(p, "hr_resize_y", 0) or 0)
            if rx or ry:
                hx = rx or _round(w * (ry / max(h, 1)))
                hy = ry or _round(h * (rx / max(w, 1)))
            else:
                hx, hy = _round(w * scale), _round(h * scale)
        g = (_tokens_for(hy), _tokens_for(hx))
        if g != grids[0]:
            grids.append(g)
            log(f"检测到高清修复：第二遍 {hx}x{hy} → 网格 {g[0]}x{g[1]}（额外重建一套参考 KV）")
    return grids


def _run_core(p, net, ref_image, pose_image, adapter, strength, megapixels):
    if net is None:
        STATE["message"] = "当前模型不是 Anima，跳过"
        log(STATE["message"])
        return
    if not adapter:
        STATE["message"] = "未选择 adapter"
        log(STATE["message"])
        return
    if ref_image is None and pose_image is None:
        # 两个图槽都空：KV 不注入，但服装/画风这类提示词层仍然生效
        STATE["message"] = "未注入 KV：两个图槽都为空，仅服装/画风走提示词"
        log(STATE["message"])
        return

    # 深度态兜底：槽里已经是别的图（3D 回填 / 手动换图但事件没到），按键状态作废
    if pose_image is not None and _pose_depth_stale(pose_image):
        log("出图前发现深度态已作废（槽里不是那张深度图），按当前图喂 KV")
        _reset_pose_depth()

    _patch_attention()
    bind_indices(net)

    adapter_path = os.path.join(paths.models_path, "Lora", adapter)
    if not os.path.isfile(adapter_path):
        STATE["message"] = f"找不到 adapter：{adapter_path}"
        log(STATE["message"])
        return

    log(f"读取 adapter：{os.path.basename(adapter_path)}")
    blocks, empty = load_adapter(adapter_path)
    problems = validate(net, blocks)
    if problems:
        STATE["message"] = "校验失败：" + "；".join(problems[:4])
        log(STATE["message"])
        return

    applied = apply_lora(net, blocks, float(strength))
    log(f"LoRA 注入完成：{applied} 个权重")

    log("VAE 编码参考图...")
    # 参考图分辨率：默认不缩小到低于出图面积（实测 0.5625 MP 会把 1024x1344 的白模
    # 压到 656x864 → token 54x41，再被拉伸到出图的 84x64 网格，姿势细节被磨平）。
    mp = float(megapixels)
    if getattr(shared.opts, "arkv_ref_fullres", True):
        out_w = int(getattr(p, "width", 0) or 0)
        out_h = int(getattr(p, "height", 0) or 0)
        if out_w and out_h:
            out_mp = (out_w * out_h) / 1048576.0
            if out_mp > mp + 1e-6:
                log(f"参考图不缩小：MP {mp:.2f} → {out_mp:.2f}（跟随出图 {out_w}x{out_h}）")
                mp = out_mp

    role_latent = pil_to_latent(ref_image, mp) if ref_image is not None else None
    pose_latent = pil_to_latent(pose_image, mp) if pose_image is not None else None

    grids = _target_grids(p)
    target_tokens = grids[0]
    log("注入网格：" + "、".join(f"{h}x{w}" for (h, w) in grids)
        + (f"（{len(grids)} 套：基础 + 高清修复）" if len(grids) > 1 else ""))

    kv_map = {}
    first_role = first_pose = None
    for (gh, gw) in grids:
        role_kv = (
            _build_kv_checked("人像", net, role_latent, empty, (gh, gw), pose=False)
            if role_latent is not None else None
        )
        pose_kv = (
            _build_kv_checked("姿势", net, pose_latent, empty, (gh, gw), pose=True)
            if pose_latent is not None else None
        )
        if (gh, gw) == target_tokens:
            first_role, first_pose = role_kv, pose_kv
        if role_kv is None and pose_kv is None:
            continue
        depth = _pose_block_depth(len(pose_kv) if pose_kv is not None else 0)
        merged = _merge_ref_kv(role_kv, pose_kv, depth)
        kv_map[(gh, gw)] = [None if kv is None else (kv[0].cpu(), kv[1].cpu()) for kv in merged]
        log(f"网格 {gh}x{gw} 参考 KV 峰值 {_kv_peak(merged):.1f}")

    role_kv, pose_kv = first_role, first_pose
    if not kv_map:
        if role_latent is not None and pose_latent is not None:
            STATE["message"] = "参考 KV 全是 NaN/Inf，已跳过注入（多半是显存被挤爆，可关闭多余的 Forge / 3D 服务后重试）"
            log(STATE["message"])
            return
    if pose_latent is not None and pose_kv is None:
        STATE["message"] = "姿势槽 KV 数值修不好（NaN/Inf），本次姿势不生效：多半是显存临界，降分辨率 / 减 LoRA 后重试"
        log(STATE["message"])

    pose_depth = _pose_block_depth(len(pose_kv) if pose_kv is not None else 0)
    ref_kv = _merge_ref_kv(role_kv, pose_kv, pose_depth)
    total_blocks = len(pose_kv) if pose_kv is not None else len(role_kv or [])

    if role_kv is not None and pose_kv is not None:
        note = "人像+姿势" if pose_depth >= total_blocks else f"人像+姿势（姿势只注入前 {pose_depth}/{total_blocks} 块）"
    elif role_kv is not None:
        note = "仅人像"
    else:
        # 只给姿势：不注入任何身份信息，外观完全交给提示词
        # 姿势流走 frame 20 空间坐标，只提供几何位置，适合"固定角色 + 控姿态"的用法
        note = "仅姿势（外观由提示词决定）" if pose_depth >= total_blocks else f"仅姿势（只注入前 {pose_depth}/{total_blocks} 块）"

    active = sum(1 for kv in ref_kv if kv is not None)
    STATE.update(enabled=True,
                 ref_kv=None,
                 ref_kv_map=kv_map or None,
                 seen_seq=set(),
                 nan_logged=False,
                 adapter_path=adapter_path, applied=applied,
                 message=f"参考就绪（{note}）：{active}/{len(ref_kv)} 块，{applied} 层 LoRA"
                         + (f"，{len(kv_map)} 套网格" if len(kv_map) > 1 else ""))
    log(STATE["message"])


_patch_attention()


def on_script_unloaded():
    net = get_anima_net()
    if net is not None:
        restore_lora(net)


try:
    from modules import script_callbacks

    def on_ui_settings():
        log("注册设置项 anima_refkv_*")
        section = ("anima_refkv", "Anima 角色参考")
        shared.opts.add_option("anima_refkv_enabled", shared.OptionInfo(
            False, "启用角色参考（API 测试用）", section=section))
        shared.opts.add_option("anima_refkv_image", shared.OptionInfo(
            "", "参考图本地路径", section=section))
        shared.opts.add_option("anima_refkv_adapter", shared.OptionInfo(
            "anima-role-ref-kv-v3.1.safetensors", "Adapter 文件名（models/Lora）", section=section))
        shared.opts.add_option("anima_refkv_strength", shared.OptionInfo(
            1.0, "强度", gr.Slider, {"minimum": 0.0, "maximum": 2.0, "step": 0.05}, section=section))
        shared.opts.add_option("arkv_pose_block_depth", shared.OptionInfo(
            28, "姿势流注入块数（越小越只留几何，越大越会把发型/发色带进画面）",
            gr.Slider, {"minimum": 1, "maximum": 28, "step": 1}, section=section))
        shared.opts.add_option("anima_refkv_mp", shared.OptionInfo(
            1.0, "参考面积上限（MP）", gr.Slider, {"minimum": 0.1, "maximum": 2.0, "step": 0.01}, section=section))
        shared.opts.add_option("arkv_ref_fullres", shared.OptionInfo(
            True, "参考图不缩小（自动跟随出图面积，避免姿势细节被磨平）", section=section))
        shared.opts.add_option("arkv_auto_framing", shared.OptionInfo(
            True, "用姿势槽时自动补景别（提示词里没写 full body / cowboy shot 等时才补）", section=section))

    script_callbacks.on_ui_settings(on_ui_settings)
    script_callbacks.on_cfg_denoiser(_watch_nan)
    script_callbacks.on_script_unloaded(on_script_unloaded)
except Exception:
    log("script_callbacks 注册失败")