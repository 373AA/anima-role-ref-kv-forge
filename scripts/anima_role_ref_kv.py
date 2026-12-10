"""Anima 角色/姿势参考（Role-Ref-KV）—— Forge Neo 移植版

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
import os
import sys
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
    "adapter_path": None,
    "applied": 0,
    "message": "",
    "hooks": [],
    "capture": None,
}

_PATCHED = {"done": False}


def log(msg):
    print(f"[Anima RoleRefKV] {msg}", flush=True)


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
            ref_kv = STATE.get("ref_kv")
            # 某一层可能是 None：表示该 block 不注入参考（用于分层注入）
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
            tag = "（深度）" if item.get("selected_view") == "depth" else ""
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
    return _apply_image_slot("role")


def _apply_pose():
    return _apply_image_slot("pose")


def _apply_costume():
    item = arkv_gallery.STATE.get("selected", {}).get("costume") or {}
    keyword = (item.get("prompt") or item.get("name") or "").strip()
    if not keyword:
        return gr.update(), gr.update(value="服装槽还没有从图库选中素材")
    return gr.update(value=keyword), gr.update(value=_summary_text())


def _clear_slot(slot):
    """清空槽位时同步丢掉图库选中记录。

    否则 Gradio 的 × 只清掉前端图片，后端 _slot_image() 仍会照着
    gallery STATE 把那张图捡回来，表现为"清不掉"。
    """
    sel = arkv_gallery.STATE.get("selected")
    if isinstance(sel, dict) and slot in sel:
        sel.pop(slot, None)
        log(f"槽位 {slot} 已清空（图库选中记录一并移除）")
    return gr.update(value=_summary_text())


def _clear_role():
    return _clear_slot("role")


def _clear_pose():
    return _clear_slot("pose")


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
        return "Anima 角色配方 (Role-Ref-KV)"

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
            "</style>"
        )
        with gr.Accordion("Anima 角色配方（三槽位 · 任意组合）", open=True):
            enabled = gr.Checkbox(
                False,
                label="启用插件（三个槽位可任意单独或组合使用；关闭时完全不改提示词）",
            )
            with gr.Row():
                with gr.Column(min_width=180):
                    ref_image = gr.Image(type="pil", label="① 人像槽（角色流）", height=306,
                                         elem_classes=["arkv-slot"])
                    role_btn = gr.Button("🎨 从图库选人像")
                with gr.Column(min_width=180):
                    pose_image = gr.Image(type="pil", label="② 姿势槽（姿势流 · 可切深度图）", height=306,
                                          interactive=True, elem_classes=["arkv-slot"],
                                          elem_id="arkv_pose_image")
                    with gr.Row():
                        pose_btn = gr.Button("🎨 从图库选姿势", scale=1)
                        pose3d_btn = gr.Button("🧍 3D 摆姿势", scale=1)
                    # 开关：姿势槽换图时自动把图送进 Pose Studio 摆姿势（关掉就只留手动按钮）
                    pose3d_auto = gr.Checkbox(
                        value=True,
                        label="外部图片自动送进 3D 摆姿势",
                        elem_id="arkv_pose_auto3d",
                    )
                    # 前端往这里塞提示条：姿势槽里是外部图时，问一句要不要改用白模
                    gr.HTML("", elem_id="arkv_pose_hint")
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
                megapixels = gr.Slider(0.1, 2.0, value=0.5625, step=0.01, label="参考图面积上限（MP）",
                                       info="别当强度用：1.0 会占满画布、挤构图")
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
        apply_pose.click(_apply_pose, [], [pose_image, recipe_text])
        apply_costume.click(_apply_costume, [], [costume_text, recipe_text])

        # 三槽可任意单独/组合使用：清空即关闭该槽，不让之前的选中粘住
        try:
            ref_image.clear(_clear_role, [], [recipe_text])
            pose_image.clear(_clear_pose, [], [recipe_text])
            log("已绑定 人像/姿势 槽的清除事件")
        except Exception as exc:
            log(f"绑定 Image.clear 失败（不影响生成）：{exc}")
        try:
            costume_text.change(_costume_changed, [costume_text], [recipe_text])
        except Exception as exc:
            log(f"绑定 服装槽 change 失败：{exc}")

        return [enabled, ref_image, pose_image, adapter, strength, megapixels, status,
                style, costume_text, recipe_text]

    def process(self, p, enabled, ref_image, pose_image, adapter, strength, megapixels, status,
                style, costume_text, recipe_text):
        log(f"process 开始 enabled={enabled} 遗留hooks={len(STATE.get('hooks') or [])} 遗留ref_kv={STATE.get('ref_kv') is not None}")
        STATE.update(enabled=False, ref_kv=None, message="")
        net = get_anima_net()
        if net is not None:
            restore_lora(net)

        # 关闭时完全不碰提示词：不改正向/反向，不写 extra_params
        if not enabled:
            return None

        selected = dict(arkv_gallery.STATE.get("selected") or {})
        # 先取到槽位图：自动补景别要看白模在画面里的占比
        try:
            ref_image = _coerce_image(ref_image) or _slot_image("role")
            pose_image = _coerce_image(pose_image) or _slot_image("pose")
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
        STATE.update(enabled=False, ref_kv=None, capture=None)
        net = get_anima_net()
        if net is not None:
            restore_lora(net)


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
    role_latent = pil_to_latent(ref_image, float(megapixels)) if ref_image is not None else None
    pose_latent = pil_to_latent(pose_image, float(megapixels)) if pose_image is not None else None
    target_tokens = (p.height // 16, p.width // 16) if hasattr(p, "height") else (76, 52)

    role_kv = (
        build_ref_kv(net, role_latent, empty, target_tokens, pose=False)
        if role_latent is not None else None
    )
    pose_kv = (
        build_ref_kv(net, pose_latent, empty, target_tokens, pose=True)
        if pose_latent is not None else None
    )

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
                 ref_kv=[None if kv is None else (kv[0].cpu(), kv[1].cpu()) for kv in ref_kv],
                 adapter_path=adapter_path, applied=applied,
                 message=f"参考就绪（{note}）：{active}/{len(ref_kv)} 块，{applied} 层 LoRA")
    log(STATE["message"])


_patch_attention()


class ApiScript(scripts.Script):
    """API 入口：注册为 always-on 脚本，走与 UI 完全相同的 process 链路。

    注意：不能注册成可选脚本——A1111 的 Script.run() 默认返回 None，
    /sdapi/v1/txt2img 用 script_name 调可选脚本时会得到一个 None 的 Processed，
    报 'NoneType' object has no attribute 'extra_images'。
    """

    alwayson = True

    def title(self):
        return "Anima RoleRefKV API"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        adapters = list_adapters()
        enabled = gr.Checkbox(False, label="启用参考注入")
        ref_image = gr.Image(type="pil", label="人像槽（角色流，也可填本地路径）", height=220)
        pose_image = gr.Image(type="pil", label="姿势槽（姿势流）", height=220, interactive=True)
        adapter = gr.Dropdown(choices=adapters, value=adapters[0] if adapters else None,
                              label="Adapter（models/Lora）")
        strength = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="参考强度",
                             info="0.6 失效 · 1.0 起效 · >1.2 只增失真不加跟随")
        megapixels = gr.Slider(0.1, 2.0, value=0.5625, step=0.01, label="参考图面积上限（MP）",
                               info="别当强度用：1.0 会占满画布、挤构图")
        status = gr.Textbox(label="状态", interactive=False, lines=2)
        style = gr.Dropdown(choices=arkv_recipe.STYLE_NAMES, value=arkv_recipe.DEFAULT_STYLE, label="画风预设")
        costume_text = gr.Textbox(label="服装关键词（英文）", lines=1)
        recipe_text = gr.Textbox(label="配方摘要", interactive=False, lines=1)
        return [enabled, ref_image, pose_image, adapter, strength, megapixels, status,
                style, costume_text, recipe_text]

    process = Script.process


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
            0.5625, "参考面积上限（MP）", gr.Slider, {"minimum": 0.1, "maximum": 2.0, "step": 0.01}, section=section))
        shared.opts.add_option("arkv_auto_framing", shared.OptionInfo(
            True, "用姿势槽时自动补景别（提示词里没写 full body / cowboy shot 等时才补）", section=section))

    script_callbacks.on_ui_settings(on_ui_settings)
    script_callbacks.on_script_unloaded(on_script_unloaded)
except Exception:
    log("script_callbacks 注册失败")