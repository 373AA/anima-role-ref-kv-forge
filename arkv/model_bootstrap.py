#!/usr/bin/env python
"""模型权重自检与自动下载。

插件不随包分发权重（SAM 3D Body 约 2.7 GB），所以分三步走：

1. 先在本机几个常见位置找（插件内 arkv/models 优先），找到就直接用；
2. 找不到就按下面的清单自动下到 ``<插件>/arkv/models``，默认走 hf-mirror；
3. 已经手动放好的文件不会被覆盖，只补缺的那几个。

每个文件都是「自建镜像优先、原作者兜底」两条地址，前一条失败自动换后一条。
"""
from __future__ import annotations

import os
import sys
import threading
import time
from collections import OrderedDict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN_DIR = os.path.dirname(HERE)

# 权重来源
HF_SAM3D = "jetjodh/sam-3d-body-dinov3"
HF_YOLOX = "yzd-v/DWPose"
HF_DWPOSE_TS = "hr16/DWPose-TorchScript-BatchSize5"
HF_BIREF = "ZhengPeng7/BiRefNet_lite"

# 自建镜像仓库（非原作者，只做搬运）。仓库内布局与 models_root 完全一致，
# 所以直接用文件相对路径拼 URL。优先走它，失败再回退到上面的原作者源。
HF_MIRROR = "longxianshen/anima-role-ref-kv-models"

# 每个文件: (相对 models_root 的路径, 来源, repo, 仓库内路径, 期望字节数)
# 期望大小用于判断半截文件；写 0 表示不做大小校验。
COMPONENTS = OrderedDict([
    ("sam3d", {
        "label": "SAM 3D Body",
        "required": True,
        "bytes": 2805241000,
        "files": [
            ("sam3dbody/model.ckpt", "hf", HF_SAM3D, "model.ckpt", 2109129346),
            ("sam3dbody/model_config.yaml", "hf", HF_SAM3D, "model_config.yaml", 1488),
            ("sam3dbody/assets/mhr_model.pt", "hf", HF_SAM3D, "assets/mhr_model.pt", 696110248),
        ],
    }),
    ("birefnet", {
        "label": "BiRefNet lite（抠图）",
        "required": True,
        "bytes": 177727234,
        "files": [
            ("birefnet/BiRefNet_lite/model.safetensors", "hf", HF_BIREF,
             "model.safetensors", 177634392),
            ("birefnet/BiRefNet_lite/config.json", "hf", HF_BIREF,
             "config.json", 410),
            ("birefnet/BiRefNet_lite/birefnet.py", "hf", HF_BIREF,
             "birefnet.py", 92134),
            ("birefnet/BiRefNet_lite/BiRefNet_config.py", "hf", HF_BIREF,
             "BiRefNet_config.py", 298),
        ],
    }),
    ("dwpose", {
        "label": "DWPose（OpenPose 兜底，可选）",
        "required": False,
        "bytes": 345000000,
        "files": [
            ("controlnet/yzd-v/DWPose/yolox_l.onnx", "hf", HF_YOLOX, "yolox_l.onnx", 216746733),
            ("controlnet/hr16/DWPose-TorchScript-BatchSize5/dw-ll_ucoco_384_bs5.torchscript.pt",
             "hf", HF_DWPOSE_TS, "dw-ll_ucoco_384_bs5.torchscript.pt", 0),
        ],
    }),
])

DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"

_STATE_LOCK = threading.RLock()
_STATE = {
    "phase": "idle",          # idle / checking / downloading / ready / error
    "models_root": "",
    "ready": False,
    "downloading": False,
    "current": "",
    "done_bytes": 0,
    "total_bytes": 0,
    "percent": 0.0,
    "speed_bps": 0.0,
    "error": "",
    "components": {},
}


# ---------------------------------------------------------------- 路径
def resolve_models_root(raw: str = "") -> str:
    """定位权重根目录：配置优先，其次几个常见位置，最后落到插件内 models。"""
    raw = (raw or "").strip()
    if raw and os.path.isdir(raw):
        return os.path.abspath(raw)

    plugin_models = os.path.join(HERE, "models")
    webui_models = os.path.join(os.path.dirname(PLUGIN_DIR), "models")
    candidates = [
        plugin_models,          # 插件自带（自动下载目标，首选）
        webui_models,           # Forge/ComfyUI 标准 models 目录
        os.path.join(os.path.dirname(os.path.dirname(PLUGIN_DIR)), "models"),
    ]
    for cand in candidates:
        if os.path.isdir(os.path.join(cand, "sam3dbody")):
            return os.path.abspath(cand)
    return os.path.abspath(plugin_models)


def _size_ok(path: str, expected: int) -> bool:
    if not os.path.isfile(path):
        return False
    actual = os.path.getsize(path)
    if actual <= 0:
        return False
    if expected <= 0:
        return True
    # 允许 0.5% 的浮动，避免手动放的不同版本被误判成残缺
    return abs(actual - expected) <= max(65536, int(expected * 0.005))


def _url_for(source: str, repo: str, repo_path: str, endpoint: str) -> str:
    return f"{endpoint.rstrip('/')}/{repo}/resolve/main/{repo_path}"


def _candidate_urls(rel: str, src: str, repo: str, rpath: str, endpoint: str) -> list:
    """按优先级返回下载地址：自建镜像在前，原作者源兜底。"""
    urls = []
    if HF_MIRROR:
        urls.append(_url_for("hf", HF_MIRROR, rel, endpoint))
    primary = _url_for(src, repo, rpath, endpoint)
    if primary not in urls:
        urls.append(primary)
    return urls


# ---------------------------------------------------------------- 检查
def inspect(models_root: str = "") -> dict:
    """只看文件在不在，不联网。"""
    root = resolve_models_root(models_root)
    components = OrderedDict()
    missing_bytes = 0
    ready = True
    for key, spec in COMPONENTS.items():
        missing = []
        need = 0
        total = 0
        for rel, _src, _repo, _rpath, expected in spec["files"]:
            total += max(expected, 0)
            if not _size_ok(os.path.join(root, rel), expected):
                missing.append(rel)
                need += max(expected, 0)
        comp_ready = not missing
        components[key] = {
            "label": spec["label"],
            "required": spec["required"],
            "ready": comp_ready,
            "missing": missing,
            "missing_bytes": need,
            "total_bytes": total,
        }
        if spec["required"]:
            if not comp_ready:
                ready = False
                missing_bytes += need
    return {
        "models_root": root,
        "ready": ready,
        "missing_bytes": missing_bytes,
        "components": components,
    }


def quick_status(models_root: str = "") -> dict:
    """给 /health 用的快照：文件状态 + 当前下载进度。"""
    info = inspect(models_root)
    with _STATE_LOCK:
        state = dict(_STATE)
    info.update({
        "phase": state["phase"] if state["phase"] != "idle" else ("ready" if info["ready"] else "idle"),
        "downloading": state["downloading"],
        "current": state["current"],
        "percent": 100.0 if (state["phase"] == "idle" and info["ready"]) else state["percent"],
        "speed_bps": state["speed_bps"],
        "error": state["error"],
    })
    return info


def _set(**kwargs):
    with _STATE_LOCK:
        _STATE.update(kwargs)


# ---------------------------------------------------------------- 下载
def _download_file(session, url: str, dest: str, expected: int, on_chunk=None):
    """带 .part 断点续传的单文件下载，完成后原子改名。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"

    have = os.path.getsize(part) if os.path.exists(part) else 0
    if expected > 0 and have > expected:
        # .part 比目标还大，肯定是坏的
        os.remove(part)
        have = 0

    headers = {"User-Agent": "arkv-pose-import/1.0"}
    if have:
        headers["Range"] = f"bytes={have}-"

    with session.get(url, headers=headers, stream=True, timeout=(20, 180),
                     allow_redirects=True) as resp:
        if resp.status_code not in (200, 206):
            raise RuntimeError(f"HTTP {resp.status_code} <- {url}")
        if resp.status_code == 200 and have:
            have = 0  # 服务器不认 Range，只能重下

        mode = "ab" if have else "wb"
        with open(part, mode) as fh:
            for chunk in resp.iter_content(1024 * 512):
                if not chunk:
                    continue
                fh.write(chunk)
                have += len(chunk)
                if on_chunk:
                    on_chunk(have)

    if expected > 0 and abs(have - expected) > max(65536, int(expected * 0.005)):
        raise RuntimeError(f"大小不符：拿到 {have}，应为 {expected}")

    os.replace(part, dest)
    return have


def ensure(models_root: str = "", hf_endpoint: str = "", on_progress=None, only=None) -> dict:
    """补齐缺失权重。返回最终的 inspect 结果。

    只下载缺的文件；已存在的直接跳过。异常会写进 _STATE["error"] 但不抛出，
    这样服务还能正常响应 /health，把失败原因告诉前端。

    only：只处理指定组件（如 ("dwpose",)），None 表示全部。
    """
    import requests

    root = resolve_models_root(models_root)
    endpoint = (hf_endpoint or DEFAULT_HF_ENDPOINT).strip() or DEFAULT_HF_ENDPOINT
    info = inspect(root)

    todo = []
    total = 0
    for key, spec in COMPONENTS.items():
        if only and key not in only:
            continue
        comp = info["components"][key]
        for rel, src, repo, rpath, expected in spec["files"]:
            if rel in comp["missing"]:
                todo.append((key, rel, src, repo, rpath, expected))
                total += max(expected, 0)

    if not todo:
        _set(phase="ready", ready=True, downloading=False, current="",
             done_bytes=0, total_bytes=0, percent=100.0, error="", models_root=root)
        return quick_status(root)

    _set(phase="downloading", downloading=True, ready=False, models_root=root,
         done_bytes=0, total_bytes=total, percent=0.0, error="", current="")
    print(f"[arkv-models] 需要下载 {len(todo)} 个文件，合计约 {total/1e9:.2f} GB → {root}",
          flush=True)

    done = 0
    t_start = time.time()
    session = requests.Session()
    try:
        for key, rel, src, repo, rpath, expected in todo:
            dest = os.path.join(root, rel)
            urls = _candidate_urls(rel, src, repo, rpath, endpoint)
            _set(current=rel)
            print(f"[arkv-models] 下载 {rel}", flush=True)

            base = done
            last = {"t": time.time(), "b": 0}

            def on_chunk(n, base=base, expected=expected, last=last):
                global _STATE
                cur = base + n
                elapsed = max(1e-6, time.time() - last["t"])
                if elapsed >= 1.5:
                    speed = (cur - last["b"]) / elapsed
                    last.update(t=time.time(), b=cur)
                else:
                    speed = _STATE["speed_bps"]
                pct = (cur / total * 100.0) if total else 0.0
                _set(done_bytes=cur, percent=round(min(pct, 99.9), 1), speed_bps=round(speed, 1))
                if on_progress:
                    on_progress(key, rel, cur, total)

            for idx, url in enumerate(urls, 1):
                try:
                    _download_file(session, url, dest, expected, on_chunk)
                    break
                except Exception as exc:
                    if idx >= len(urls):
                        raise
                    print(f"[arkv-models] 源 {idx}/{len(urls)} 失败（{type(exc).__name__}: {exc}），"
                          f"换下一个源", flush=True)
            done += max(expected, 0)

        info = inspect(root)
        if info["ready"]:
            _set(phase="ready", ready=True, downloading=False, current="",
                 percent=100.0, done_bytes=total)
            print(f"[arkv-models] 权重就绪，用时 {time.time()-t_start:.0f}s", flush=True)
        else:
            still = [k for k, v in info["components"].items() if v["required"] and not v["ready"]]
            msg = "仍有必需权重缺失：" + ", ".join(still)
            _set(phase="error", downloading=False, error=msg)
            print(f"[arkv-models] {msg}", flush=True)
        return quick_status(root)

    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        _set(phase="error", downloading=False, error=msg)
        print("[arkv-models] 下载失败:\n" + msg, flush=True)
        return quick_status(root)
    finally:
        session.close()


def download_links(models_root: str = "", hf_endpoint: str = "") -> list:
    """给界面/文档用的下载地址清单。"""
    root = resolve_models_root(models_root)
    endpoint = (hf_endpoint or DEFAULT_HF_ENDPOINT).strip() or DEFAULT_HF_ENDPOINT
    out = []
    for key, spec in COMPONENTS.items():
        for rel, src, repo, rpath, expected in spec["files"]:
            urls = _candidate_urls(rel, src, repo, rpath, endpoint)
            out.append({
                "component": key,
                "path": os.path.join(root, rel),
                "url": urls[0],
                "fallback_url": urls[1] if len(urls) > 1 else "",
                "bytes": max(expected, 0),
            })
    return out