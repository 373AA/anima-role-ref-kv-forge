#!/usr/bin/env python
"""arkv Pose Import Service

一个只服务 anima-role-ref-kv-forge 的独立推理进程，用来补上 Forge 端缺失的
SAM 3D Body 与 OpenPose/DWPose 图片解析能力。

它复用 SimpAI 那套已经跑通的实现（vnccs_sam3d / enhanced.layerforge_openpose），
但**不依赖 SimpAI 主程序**：推理代码已经 vendor 进插件的 `arkv/_ext`，
模型权重按 `MODELS.md` 自动下载，因此没装过 SimpAI 的机器也能直接用。

接口（HTTP/1.1，只监听 127.0.0.1）：
    GET  /health     → 服务与两套模型的就绪状态
    POST /pose       → {"image_data_url": ...} → {"ok": true, "pose_data": {...}}
    POST /openpose   → {"image_data_url": ...} → {"ok": true, "pose_json": {...}}
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "sam3d_config.json")

# ---------------------------------------------------------------- 自带依赖
# Forge 环境里没有的包（roma / pytorch_lightning / torchmetrics 等）随插件放在
# _vendor 里，插到 sys.path 最前面。这样换台机器、换个 Forge 也不用 pip install。
_VENDOR_DIR = os.path.join(HERE, "_vendor")
if os.path.isdir(_VENDOR_DIR) and _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)

# 推理代码本身（SAM 3D Body / DWPose / easy_dwpose）也随插件放在 _ext 里，
# 这样别人 clone 下来就能跑，不用先装 SimpAI。
_EXT_DIR = os.path.join(HERE, "_ext")
if os.path.isdir(_EXT_DIR) and _EXT_DIR not in sys.path:
    sys.path.insert(1 if os.path.isdir(_VENDOR_DIR) else 0, _EXT_DIR)

DEFAULT_CONFIG = {
    "port": 8199,
    "host": "127.0.0.1",
    "python": "",
    # 默认留空 = 用插件内 _ext 的代码；只有想强制用某份 SimpAI 副本时才填
    "simpai_root": "",
    "vnccs_root": "",
    # 留空 = 自动探测（插件内 models → Forge models → 装过 SimpAI 的 SimpleModels）
    "models_root": "",
    # HuggingFace 镜像，国内直连 huggingface.co 多数不通
    "hf_endpoint": "https://hf-mirror.com",
    "idle_timeout_minutes": 20,
}


def load_config() -> dict:
    config = dict(DEFAULT_CONFIG)
    if os.path.isfile(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
                config.update(json.load(handle))
        except Exception as exc:
            print(f"[arkv-sam3d] 读配置失败，用默认值: {exc}", flush=True)
    return config


CONFIG = load_config()

# ---------------------------------------------------------------- 模型权重
# 权重不随插件分发：先找本机已有的（装过 SimpAI 的机器零配置），找不到就后台自动下载。
try:
    import model_bootstrap
except Exception:  # 作为包导入时的兜底
    from . import model_bootstrap

CONFIG["models_root"] = model_bootstrap.resolve_models_root(CONFIG.get("models_root"))

# ---------------------------------------------------------------- 环境准备
# ComfyUI 的 folder_paths 只被用来取模型根目录，这里给个最小替身。
import types

_folder_paths = types.ModuleType("folder_paths")
_folder_paths.models_dir = CONFIG["models_root"]
_folder_paths.get_folder_paths = lambda name: [CONFIG["models_root"]]
_folder_paths.folder_names_and_paths = {}
_folder_paths.add_model_folder_path = lambda *a, **k: None
sys.modules.setdefault("folder_paths", _folder_paths)

for _path in (CONFIG["vnccs_root"], CONFIG["simpai_root"]):
    if _path and _path not in sys.path:
        sys.path.insert(0, _path)


# SimpAI 的 modules.config 会连带拉起 simpleai_base 等一整套主程序外壳，我们其实
# 只用它的 paths_controlnet（DWPose 权重根）。用一个只读替身顶掉，就不用把 SimpAI
# 整个跑起来；缺失的配置项统一返回空操作，避免逐个人肉补齐。
def _dwpose_paths():
    """DWPose 的两份权重路径（det, pose）；缺文件就只下 dwpose，不动 2.9 GB 的 sam3d。"""
    spec = model_bootstrap.COMPONENTS.get("dwpose") or {}
    paths = [os.path.join(CONFIG["models_root"], item[0]) for item in (spec.get("files") or [])]
    if not paths:
        raise RuntimeError("model_bootstrap 里没有 dwpose 组件定义")
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        print(f"[arkv-sam3d] DWPose 权重缺 {len(missing)} 个，开始下载", flush=True)
        model_bootstrap.ensure(
            CONFIG["models_root"], CONFIG.get("hf_endpoint", ""), only=("dwpose",)
        )
    for path in paths:
        if not os.path.isfile(path):
            raise RuntimeError(f"DWPose 权重未能就绪：{path}")
    return tuple(paths)


class _StubConfig(types.ModuleType):
    paths_controlnet = [os.path.join(CONFIG["models_root"], "controlnet")]

    def downloading_controlnet_dwpose(self, *a, **k):
        return _dwpose_paths()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


_modules_pkg = types.ModuleType("modules")
_modules_cfg = _StubConfig("modules.config")
_modules_pkg.config = _modules_cfg
sys.modules["modules"] = _modules_pkg
sys.modules["modules.config"] = _modules_cfg

# modules.model_loader 也是 SimpAI 主程序的东西，只有 load_file_from_url 被 DWPose 用到，
# 用插件自己的下载器顶替即可。
_model_loader = types.ModuleType("modules.model_loader")


def _load_file_from_url(url, *, model_dir, progress=True, file_name=None,
                        async_task=False, size=0, task_id=None, **kwargs):
    name = file_name or os.path.basename(url.split("?")[0])
    dest = os.path.join(model_dir, name)
    if os.path.isfile(dest) and (not size or model_bootstrap._size_ok(dest, int(size))):
        return dest
    import requests

    session = requests.Session()
    try:
        print(f"[arkv-sam3d] 下载 {name} → {model_dir}", flush=True)
        model_bootstrap._download_file(session, url, dest, int(size or 0))
    finally:
        session.close()
    return dest


_model_loader.load_file_from_url = _load_file_from_url
_modules_pkg.model_loader = _model_loader
sys.modules["modules.model_loader"] = _model_loader

_STATE = {
    "sam3d": {"loaded": False, "error": ""},
    "openpose": {"loaded": False, "error": ""},
}
_STATE_LOCK = threading.Lock()
_GPU_LOCK = threading.Lock()

_MODULES = {}

# ---------------------------------------------------------------- 空闲自退
# 模型常驻会一直占着显存（SAM3D 约 2.8 GB），所以长时间没人用就自己退出，把显存
# 还给 Forge。下次导入时 launcher 会把服务重新拉起来，用户无感。
_LAST_ACTIVITY = time.time()
_ACTIVITY_LOCK = threading.Lock()


def _touch():
    global _LAST_ACTIVITY
    with _ACTIVITY_LOCK:
        _LAST_ACTIVITY = time.time()


def _idle_seconds() -> float:
    with _ACTIVITY_LOCK:
        return time.time() - _LAST_ACTIVITY


def _idle_watchdog(server, timeout_minutes: float):
    """只把真正干活（/pose、/openpose）算作活动，健康检查不会拖住进程。"""
    limit = max(1.0, float(timeout_minutes) * 60.0)
    step = min(60.0, max(5.0, limit / 4.0))
    print(f"[arkv-sam3d] 空闲 {timeout_minutes:g} 分钟后自动退出", flush=True)
    while True:
        time.sleep(step)
        idle = _idle_seconds()
        if idle >= limit:
            print(f"[arkv-sam3d] 已空闲 {idle / 60.0:.1f} 分钟，自动退出释放显存", flush=True)
            server.shutdown()
            return


def _ensure_sam3d():
    """导入 SAM 3D Body 的姿势解析入口（首次导入较慢，之后走缓存）。"""
    with _STATE_LOCK:
        if _MODULES.get("sam3d"):
            return _MODULES["sam3d"]
        try:
            import vnccs_sam3d.pose_import as pose_import
            _MODULES["sam3d"] = pose_import
            _STATE["sam3d"] = {"loaded": True, "error": ""}
            print("[arkv-sam3d] SAM 3D Body 模块就绪", flush=True)
            return pose_import
        except Exception as exc:
            _STATE["sam3d"] = {"loaded": False, "error": f"{type(exc).__name__}: {exc}"}
            print("[arkv-sam3d] SAM 3D Body 导入失败:\n" + traceback.format_exc(), flush=True)
            raise


def _ensure_openpose():
    """导入 SimpAI 的 OpenPose/DWPose 检测入口。"""
    with _STATE_LOCK:
        if _MODULES.get("openpose"):
            return _MODULES["openpose"]
        try:
            import enhanced.layerforge_openpose as openpose
            _MODULES["openpose"] = openpose
            _STATE["openpose"] = {"loaded": True, "error": ""}
            print("[arkv-sam3d] OpenPose 模块就绪", flush=True)
            return openpose
        except Exception as exc:
            _STATE["openpose"] = {"loaded": False, "error": f"{type(exc).__name__}: {exc}"}
            print("[arkv-sam3d] OpenPose 导入失败:\n" + traceback.format_exc(), flush=True)
            raise


def _data_url_to_image(image_data_url: str):
    from PIL import Image

    raw = image_data_url.split(",", 1)[-1]
    data = base64.b64decode(raw)
    return Image.open(io.BytesIO(data)).convert("RGB")


# ---------------------------------------------------------------- 业务处理
def handle_pose(payload: dict) -> dict:
    _touch()
    image_data_url = payload.get("image_data_url") or ""
    if not image_data_url:
        return {"ok": False, "error": "缺少 image_data_url"}

    models = model_bootstrap.quick_status(CONFIG["models_root"])
    if not models["components"]["sam3d"]["ready"]:
        detail = models.get("error") or "正在后台下载"
        return {
            "ok": False,
            "need_models": True,
            "error": f"SAM 3D Body 权重还没就绪（{detail}）",
            "models": models,
        }

    pose_import = _ensure_sam3d()

    import numpy as np
    import torch

    image = _data_url_to_image(image_data_url)
    # ComfyUI 的图像张量约定：[B, H, W, C]，float32，0~1
    array = np.asarray(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array)[None, ...]

    with _GPU_LOCK:
        pose_json_text = pose_import.process_image_to_pose_json(tensor, allow_download=False)

    pose_data = json.loads(pose_json_text) if isinstance(pose_json_text, str) else pose_json_text
    people = pose_data.get("people") if isinstance(pose_data, dict) else None
    return {
        "ok": True,
        "format": pose_data.get("format") if isinstance(pose_data, dict) else None,
        "people": len(people) if isinstance(people, list) else 1,
        "pose_data": pose_data,
    }


def handle_openpose(payload: dict) -> dict:
    _touch()
    image_data_url = payload.get("image_data_url") or payload.get("image") or ""
    if not image_data_url:
        return {"ok": False, "error": "缺少 image_data_url"}

    models = model_bootstrap.quick_status(CONFIG["models_root"])
    if not models["components"]["dwpose"]["ready"]:
        detail = models.get("error") or "正在后台下载"
        return {
            "ok": False,
            "need_models": True,
            "error": f"DWPose 权重还没就绪（{detail}）",
            "models": models,
        }

    openpose = _ensure_openpose()
    resolution = int(payload.get("detect_resolution") or 512)

    with _GPU_LOCK:
        result = openpose.process_openpose(
            image_data_url,
            detect_resolution=resolution,
            allow_download=False,
        )

    pose_json = result.get("pose_json") if isinstance(result, dict) else None
    people = (pose_json or {}).get("people") or []
    if not people:
        return {"ok": False, "error": "图里没检测到人物", "error_code": "no_people_detected"}

    # 原实现给的是 width/height，前端 parseOpenPoseJSON 认 canvas_width/canvas_height，
    # 不补的话归一化会用默认 512，比例会算错。
    if isinstance(pose_json, dict):
        if not pose_json.get("canvas_width"):
            pose_json["canvas_width"] = pose_json.get("width")
        if not pose_json.get("canvas_height"):
            pose_json["canvas_height"] = pose_json.get("height")

    return {"ok": True, "people": len(people), "pose_json": pose_json, "pose_image": result.get("pose_image")}


# ---------------------------------------------------------------- HTTP 层
class Handler(BaseHTTPRequestHandler):
    server_version = "arkvPoseImport/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print(f"[arkv-sam3d] {self.address_string()} {fmt % args}", flush=True)

    def _cors(self):
        origin = self.headers.get("Origin") or "*"
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Vary", "Origin")

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path in ("/health", "/", ""):
            self._send_json(200, {
                "ok": True,
                "service": "arkv-pose-import",
                "pid": os.getpid(),
                "sam3d": _STATE["sam3d"],
                "openpose": _STATE["openpose"],
                "models": model_bootstrap.quick_status(CONFIG["models_root"]),
                "config": {k: CONFIG.get(k) for k in ("port", "models_root", "hf_endpoint", "vnccs_root")},
            })
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"请求体不是合法 JSON: {exc}"})
            return

        try:
            if path == "/pose":
                result = handle_pose(payload)
                self._send_json(202 if result.get("need_models") else 200, result)
            elif path == "/openpose":
                result = handle_openpose(payload)
                if result.get("need_models"):
                    self._send_json(202, result)
                else:
                    self._send_json(200 if result.get("ok") else 422, result)
            elif path == "/shutdown":
                self._send_json(200, {"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self._send_json(404, {"ok": False, "error": "not found"})
        except Exception as exc:
            print(f"[arkv-sam3d] {path} 失败:\n" + traceback.format_exc(), flush=True)
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def main():
    host = CONFIG.get("host") or "127.0.0.1"
    port = int(CONFIG.get("port") or 8199)
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    print(f"[arkv-sam3d] 监听 http://{host}:{port}  pid={os.getpid()}", flush=True)
    print(f"[arkv-sam3d] vnccs_root={CONFIG['vnccs_root']}", flush=True)
    print(f"[arkv-sam3d] models_root={CONFIG['models_root']}", flush=True)

    # 权重自检：本机已有的先预热；缺的交给后台线程去下，下完再预热。
    def _safe_warm(name, fn):
        try:
            fn()
        except Exception:
            print(f"[arkv-sam3d] 预热 {name} 失败，首次调用时会再试", flush=True)

    info = model_bootstrap.inspect(CONFIG["models_root"])
    if info["components"]["sam3d"]["ready"]:
        _safe_warm("sam3d", _ensure_sam3d)
    if info["components"]["dwpose"]["ready"]:
        _safe_warm("openpose", _ensure_openpose)

    if not info["ready"]:
        print(
            f"[arkv-sam3d] 权重不全，缺约 {info['missing_bytes'] / 1e9:.2f} GB，"
            f"后台开始下载 → {info['models_root']}",
            flush=True,
        )

        def _bootstrap():
            model_bootstrap.ensure(CONFIG["models_root"], CONFIG.get("hf_endpoint") or "")
            after = model_bootstrap.inspect(CONFIG["models_root"])
            if after["components"]["sam3d"]["ready"]:
                _safe_warm("sam3d", _ensure_sam3d)
            if after["components"]["dwpose"]["ready"]:
                _safe_warm("openpose", _ensure_openpose)

        threading.Thread(
            target=_bootstrap, daemon=True, name="arkv-model-bootstrap"
        ).start()

    # 预热不算活动，从这一刻开始计时
    _touch()
    timeout_minutes = float(CONFIG.get("idle_timeout_minutes") or 0)
    if timeout_minutes > 0:
        threading.Thread(
            target=_idle_watchdog, args=(server, timeout_minutes), daemon=True
        ).start()
    else:
        print("[arkv-sam3d] 空闲自退已关闭（idle_timeout_minutes 未设置或 <= 0）", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("[arkv-sam3d] 已退出", flush=True)


if __name__ == "__main__":
    main()