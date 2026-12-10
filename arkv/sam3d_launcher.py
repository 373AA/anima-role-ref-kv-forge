"""按需拉起本地姿势解析服务（SAM 3D Body + OpenPose）。

插件自己的图片导入靠一个独立子进程完成，用的就是 Forge 自己的 Python 解释器，
缺失的第三方包放在 arkv/_vendor 里随插件分发，不要求使用者额外 pip install。

对 Forge 暴露两条路由：
    GET  /arkv/sam3d/service   只看状态，不拉进程
    POST /arkv/sam3d/service   不在线就拉起来（首次约 20~30 秒）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "sam3d_config.json")
SERVICE_PATH = os.path.join(HERE, "sam3d_service.py")
LOG_PATH = os.path.join(HERE, "sam3d_service.log")
ERR_PATH = os.path.join(HERE, "sam3d_service.err.log")

DEFAULT_CONFIG = {
    "port": 8199,
    "host": "127.0.0.1",
    "python": "",
}

_START_LOCK = threading.Lock()
_LAST_ERROR = ""


def config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if os.path.isfile(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
                cfg.update(json.load(handle))
        except Exception as exc:
            print(f"[arkv-sam3d] 读配置失败: {exc}")
    return cfg


def base_url(cfg: dict | None = None) -> str:
    cfg = cfg or config()
    host = cfg.get("host") or "127.0.0.1"
    port = int(cfg.get("port") or 8199)
    return f"http://{host}:{port}"


def probe(timeout: float = 1.5) -> dict | None:
    """健康检查，在线返回 health，离线返回 None。"""
    try:
        with urllib.request.urlopen(f"{base_url()}/health", timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return None


def status() -> dict:
    health = probe()
    cfg = config()
    return {
        "ok": True,
        "online": bool(health),
        "base": base_url(cfg),
        "health": health,
        "python": (cfg.get("python") or "").strip() or sys.executable,
        "vendor": os.path.isdir(os.path.join(HERE, "_vendor")),
        "last_error": _LAST_ERROR,
        "log": LOG_PATH,
    }


def ensure(wait_seconds: int = 120) -> dict:
    """确保服务在线；不在线就用 Forge 的解释器起一个。"""
    global _LAST_ERROR

    health = probe()
    if health:
        return {"ok": True, "online": True, "started": False, "base": base_url(), "health": health}

    with _START_LOCK:
        health = probe()
        if health:
            return {"ok": True, "online": True, "started": False, "base": base_url(), "health": health}

        cfg = config()
        executable = (cfg.get("python") or "").strip() or sys.executable
        if not os.path.isfile(executable):
            _LAST_ERROR = f"找不到 Python 解释器：{executable}"
            return {"ok": False, "online": False, "error": _LAST_ERROR}
        if not os.path.isfile(SERVICE_PATH):
            _LAST_ERROR = f"找不到服务脚本：{SERVICE_PATH}"
            return {"ok": False, "online": False, "error": _LAST_ERROR}

        # Windows 下不留黑框：CREATE_NO_WINDOW
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"

        try:
            with open(LOG_PATH, "ab") as stdout, open(ERR_PATH, "ab") as stderr:
                process = subprocess.Popen(
                    [executable, SERVICE_PATH],
                    cwd=HERE,
                    stdout=stdout,
                    stderr=stderr,
                    creationflags=creationflags,
                    close_fds=True,
                    env=env,
                )
        except Exception as exc:
            _LAST_ERROR = f"启动失败：{type(exc).__name__}: {exc}"
            return {"ok": False, "online": False, "error": _LAST_ERROR}

        deadline = time.time() + max(10, int(wait_seconds))
        while time.time() < deadline:
            time.sleep(1.0)
            health = probe(timeout=2.0)
            if health:
                _LAST_ERROR = ""
                return {
                    "ok": True,
                    "online": True,
                    "started": True,
                    "pid": process.pid,
                    "base": base_url(),
                    "health": health,
                }
            if process.poll() is not None:
                _LAST_ERROR = f"服务进程已退出（code={process.returncode}），详见 {ERR_PATH}"
                return {"ok": False, "online": False, "error": _LAST_ERROR, "log": ERR_PATH}

        _LAST_ERROR = f"启动超时（{wait_seconds}s），详见 {ERR_PATH}"
        return {"ok": False, "online": False, "error": _LAST_ERROR, "pid": process.pid, "log": ERR_PATH}


def shutdown() -> dict:
    """停掉服务，释放显存。"""
    try:
        payload = json.dumps({}).encode("utf-8")
        request = urllib.request.Request(
            f"{base_url()}/shutdown",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            response.read()
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}