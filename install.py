#!/usr/bin/env python
"""Anima 参考三槽 · Ref Slots —— Forge Neo 扩展安装自检。

Forge（A1111 系）每次启动都会跑扩展根目录的 install.py，所以这里必须快、
必须幂等、失败也不能中断启动：

1. 检查 adapter（anima-role-ref-kv-v3.1.safetensors）在不在 models/Lora；
   不在就丢一个后台进程去下（253 MB，断点续传），不挡 Forge 启动。
2. 检查可选依赖（transformers / ultralytics / onnxruntime / opencv），
   缺了只打印安装命令，不替用户动 pip（避免顶掉 Forge 自己的 torch 版本）。
3. 检查插件自带素材是否齐全。
4. 打印下一步。

用法：
  python install.py                  # Forge 启动时自动调用：自检 + 后台补 adapter
  python install.py --fetch-adapter  # 前台下载 adapter（带进度，供手动/脚本调用）
  ARKV_AUTO_ADAPTER=0                # 关掉后台自动下载
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(HERE, ".arkv_install_state.json")
LOG_FILE = os.path.join(HERE, "arkv_adapter_download.log")

ADAPTER_NAME = "anima-role-ref-kv-v3.1.safetensors"
ADAPTER_BYTES = 265353824
# 原作者 AnticPan 的仓库（非商业许可）；hf-mirror 只做加速，内容同一份
ADAPTER_URLS = [
    "https://hf-mirror.com/AnticPan/Anima-Role-Ref-KV/resolve/main/comfy/" + ADAPTER_NAME,
    "https://huggingface.co/AnticPan/Anima-Role-Ref-KV/resolve/main/comfy/" + ADAPTER_NAME,
]

OPTIONAL_DEPS = [
    ("transformers", "深度图（姿势槽切深度）"),
    ("ultralytics", "YOLO 人脸框检测"),
    ("onnxruntime", "DWPose / OpenPose 兜底"),
    ("cv2", "OpenCV 图像处理"),
]

REQUIRED_ASSETS = [
    ("arkv/client/pose3d/character.json", "3D 素体"),
    ("arkv/client/pose3d/assets/pose_studio_makehuman.v2.bin.gz", "MakeHuman 体型数据"),
    ("arkv/client/pose3d/vnccs_pose_studio.js", "3D 摆姿势面板"),
]


def _log(msg, handle=None):
    line = f"[ARKV] {msg}"
    print(line, flush=True)
    if handle is not None:
        handle.write(line + "\n")
        handle.flush()


def _load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_state(state):
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def find_models_lora():
    """插件在 webui/extensions/<name>，模型目录是 webui/models/Lora。

    想放到别处（比如独立模型盘）：设 ARKV_LORA_DIR 指向任意目录。
    """
    override = os.environ.get("ARKV_LORA_DIR", "").strip()
    if override:
        return os.path.normpath(override)
    cand = os.path.normpath(os.path.join(HERE, "..", "..", "models", "Lora"))
    if os.path.isdir(cand):
        return cand
    cur = HERE
    for _ in range(4):
        cur = os.path.dirname(cur)
        probe = os.path.join(cur, "models", "Lora")
        if os.path.isdir(probe):
            return os.path.normpath(probe)
    return None


def find_adapters(lora_dir):
    out = []
    if not lora_dir or not os.path.isdir(lora_dir):
        return out
    for dirpath, _dirnames, filenames in os.walk(lora_dir):
        for name in filenames:
            if name.endswith(".safetensors") and "role-ref-kv" in name.lower():
                out.append(os.path.join(dirpath, name))
    return out


def _download(urls, dest, expected_bytes, timeout=60, log_handle=None):
    """断点续传下载，先写 .part 再原子改名。返回 (ok, message)。"""
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    if expected_bytes and have > expected_bytes:
        os.remove(part)
        have = 0

    last_err = ""
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "arkv-install"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                mode = "ab" if have and resp.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                total = expected_bytes or int(resp.headers.get("Content-Length") or 0) + have
                done = have
                last_tick = int(done * 100 / total) // 10 * 10 if total else 0
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        pct = int(done * 100 / total) if total else 0
                        if pct >= last_tick + 10:
                            last_tick = pct - pct % 10
                            _log(f"下载 adapter {pct}%（{done/1048576:.0f}/{total/1048576:.0f} MB）", log_handle)
            size = os.path.getsize(part)
            if expected_bytes and size != expected_bytes:
                raise IOError(f"大小不一致：{size} != {expected_bytes}")
            os.replace(part, dest)
            return True, url
        except Exception as exc:
            last_err = f"{url} → {exc}"
    return False, last_err


def _spawn_background_fetch():
    """把下载丢到独立进程，Forge 启动不受影响。"""
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        with open(LOG_FILE, "ab") as logf:
            subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--fetch-adapter"],
                cwd=HERE,
                stdout=logf,
                stderr=logf,
                stdin=subprocess.DEVNULL,
                **kwargs,
            )
        return True
    except Exception as exc:
        _log(f"后台下载进程没起来：{exc}")
        return False


def fetch_adapter():
    lora = find_models_lora()
    if not lora:
        _log("找不到 models/Lora 目录")
        return 1
    dest = os.path.join(lora, ADAPTER_NAME)
    if os.path.isfile(dest) and os.path.getsize(dest) == ADAPTER_BYTES:
        _log("adapter 已存在，跳过")
        return 0
    state = _load_state()
    _log(f"开始下载 {ADAPTER_NAME} → {dest}")
    ok, info = _download(ADAPTER_URLS, dest, ADAPTER_BYTES)
    if ok:
        state.pop("adapter_failed_at", None)
        _save_state(state)
        _log("adapter 下载完成，刷新 Forge 页面的 Adapter 下拉即可看到")
        return 0
    state["adapter_failed_at"] = time.time()
    _save_state(state)
    _log(f"下载失败：{info}")
    _log("可手动下载后按上面路径放好；地址见 arkv/MODELS.md")
    return 2


def self_check():
    _log("安装自检开始")
    lora = find_models_lora()
    adapters = find_adapters(lora)
    state = _load_state()

    if adapters:
        biggest = max(adapters, key=os.path.getsize)
        _log(f"adapter 已存在：{os.path.basename(biggest)}")
    elif not lora:
        _log("找不到 models/Lora 目录，adapter 需要手动放（见 arkv/MODELS.md）")
    else:
        allow = os.environ.get("ARKV_AUTO_ADAPTER", "1") != "0"
        failed_at = float(state.get("adapter_failed_at") or 0)
        part = os.path.join(lora, ADAPTER_NAME) + ".part"
        if not allow:
            _log(f"未开启自动下载（ARKV_AUTO_ADAPTER=0）。请把 {ADAPTER_NAME} 放进 {lora}")
        elif failed_at and time.time() - failed_at < 86400:
            _log("上次自动下载失败，24 小时内不重试；手动地址见 arkv/MODELS.md")
        else:
            if os.path.isfile(part):
                _log("发现未下完的 adapter，继续断点续传")
            _log(f"adapter 缺失，已丢后台下载（约 253 MB），进度写 {os.path.basename(LOG_FILE)}")
            _log("下完刷新页面即可；不想自动下就设 ARKV_AUTO_ADAPTER=0")
            _spawn_background_fetch()

    missing_assets = [rel for rel, _ in REQUIRED_ASSETS if not os.path.isfile(os.path.join(HERE, rel))]
    if missing_assets:
        _log("插件素材缺失（安装不完整，建议重新 clone）：" + ", ".join(missing_assets))

    # 用 find_spec 而不是 import：找得到就算有，避免每次启动都花十几秒导入 torch 全家桶
    import importlib.util

    missing_deps = []
    for mod, why in OPTIONAL_DEPS:
        try:
            found = importlib.util.find_spec(mod) is not None
        except Exception:
            found = False
        if not found:
            missing_deps.append((mod, why))
    if missing_deps:
        _log("可选的 Python 依赖没装（对应功能会不可用）：")
        for mod, why in missing_deps:
            _log(f"  - {mod}（{why}）: pip install {mod}")

    state["checked_at"] = time.time()
    _save_state(state)

    _log("自检结束。启动后日志应出现「SelfCrossAttention 已打补丁」和「图库路由已注册」")
    _log("首次「导入图片 → 生成姿势」会自动下约 2.9 GB 姿势解析权重；图库镜像约 1.1 GB 后台浅克隆，ARKV_AUTO_PULL=0 可关")
    return 0


def main():
    if "--fetch-adapter" in sys.argv[1:]:
        return fetch_adapter()
    return self_check()


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:  # 任何异常都不该挡住 Forge 启动
        print(f"[ARKV] 安装自检异常（不影响启动）：{exc}", flush=True)
        code = 0
    sys.exit(code)