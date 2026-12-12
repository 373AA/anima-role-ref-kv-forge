#!/usr/bin/env python
"""一条命令把本插件装进现成的 Forge Neo（WebUI 系）。

用法：
    python tools/quick_install.py --forge "D:\\sd-webui-forge-neo-v3.6.8"

    # 从别的分支/镜像装、或者只更新不重装
    python tools/quick_install.py --forge ... --branch feat/core-swap-morph

做的事：
1. 定位 <forge>/webui/extensions；
2. 没有就用 git clone（浅克隆），有就 git pull --ff-only；
3. 用 Forge 自带 python 跑一遍扩展根目录的 install.py（自检 + 后台补 adapter）；
4. 打印「去重启 Forge」。

不碰 models/、不下载权重（adapter 由 install.py 在后台补，姿势解析权重首次用时自动下）。
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

REPO_URL = "https://github.com/373AA/anima-role-ref-kv-forge.git"
EXT_NAME = "anima-role-ref-kv-forge"


def find_layout(forge):
    forge = os.path.abspath(forge)
    # 允许直接传 webui 目录
    if os.path.isdir(os.path.join(forge, "extensions")) and os.path.basename(forge).lower() == "webui":
        return os.path.dirname(forge), forge
    webui = os.path.join(forge, "webui")
    if os.path.isdir(webui):
        return forge, webui
    raise SystemExit(f"这不像 Forge 根目录（没找到 webui/）：{forge}")


def find_python(forge_root, webui):
    cands = [
        os.path.join(forge_root, "system", "python", "python.exe"),
        os.path.join(forge_root, "system", "python", "python"),
        os.path.join(webui, "venv", "Scripts", "python.exe"),
        os.path.join(webui, "venv", "bin", "python"),
    ]
    for p in cands:
        if os.path.isfile(p):
            return p
    return sys.executable


def run(cmd, cwd=None, check=True):
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd)
    if check and proc.returncode != 0:
        raise SystemExit(f"命令失败（{proc.returncode}）：{' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forge", required=True, help="Forge 根目录（含 webui/ 的那层）")
    ap.add_argument("--branch", default="feat/core-swap-morph", help="要装的分支")
    ap.add_argument("--url", default=REPO_URL)
    ap.add_argument("--depth", type=int, default=1, help="浅克隆深度，0 = 全量")
    ap.add_argument("--skip-install", action="store_true", help="只拉代码，不跑 install.py")
    args = ap.parse_args()

    forge_root, webui = find_layout(args.forge)
    ext_dir = os.path.join(webui, "extensions", EXT_NAME)
    os.makedirs(os.path.dirname(ext_dir), exist_ok=True)

    git = shutil.which("git") or "git"
    if os.path.isdir(os.path.join(ext_dir, ".git")):
        run([git, "-C", ext_dir, "fetch", "origin", args.branch])
        run([git, "-C", ext_dir, "checkout", args.branch])
        run([git, "-C", ext_dir, "pull", "--ff-only", "origin", args.branch])
    else:
        cmd = [git, "clone", "--branch", args.branch]
        if args.depth:
            cmd += ["--depth", str(args.depth)]
        cmd += [args.url, ext_dir]
        run(cmd)

    if not args.skip_install:
        py = find_python(forge_root, webui)
        run([py, os.path.join(ext_dir, "install.py")])

    print("")
    print("装好了。下一步：")
    print(f"  1) 启动/重启 Forge（{forge_root}）")
    print("  2) 日志里确认出现「SelfCrossAttention 已打补丁」和「图库路由已注册」")
    print("  3) adapter 若缺失，install.py 已在后台下载（约 253 MB），完成前 Adapter 下拉里没有它")
    print("  4) 首次「导入图片 → 生成姿势」会自动下约 2.9 GB 解析权重；图库镜像约 1.1 GB 后台浅克隆")
    print("     不想自动拉图库：启动前设 ARKV_AUTO_PULL=0")


if __name__ == "__main__":
    main()