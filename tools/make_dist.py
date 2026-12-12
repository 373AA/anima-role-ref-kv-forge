#!/usr/bin/env python
"""打一个「完整、不含模型权重」的分发包。

    python tools/make_dist.py                # 输出到 dist/anima-role-ref-kv-forge-<sha>.zip
    python tools/make_dist.py --tag v0.4.0   # 文件名带版本号

包内容 = git 已跟踪文件（等价于一次干净的 clone），因此天然不含：
    arkv/models/（姿势解析权重 3.2 GB）、models/Lora 的 adapter、
    pose_library/repositories.json 等本机私有配置。

脚本会再兜一层：发现任何 *.safetensors / *.ckpt / *.pth / *.pt 就拒绝打包，
唯一例外是 torchmetrics 自带的 lpips 小权重（24 KB，缺了导入报错）。
另外塞一份 DIST_INFO.txt（commit、日期、文件数、说明）进包根。
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import subprocess
import sys
import zipfile

EXT_NAME = "anima-role-ref-kv-forge"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WEIGHT_EXT = (".safetensors", ".ckpt", ".pth", ".pt")


def git(*args):
    out = subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} 失败：{out.stderr.strip()}")
    return out.stdout


def tracked_files():
    return [p for p in git("ls-files").splitlines() if p and not p.startswith("dist/")]


def assert_no_weights(paths):
    bad = []
    for p in paths:
        if not p.lower().endswith(WEIGHT_EXT):
            continue
        norm = p.replace("\\", "/").lower()
        # _vendor 里 torchmetrics 自带的评测小权重（12 KB / 24 KB），属于代码依赖而非可分发的模型
        if "/_vendor/" in norm and ("/lpips_models/" in norm or "/dists_models/" in norm):
            continue
        bad.append(p)
    if bad:
        raise SystemExit("分发包里混进了权重文件，先处理 .gitignore：\n  " + "\n  ".join(bad[:20]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="版本号，比如 v0.4.0")
    ap.add_argument("--out-dir", default=os.path.join(REPO, "dist"))
    args = ap.parse_args()

    paths = tracked_files()
    assert_no_weights(paths)

    sha = git("rev-parse", "--short", "HEAD").strip()
    branch = git("rev-parse", "--abbrev-ref", "HEAD").strip()
    suffix = args.tag or sha
    os.makedirs(args.out_dir, exist_ok=True)
    zip_path = os.path.join(args.out_dir, f"{EXT_NAME}-{suffix}.zip")

    info = (
        f"name: {EXT_NAME}\n"
        f"version: {args.tag or '(untagged)'}\n"
        f"branch: {branch}\n"
        f"commit: {git('rev-parse', 'HEAD').strip()}\n"
        f"built_at: {dt.datetime.now().isoformat(timespec='seconds')}\n"
        f"files: {len(paths)}\n"
        "\n"
        "本包不含任何模型权重：\n"
        "  - adapter（anima-role-ref-kv-v3.1.safetensors）由 install.py 首次启动时\n"
        "    从原作者仓库（AnticPan/Anima-Role-Ref-KV）下载到 webui/models/Lora；\n"
        "  - 姿势解析权重（约 2.9 GB）在首次「导入图片 → 生成姿势」时自动下载；\n"
        "  - 图库镜像（约 1.1 GB）后台浅克隆，ARKV_AUTO_PULL=0 可关闭。\n"
    )

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in paths:
            abs_path = os.path.join(REPO, p)
            if not os.path.isfile(abs_path):
                print(f"跳过缺失文件：{p}", file=sys.stderr)
                continue
            zf.write(abs_path, f"{EXT_NAME}/{p}")
        zf.writestr(f"{EXT_NAME}/DIST_INFO.txt", info)

    size = os.path.getsize(zip_path)
    digest = hashlib.sha256()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    with open(zip_path + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{digest.hexdigest()}  {os.path.basename(zip_path)}\n")

    print(f"产出：{zip_path}")
    print(f"大小：{size/1048576:.1f} MB（{len(paths)} 个文件，commit {sha}）")
    print(f"SHA256：{digest.hexdigest()}")
    if size > 100 * 1024 * 1024:
        print("注意：超过 GitHub 单文件 100 MB 限制，只能走 Release 附件，不能直接提交进仓库。")


if __name__ == "__main__":
    main()