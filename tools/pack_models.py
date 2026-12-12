#!/usr/bin/env python
"""把本插件跑起来需要的模型，按 Forge 目录层级打成一个 zip（本地分发用）。

    python tools/pack_models.py --forge "D:\\sd-webui-forge-neo-v3.6.8"
    python tools/pack_models.py --forge ... --out E:\\path\\x.zip --no-optional

包内层级 = 相对 Forge 根目录，解压到 Forge 根目录（含 webui/ 那层）即可复原：

    webui/models/Lora/anima-role-ref-kv-v3.1.safetensors
    webui/extensions/anima-role-ref-kv-forge/arkv/models/sam3dbody/...
    webui/extensions/anima-role-ref-kv-forge/arkv/models/birefnet/...
    webui/extensions/anima-role-ref-kv-forge/arkv/models/depth/...
    webui/extensions/anima-role-ref-kv-forge/arkv/models/controlnet/...   （可 --no-optional 跳过）

大文件用 ZIP_STORED（ckpt/onnx 压不动，省 CPU），小文本才 deflate。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import zipfile

EXT_NAME = "anima-role-ref-kv-forge"
# 这些后缀不再压缩：本身已是高熵二进制
STORED_EXT = {".ckpt", ".pt", ".pth", ".onnx", ".safetensors", ".bin", ".gz", ".zip"}


def find_layout(forge):
    forge = os.path.abspath(forge)
    if os.path.basename(forge).lower() == "webui" and os.path.isdir(forge):
        return os.path.dirname(forge)
    if os.path.isdir(os.path.join(forge, "webui")):
        return forge
    raise SystemExit(f"这不像 Forge 根目录（没找到 webui/）：{forge}")


def iter_model_files(forge_root, include_optional=True, include_adapter=True):
    """产出 (磁盘路径, zip 内路径)。按白名单挑，避开 .git / demo 视频 / 示例 notebook。"""
    webui = os.path.join(forge_root, "webui")
    lora = os.path.join(webui, "models", "Lora")
    if include_adapter and os.path.isdir(lora):
        for dirpath, _dirs, files in os.walk(lora):
            for name in files:
                if name.endswith(".safetensors") and "role-ref-kv" in name.lower():
                    p = os.path.join(dirpath, name)
                    rel = os.path.relpath(p, forge_root).replace("\\", "/")
                    yield p, rel

    models = os.path.join(webui, "extensions", EXT_NAME, "arkv", "models")
    if not os.path.isdir(models):
        return

    # 相对 arkv/models 的白名单：只留运行时要加载的权重与配套配置
    allow = [
        "sam3dbody/model.ckpt",
        "sam3dbody/model_config.yaml",
        "sam3dbody/assets/mhr_model.pt",
        "birefnet/BiRefNet_lite/*",
        "depth/DepthAnythingV2-Base-hf/model.safetensors",
        "depth/DepthAnythingV2-Base-hf/config.json",
        "depth/DepthAnythingV2-Base-hf/preprocessor_config.json",
        "controlnet/**/*.onnx",
        "controlnet/**/*.pt",
    ]
    if not include_optional:
        allow = [a for a in allow if not a.startswith("controlnet/")]

    import fnmatch

    for dirpath, _dirs, files in os.walk(models):
        for name in files:
            p = os.path.join(dirpath, name)
            rel_models = os.path.relpath(p, models).replace("\\", "/")
            # fnmatch 的 * 会跨目录匹配，够用
            if not any(fnmatch.fnmatch(rel_models, pat) for pat in allow):
                continue
            rel = os.path.relpath(p, forge_root).replace("\\", "/")
            yield p, rel


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forge", required=True)
    ap.add_argument("--out", default="", help="输出 zip 路径，默认 dist/arkv-models-<日期>.zip")
    ap.add_argument("--no-optional", action="store_true", help="不打包 controlnet（DWPose 兜底）")
    ap.add_argument("--no-adapter", action="store_true",
                    help="不打包 adapter（非商业许可，交给 install.py 从原作者仓库自动拉）")
    ap.add_argument("--hash", action="store_true", help="逐个文件算 SHA256 写进清单（慢，3.6 GB 约 1 分钟）")
    args = ap.parse_args()

    forge_root = find_layout(args.forge)
    include_adapter = not args.no_adapter
    items = list(iter_model_files(forge_root, include_optional=not args.no_optional,
                                  include_adapter=include_adapter))
    if not items:
        raise SystemExit("没找到模型文件（检查 Forge 路径 / adapter 是否已放好）")

    out = args.out or os.path.join(forge_root, "dist", "arkv-models.zip")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    total = sum(os.path.getsize(p) for p, _ in items)

    print(f"准备打包 {len(items)} 个文件 / {total/1073741824:.2f} GB → {out}", flush=True)
    written = 0
    lines = []
    with zipfile.ZipFile(out, "w", allowZip64=True) as zf:
        for path, rel in items:
            ext = os.path.splitext(path)[1].lower()
            comp = zipfile.ZIP_STORED if ext in STORED_EXT else zipfile.ZIP_DEFLATED
            zf.write(path, rel, compress_type=comp)
            written += os.path.getsize(path)
            digest = sha256(path) if args.hash else ""
            lines.append(f"{os.path.getsize(path):>13}  {digest}  {rel}")
            print(f"  + {rel}  ({os.path.getsize(path)/1048576:.0f} MB)", flush=True)

        manifest = [
            "Anima 参考三槽 · Ref Slots —— 本地模型包",
            "",
            f"文件数：{len(items)}    原始大小：{total/1073741824:.2f} GB",
            "",
            "解压方式：解到 Forge 根目录（含 webui/ 的那一层），层级已按 Forge 目录复原：",
        ]
        if include_adapter:
            manifest.append("  webui/models/Lora/  ← adapter")
        manifest += [
            f"  webui/extensions/{EXT_NAME}/arkv/models/  ← 姿势解析权重（sam3dbody / birefnet / depth / controlnet）",
            "",
            "说明：",
            "  - 本包只含模型权重，不含插件代码；代码用仓库或 Release 里的分发包。",
            "  - controlnet（DWPose）是可选的 OpenPose 兜底，缺失时只影响兜底链路。",
        ]
        if include_adapter:
            manifest.append("  - adapter 放好后刷新 Forge 页面，Adapter 下拉里就会出现。")
        else:
            manifest += [
                "  - 本包不含 adapter（原作者 AnticPan/Anima-Role-Ref-KV 为非商业许可，不二次分发）。",
                "    adapter 由 install.py 从原作者仓库自动下载到 webui/models/Lora/，或手动执行：",
                "      python install.py --fetch-adapter",
            ]
        manifest += ["", "文件清单（字节 / SHA256 / 相对路径）："] + lines
        zf.writestr("README_MODELS.txt", "\n".join(manifest))

    size = os.path.getsize(out)
    print(f"\n完成：{out}")
    print(f"包大小：{size/1073741824:.2f} GB（原始 {total/1073741824:.2f} GB，{len(items)} 个文件）")


if __name__ == "__main__":
    sys.exit(main())