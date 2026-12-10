# -*- coding: utf-8 -*-
"""一键补齐 MakeHuman 数据（tools/_vnccs_data/CharacterData/makehuman，603 文件 / 约 117 MB）。

这份数据是 CC0 资产，体积大，不随 git 仓库分发，放在公开镜像仓库里：

    https://huggingface.co/longxianshen/anima-role-ref-kv-models
    （仓库内路径 tools/_vnccs_data/CharacterData/makehuman/...）

用法：
    python tools/fetch_makehuman.py                 # 只补缺的
    python tools/fetch_makehuman.py --force         # 全部重下
    python tools/fetch_makehuman.py --endpoint https://huggingface.co

国内默认走 hf-mirror.com，直连 huggingface.co 常常 TLS 重置。
没有第三方依赖，只用标准库。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

REPO = "longxianshen/anima-role-ref-kv-models"
REPO_PREFIX = "tools/_vnccs_data/CharacterData/makehuman"
DEFAULT_ENDPOINT = "https://hf-mirror.com"

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "_vnccs_data", "CharacterData", "makehuman")

UA = {"User-Agent": "arkv-fetch-makehuman/1.0"}


def _get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=timeout)


def list_remote(endpoint):
    """列出镜像仓库里本目录下的全部文件，返回 [(仓库内路径, 字节数)]。"""
    files = []
    url = f"{endpoint.rstrip('/')}/api/models/{REPO}/tree/main/{REPO_PREFIX}?recursive=true"
    while url:
        with _get(url) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            link = resp.headers.get("Link") or ""
        for item in data:
            if item.get("type") != "file":
                continue
            files.append((item["path"], int(item.get("size") or 0)))
        # 分页：Link: <...?cursor=xxx>; rel="next"
        url = None
        if 'rel="next"' in link:
            start = link.find("<") + 1
            end = link.find(">")
            if 0 < start < end:
                url = link[start:end]
    return files


def download(endpoint, repo_path, size, dest, label):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    url = f"{endpoint.rstrip('/')}/{REPO}/resolve/main/{urllib.parse.quote(repo_path)}"
    with _get(url, timeout=120) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    got = os.path.getsize(tmp)
    if size and got != size:
        os.remove(tmp)
        raise RuntimeError(f"大小不符 {label}: 拿到 {got}，应为 {size}")
    os.replace(tmp, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=os.environ.get("ARKV_HF_ENDPOINT", DEFAULT_ENDPOINT))
    ap.add_argument("--force", action="store_true", help="忽略本地已有文件，全部重下")
    args = ap.parse_args()
    endpoint = args.endpoint.rstrip("/")

    print(f"[fetch] 目标目录 {TARGET}")
    print(f"[fetch] 数据源   {endpoint}/{REPO}")
    try:
        remote = list_remote(endpoint)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        print(f"[fetch] 列目录失败（{exc}）。网络不通可以换 --endpoint https://huggingface.co 再试")
        return 1
    if not remote:
        print("[fetch] 远端没有找到任何文件，检查仓库名或路径前缀")
        return 1

    total = sum(size for _, size in remote)
    print(f"[fetch] 远端 {len(remote)} 个文件，共 {total / 1e6:.1f} MB")

    need = []
    for repo_path, size in remote:
        rel = repo_path[len(REPO_PREFIX):].lstrip("/")
        dest = os.path.join(TARGET, rel.replace("/", os.sep))
        if not args.force and os.path.isfile(dest) and (not size or os.path.getsize(dest) == size):
            continue
        need.append((repo_path, size, dest, rel))

    if not need:
        print("[fetch] 本地已完整，无需下载")
        return 0

    print(f"[fetch] 需要下载 {len(need)} 个文件")
    done_bytes = 0
    for idx, (repo_path, size, dest, rel) in enumerate(need, 1):
        try:
            download(endpoint, repo_path, size, dest, rel)
        except Exception as exc:
            print(f"[fetch] 失败 {rel}: {type(exc).__name__}: {exc}")
            return 1
        done_bytes += size
        if idx % 50 == 0 or idx == len(need):
            print(f"[fetch] {idx}/{len(need)}  {done_bytes / 1e6:.1f} MB")

    print(f"[fetch] 完成，{len(need)} 个文件落到 {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())