#!/usr/bin/env python
"""把分发包挂到 GitHub Release（附件形式，不写进 git 历史）。

    set GITHUB_TOKEN=ghp_xxx
    python tools/publish_release.py --tag v0.4.0 --notes-file RELEASE_NOTES.md

    # 已存在同名 release 时只补传附件
    python tools/publish_release.py --tag v0.4.0 --asset dist/xxx.zip

依赖：标准库 + 环境变量里的 token（需要 repo 权限）。
"""

from __future__ import annotations

import argparse
import glob
import json
import mimetypes
import os
import sys
import urllib.request

OWNER = "373AA"
REPO = "anima-role-ref-kv-forge"
API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"


def call(method, url, token, data=None, content_type="application/json", raw=False):
    headers = {
        "Authorization": f"token {token}",
        "User-Agent": "arkv-publish",
        "Accept": "application/vnd.github+json",
    }
    body = None
    if data is not None:
        if raw:
            body = data
            headers["Content-Type"] = content_type
        else:
            body = json.dumps(data).encode("utf-8")
            headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8") or "{}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--target", default="feat/core-swap-morph", help="release 指向的分支/commit")
    ap.add_argument("--name", default="", help="release 标题，默认用 tag")
    ap.add_argument("--notes-file", default="", help="发布说明 markdown 文件")
    ap.add_argument("--asset", action="append", default=[], help="要上传的附件，可重复；默认 dist/*.zip 和 *.sha256")
    ap.add_argument("--prerelease", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        raise SystemExit("缺 GITHUB_TOKEN 环境变量（需要 repo 权限）")

    notes = ""
    if args.notes_file and os.path.isfile(args.notes_file):
        with open(args.notes_file, "r", encoding="utf-8") as f:
            notes = f.read()

    assets = args.asset or sorted(glob.glob(os.path.join("dist", "*.zip")) + glob.glob(os.path.join("dist", "*.sha256")))
    if not assets:
        raise SystemExit("没有可上传的附件（先跑 tools/make_dist.py）")

    rel_url = f"{API}/repos/{OWNER}/{REPO}/releases/tags/{args.tag}"
    try:
        rel = call("GET", rel_url, token)
        print(f"release 已存在：{rel['html_url']}")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        rel = call("POST", f"{API}/repos/{OWNER}/{REPO}/releases", token, data={
            "tag_name": args.tag,
            "target_commitish": args.target,
            "name": args.name or f"{REPO} {args.tag}",
            "body": notes,
            "prerelease": args.prerelease,
        })
        print(f"release 已创建：{rel['html_url']}")

    existing = {a["name"] for a in rel.get("assets", [])}
    for path in assets:
        if not os.path.isfile(path):
            print(f"跳过不存在的附件：{path}")
            continue
        name = os.path.basename(path)
        if name in existing:
            print(f"已存在，跳过：{name}")
            continue
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            payload = f.read()
        up = call("POST", f"{UPLOADS}/repos/{OWNER}/{REPO}/releases/{rel['id']}/assets?name={name}",
                  token, data=payload, content_type=ctype, raw=True)
        print(f"已上传：{up['name']}  {up['size']/1048576:.1f} MB  {up['browser_download_url']}")

    print("完成。")


if __name__ == "__main__":
    main()