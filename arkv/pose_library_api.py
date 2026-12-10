"""Pose Studio 姿势库（本地文件版）。

上游用 Git 仓库托管姿势集，这里退化成两个目录：
  builtin —— 随插件分发的 16 条姿势（client/pose3d/poses，含 index.json 与 webp 缩略图）
  user    —— 用户在界面里「保存姿势」时落到 arkv/pose_library/

对外结构与 ComfyUI 版保持一致，前端 renderLibrary() 不需要改动。
"""

from __future__ import annotations

import base64
import json
import os
import re
import time

BUILTIN_REPO = "builtin"
USER_REPO = "local_user_poses"

_SAFE = re.compile(r"[^\w\u4e00-\u9fa5 \-]+")


def _base_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def builtin_dir() -> str:
    return os.path.join(_base_dir(), "client", "pose3d", "poses")


def user_dir() -> str:
    path = os.path.join(_base_dir(), "pose_library")
    os.makedirs(path, exist_ok=True)
    return path


def _safe_name(name: str) -> str:
    name = str(name or "").strip()
    name = _SAFE.sub("_", name)
    return name[:80] or "pose"


def _builtin_entries() -> list:
    index_path = os.path.join(builtin_dir(), "index.json")
    if not os.path.isfile(index_path):
        return []
    try:
        with open(index_path, "r", encoding="utf-8") as fh:
            items = json.load(fh)
    except Exception:
        return []
    out = []
    for item in items or []:
        name = item.get("name") or item.get("id")
        if not name:
            continue
        thumb = item.get("thumb") or ""
        thumb_path = os.path.join(builtin_dir(), os.path.basename(thumb)) if thumb else ""
        out.append(
            {
                "name": name,
                "id": "%s:%s" % (BUILTIN_REPO, item.get("id") or name),
                "repository": BUILTIN_REPO,
                "category": item.get("cat") or "Uncategorized",
                "tags": [],
                "thumbnail": item.get("thumb"),
                "has_preview": bool(thumb_path) and os.path.isfile(thumb_path),
                "source": item.get("json"),
            }
        )
    return out


def _user_entries() -> list:
    out = []
    root = user_dir()
    for entry in sorted(os.listdir(root)):
        if not entry.lower().endswith(".json"):
            continue
        path = os.path.join(root, entry)
        meta = {}
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            meta = payload.get("_library") or {}
        except Exception:
            payload = {}
        # 条目旁若有同名图片（存姿势时截的白模缩略图），就当作预览图
        stem = os.path.splitext(entry)[0]
        thumb_name = None
        for ext in ("png", "webp", "jpg"):
            if os.path.isfile(os.path.join(root, stem + "." + ext)):
                thumb_name = stem + "." + ext
                break
        out.append(
            {
                "name": stem,
                "id": "%s:%s" % (USER_REPO, entry),
                "repository": USER_REPO,
                "category": meta.get("category") or "Uncategorized",
                "tags": meta.get("tags") or [],
                "thumbnail": thumb_name,
                "has_preview": bool(thumb_name),
                "source": None,
                "mtime": os.path.getmtime(path),
            }
        )
    return out


def list_poses() -> dict:
    poses = _builtin_entries() + _user_entries()
    return {"status": "success", "poses": poses, "total": len(poses)}


def _resolve(name: str, repository: str = "", category: str = ""):
    """按 name（+repository）定位到磁盘上的姿势 JSON。"""
    name = str(name or "").strip()
    repo = str(repository or "").strip()

    if repo in ("", BUILTIN_REPO):
        for item in _builtin_entries():
            if item["name"] == name:
                rel = item.get("source") or ""
                candidate = os.path.join(builtin_dir(), os.path.basename(rel))
                if os.path.isfile(candidate):
                    return candidate
    if repo in ("", USER_REPO):
        candidate = os.path.join(user_dir(), _safe_name(name) + ".json")
        if os.path.isfile(candidate):
            return candidate
    return None


def read_pose(name: str, repository: str = "", category: str = "") -> dict:
    path = _resolve(name, repository, category)
    if not path:
        return {"status": "error", "message": "姿势不存在：%s" % name}
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    data.pop("_library", None)
    # 前端 loadFromLibrary 读的是 data.pose，这里按上游结构包一层
    return {"pose": data, "status": "success"}


def preview_path(name: str, repository: str = "") -> str | None:
    name = str(name or "").strip()
    target = None
    for item in _builtin_entries():
        if item["name"] == name:
            target = item.get("thumbnail")
            break
    if target:
        path = os.path.join(builtin_dir(), os.path.basename(target))
        if os.path.isfile(path):
            return path
    # 用户保存的姿势：优先同名图片，其次退回同名 webp
    stem = _safe_name(name)
    for ext in ("png", "webp", "jpg"):
        candidate = os.path.join(user_dir(), stem + "." + ext)
        if os.path.isfile(candidate):
            return candidate
    return None


def save_pose(payload: dict) -> dict:
    name = _safe_name(payload.get("name") or "pose_%d" % int(time.time()))
    data = payload.get("data")
    if not isinstance(data, dict):
        data = {k: v for k, v in payload.items() if k not in {"name", "category", "tags", "repository"}}
    meta = {
        "category": payload.get("category") or "Uncategorized",
        "tags": payload.get("tags") or [],
        "repository": USER_REPO,
        "saved_at": int(time.time()),
    }

    # 可选缩略图：前端把当前视图截成 dataURL 一起传过来，落成同名图片，
    # 姿势库面板就能显示预览而不是 🦴。
    thumb = payload.get("thumb")
    if isinstance(thumb, str) and thumb.startswith("data:image/") and "," in thumb:
        try:
            head, b64 = thumb.split(",", 1)
            ext = "png"
            if "webp" in head:
                ext = "webp"
            elif "jpeg" in head or "jpg" in head:
                ext = "jpg"
            thumb_name = "%s.%s" % (name, ext)
            with open(os.path.join(user_dir(), thumb_name), "wb") as fh:
                fh.write(base64.b64decode(b64))
            meta["thumb"] = thumb_name
        except Exception:
            meta.pop("thumb", None)

    data["_library"] = meta
    path = os.path.join(user_dir(), name + ".json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    return {"status": "success", "name": name, "path": path}


def delete_pose(name: str, repository: str = "") -> dict:
    if str(repository or "") == BUILTIN_REPO:
        return {"status": "error", "message": "内置姿势不可删除"}
    path = os.path.join(user_dir(), _safe_name(name) + ".json")
    if os.path.isfile(path):
        os.remove(path)
        stem = os.path.splitext(path)[0]
        for ext in ("png", "webp", "jpg"):
            thumb = "%s.%s" % (stem, ext)
            if os.path.isfile(thumb):
                try:
                    os.remove(thumb)
                except Exception:
                    pass
        return {"status": "success"}
    return {"status": "error", "message": "姿势不存在：%s" % name}


def list_repositories() -> dict:
    builtin = {
        "repo_id": BUILTIN_REPO,
        "name": "内置姿势库",
        "url": "",
        "enabled": True,
        "kind": "builtin",
        "pose_count": len(_builtin_entries()),
    }
    local = {
        "repo_id": USER_REPO,
        "name": "我的姿势",
        "url": "",
        "enabled": True,
        "kind": "local",
        "pose_count": len(_user_entries()),
    }
    return {"status": "success", "repositories": [builtin, local], "local_repository": local}