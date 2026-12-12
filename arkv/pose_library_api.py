"""Pose Studio 姿势库（多仓库版）。

四条来源并存：
  builtin    —— 随插件分发的 16 条姿势（client/pose3d/poses）
  local      —— 用户在界面里「保存姿势」时落到 arkv/pose_library/
  hf         —— Hugging Face 数据集仓库（owner/name），下载到 arkv/pose_library/repos/
  folder     —— 本机任意文件夹，只读引用，不复制文件

仓库配置落 arkv/pose_library/repositories.json（该目录已在 .gitignore 里）。
对外字段按 ComfyUI 上游 Pose Studio 的形状给，前端 renderPoseRepositorySettings 无需改结构。
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import threading
import time
import uuid

BUILTIN_REPO = "builtin"
USER_REPO = "local_user_poses"

DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
AUTO_REFRESH_INTERVAL = 3 * 3600  # 普通刷新：距上次检查超过 3 小时才拉
AUTO_REFRESH_MIN_GAP = 600        # force 刷新（开面板时）也至少隔 10 分钟
TSK_TTL = 900                     # 任务记录保留 15 分钟

POSE_EXTS = (".json",)
THUMB_EXTS = (".webp", ".png", ".jpg", ".jpeg")
UPLOAD_EXTS = (".json", ".webp", ".png", ".jpg", ".jpeg")

_SAFE = re.compile(r"[^\w\u4e00-\u9fa5 \-]+")

_CFG_LOCK = threading.RLock()
_SYNC_LOCK = threading.Lock()
_TASKS = {}
_TASK_LOCK = threading.RLock()


# ---------------------------------------------------------------- 路径与配置
def _base_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def builtin_dir() -> str:
    return os.path.join(_base_dir(), "client", "pose3d", "poses")


def user_dir() -> str:
    path = os.path.join(_base_dir(), "pose_library")
    os.makedirs(path, exist_ok=True)
    return path


def repos_dir() -> str:
    path = os.path.join(user_dir(), "repos")
    os.makedirs(path, exist_ok=True)
    return path


def config_path() -> str:
    return os.path.join(user_dir(), "repositories.json")


def _default_config() -> dict:
    return {
        "repositories": [],
        "hf_token": "",
        "hf_endpoint": DEFAULT_HF_ENDPOINT,
        "hf_proxy": "",
        "publish": {},
    }


def _load_config() -> dict:
    with _CFG_LOCK:
        cfg = {}
        try:
            with open(config_path(), "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
        except Exception:
            cfg = {}
        if not isinstance(cfg, dict):
            cfg = {}
        base = _default_config()
        base.update({k: v for k, v in cfg.items() if v is not None})
        if not isinstance(base.get("repositories"), list):
            base["repositories"] = []
        if not isinstance(base.get("publish"), dict):
            base["publish"] = {}
        return base


def _save_config(cfg: dict) -> None:
    with _CFG_LOCK:
        path = config_path()
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)


def _seed_repos(cfg: dict) -> list:
    """保证 builtin / local 两条固定仓库在列表里，且 kind 不被改坏。"""
    repos = cfg.get("repositories") or []
    fixed = {
        BUILTIN_REPO: {"repo_id": BUILTIN_REPO, "title": "内置姿势库", "kind": "builtin", "source": ""},
        USER_REPO: {"repo_id": USER_REPO, "title": "我的姿势", "kind": "local", "source": ""},
    }
    seen = {}
    cleaned = []
    for repo in repos:
        if not isinstance(repo, dict):
            continue
        rid = str(repo.get("repo_id") or "").strip()
        if not rid or rid in seen:
            continue
        seen[rid] = True
        if rid in fixed:
            repo = {**repo, **{k: v for k, v in fixed[rid].items() if k in ("title", "kind", "source")}}
        repo.setdefault("enabled", True)
        cleaned.append(repo)
    for rid in (USER_REPO, BUILTIN_REPO):
        if rid not in seen:
            cleaned.insert(0 if rid == BUILTIN_REPO else 1, dict(fixed[rid], enabled=True))
    # builtin 永远第一
    cleaned.sort(key=lambda r: 0 if r.get("repo_id") == BUILTIN_REPO else (1 if r.get("repo_id") == USER_REPO else 2))
    cfg["repositories"] = cleaned
    return cleaned


def _find_repo(cfg: dict, repo_id: str):
    for repo in _seed_repos(cfg):
        if repo.get("repo_id") == repo_id:
            return repo
    return None


def _slug(text: str) -> str:
    text = _SAFE.sub("_", str(text or "").strip())
    return text.strip("_")[:100] or "repo"


def _unique_repo_id(cfg: dict, base: str) -> str:
    taken = {r.get("repo_id") for r in cfg.get("repositories") or []}
    candidate = base
    n = 2
    while candidate in taken:
        candidate = "%s_%d" % (base, n)
        n += 1
    return candidate


def repo_root(repo: dict) -> str:
    kind = repo.get("kind")
    if kind == "builtin":
        return builtin_dir()
    if kind == "local":
        return user_dir()
    if kind == "folder":
        return str(repo.get("source") or "")
    return os.path.join(repos_dir(), str(repo.get("repo_id") or ""))


# ---------------------------------------------------------------- 任务进度
def _prune_tasks() -> None:
    now = time.time()
    for key in [k for k, v in _TASKS.items() if now - float(v.get("updated") or 0) > TSK_TTL]:
        _TASKS.pop(key, None)


def _task_new(task_id: str = "") -> str:
    with _TASK_LOCK:
        tid = str(task_id or "").strip() or uuid.uuid4().hex
        _TASKS[tid] = {
            "status": "running",
            "progress": 0,
            "message": "准备中…",
            "updated": time.time(),
            "started": time.time(),
        }
        _prune_tasks()
        return tid


def _task_set(task_id: str, **fields) -> None:
    with _TASK_LOCK:
        task = _TASKS.get(task_id)
        if not task:
            return
        task.update(fields)
        task["updated"] = time.time()


def get_task(task_id: str) -> dict | None:
    with _TASK_LOCK:
        _prune_tasks()
        task = _TASKS.get(task_id)
        return dict(task) if task else None


# ---------------------------------------------------------------- 扫描
def _read_json(path: str):
    try:
        if os.path.getsize(path) > 4 * 1024 * 1024:
            return None
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _index_items(root: str) -> list:
    """root/index.json 里的条目（可选文件，格式兼容几种写法）。"""
    data = _read_json(os.path.join(root, "index.json"))
    if isinstance(data, dict):
        for key in ("poses", "items", "entries"):
            if isinstance(data.get(key), list):
                return data[key]
        return [{"name": k, **(v if isinstance(v, dict) else {})} for k, v in data.items()]
    if isinstance(data, list):
        return data
    return []


def _resolve_under(root: str, rel: str) -> str | None:
    """index.json 里的路径可能带目录前缀（如 poses/xxx.json），按 basename 兜底。"""
    rel = str(rel or "").strip().strip('"').lstrip("/\\")
    if not rel:
        return None
    candidate = os.path.join(root, rel)
    if os.path.isfile(candidate):
        return candidate
    candidate = os.path.join(root, os.path.basename(rel))
    if os.path.isfile(candidate):
        return candidate
    return None


def _entry_from_index(item: dict, root: str, repo_id: str, default_cat: str) -> dict | None:
    if not isinstance(item, dict):
        return None
    name = item.get("name") or item.get("id")
    if not name:
        return None
    rel = item.get("json") or item.get("file") or item.get("path") or ""
    path = _resolve_under(root, rel) or _resolve_under(root, str(name) + ".json")
    folder = os.path.dirname(path) if path else root
    thumb = item.get("thumb") or item.get("thumbnail") or ""
    thumb_path = _resolve_under(root, thumb) if thumb else None
    if not thumb_path:
        for ext in THUMB_EXTS:
            cand = os.path.join(folder, str(name) + ext)
            if os.path.isfile(cand):
                thumb_path = cand
                thumb = os.path.basename(cand)
                break
    source = os.path.relpath(path, root) if path else (str(rel) or None)
    return {
        "name": str(name),
        "id": "%s:%s" % (repo_id, item.get("id") or source or name),
        "repository": repo_id,
        "category": str(item.get("cat") or item.get("category") or default_cat),
        "tags": item.get("tags") if isinstance(item.get("tags"), list) else [],
        "thumbnail": os.path.basename(str(thumb)) if thumb else None,
        "has_preview": bool(thumb_path) and os.path.isfile(thumb_path),
        "source": source,
        "preview_mtime": int(os.path.getmtime(path)) if path and os.path.isfile(path) else 0,
    }


def _scan_dir(root: str, repo_id: str) -> list:
    """扫描一个仓库目录：优先 index.json，其余 *.json 逐个当姿势。"""
    if not root or not os.path.isdir(root):
        return []
    out = []
    covered = set()
    for item in _index_items(root):
        entry = _entry_from_index(item, root, repo_id, "Uncategorized")
        if not entry:
            continue
        if entry.get("source"):
            covered.add(os.path.normcase(os.path.join(root, entry["source"])))
        out.append(entry)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"]
        rel_dir = os.path.relpath(dirpath, root)
        category = "Uncategorized" if rel_dir in (".", "") else rel_dir.split(os.sep)[0]
        for fn in filenames:
            if not fn.lower().endswith(".json") or fn.lower() == "index.json":
                continue
            full = os.path.join(dirpath, fn)
            if os.path.normcase(full) in covered:
                continue
            stem = os.path.splitext(fn)[0]
            meta = {}
            payload = _read_json(full)
            if isinstance(payload, dict):
                meta = payload.get("_library") or {}
                pose = payload.get("pose")
                if isinstance(pose, dict) and isinstance(pose.get("_library"), dict):
                    meta = pose["_library"]
            thumb_name = None
            exact_thumb = None
            for ext in THUMB_EXTS:
                cand = os.path.join(dirpath, stem + ext)
                if os.path.isfile(cand):
                    exact_thumb = cand
                    break
            cat = meta.get("category") or category
            if exact_thumb:
                thumb_name = os.path.basename(exact_thumb)
            thumb_dir = os.path.dirname(exact_thumb) if exact_thumb else dirpath
            out.append(
                {
                    "name": stem,
                    "id": "%s:%s" % (repo_id, os.path.relpath(full, root)),
                    "repository": repo_id,
                    "category": str(cat),
                    "tags": meta.get("tags") if isinstance(meta.get("tags"), list) else [],
                    "thumbnail": thumb_name,
                    "has_preview": bool(exact_thumb),
                    "source": os.path.relpath(full, root),
                    "preview_mtime": int(os.path.getmtime(full)),
                    "_thumb_dir": thumb_dir,
                }
            )
    return out


def _builtin_entries() -> list:
    out = _scan_dir(builtin_dir(), BUILTIN_REPO)
    for entry in out:
        entry["category"] = entry.get("category") or "Uncategorized"
    return out


def _user_entries() -> list:
    out = []
    root = user_dir()
    for entry in sorted(os.listdir(root)):
        if not entry.lower().endswith(".json") or entry in ("repositories.json", os.path.basename(config_path())):
            continue
        path = os.path.join(root, entry)
        payload = _read_json(path)
        meta = payload.get("_library") if isinstance(payload, dict) else {}
        if not isinstance(meta, dict):
            meta = {}
        stem = os.path.splitext(entry)[0]
        thumb_name = None
        for ext in THUMB_EXTS:
            if os.path.isfile(os.path.join(root, stem + ext)):
                thumb_name = stem + ext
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
                "preview_mtime": int(os.path.getmtime(path)),
            }
        )
    return out


def _repo_entries(repo: dict) -> list:
    kind = repo.get("kind")
    if kind == "builtin":
        return _builtin_entries()
    if kind == "local":
        return _user_entries()
    return _scan_dir(repo_root(repo), str(repo.get("repo_id")))


def list_poses() -> dict:
    cfg = _load_config()
    repos = _seed_repos(cfg)
    poses = []
    for repo in repos:
        if not repo.get("enabled", True):
            continue
        try:
            poses.extend(_repo_entries(repo))
        except Exception:
            continue
    for pose in poses:
        pose.pop("_thumb_dir", None)
    return {"status": "success", "poses": poses, "total": len(poses)}


def _index_map(root: str) -> dict:
    """index.json：名字 → 磁盘上的绝对路径。"""
    mapping = {}
    for item in _index_items(root):
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("id")
        rel = item.get("json") or item.get("file") or item.get("path") or ""
        if not name:
            continue
        path = _resolve_under(root, rel) or _resolve_under(root, str(name) + ".json")
        if path:
            mapping[str(name)] = path
    return mapping


def _find_pose_file(root: str, name: str) -> str | None:
    if not root or not os.path.isdir(root):
        return None
    mapping = _index_map(root)
    if name in mapping:
        return mapping[name]
    direct = os.path.join(root, name + ".json")
    if os.path.isfile(direct):
        return direct
    target = name + ".json"
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        if target in filenames:
            return os.path.join(dirpath, target)
    return None


def _candidate_repos(repository: str = "") -> list:
    cfg = _load_config()
    repos = _seed_repos(cfg)
    repo_id = str(repository or "").strip()
    if repo_id:
        repo = _find_repo(cfg, repo_id)
        return [repo] if repo else []
    # 未指定仓库：内置 → 我的 → 其余启用的
    return [r for r in repos]


def _resolve(name: str, repository: str = "", category: str = ""):
    name = str(name or "").strip()
    if not name:
        return None
    for repo in _candidate_repos(repository):
        if not repo:
            continue
        try:
            path = _find_pose_file(repo_root(repo), name)
        except Exception:
            path = None
        if path:
            return path
    return None


def read_pose(name: str, repository: str = "", category: str = "") -> dict:
    path = _resolve(name, repository, category)
    if not path:
        return {"status": "error", "message": "姿势不存在：%s" % name}
    data = _read_json(path)
    if not isinstance(data, dict):
        return {"status": "error", "message": "姿势文件损坏：%s" % os.path.basename(path)}
    data.pop("_library", None)
    return {"pose": data, "status": "success"}


def preview_path(name: str, repository: str = "", category: str = "") -> str | None:
    name = str(name or "").strip()
    for repo in _candidate_repos(repository):
        if not repo:
            continue
        root = repo_root(repo)
        if not root or not os.path.isdir(root):
            continue
        for item in _index_items(root):
            if not isinstance(item, dict):
                continue
            if str(item.get("name") or item.get("id") or "") != name:
                continue
            thumb = item.get("thumb") or item.get("thumbnail") or ""
            if thumb and not str(thumb).lower().startswith("data:"):
                thumb_path = _resolve_under(root, thumb)
                if thumb_path and os.path.isfile(thumb_path):
                    return thumb_path
            break
        pose_file = _find_pose_file(root, name)
        thumb_dir = os.path.dirname(pose_file) if pose_file else root
        for ext in THUMB_EXTS:
            cand = os.path.join(thumb_dir, name + ext)
            if os.path.isfile(cand):
                return cand
    return None


# ---------------------------------------------------------------- 保存 / 删除
def _safe_name(name: str) -> str:
    name = str(name or "").strip()
    name = _SAFE.sub("_", name)
    return name[:80] or "pose"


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
    repo_id = str(repository or "").strip()
    if repo_id and repo_id != USER_REPO:
        repo = _find_repo(_load_config(), repo_id)
        kind = (repo or {}).get("kind")
        if kind in ("builtin", "hf", "folder"):
            return {"status": "error", "message": "不是「我的姿势」里的条目，不能删除"}
    path = os.path.join(user_dir(), _safe_name(name) + ".json")
    if os.path.isfile(path):
        os.remove(path)
        stem = os.path.splitext(path)[0]
        for ext in THUMB_EXTS:
            thumb = "%s%s" % (stem, ext)
            if os.path.isfile(thumb):
                try:
                    os.remove(thumb)
                except Exception:
                    pass
        return {"status": "success"}
    return {"status": "error", "message": "姿势不存在：%s" % name}


# ---------------------------------------------------------------- 仓库摘要
def _repo_summary(repo: dict) -> dict:
    kind = repo.get("kind") or "folder"
    try:
        count = len(_repo_entries(repo))
    except Exception:
        count = 0
    status = repo.get("status") or ("ready" if kind in ("builtin", "local") else "not checked")
    return {
        "repo_id": repo.get("repo_id"),
        "title": repo.get("title") or repo.get("repo_id"),
        "kind": kind,
        "source": repo.get("source") or "",
        "enabled": bool(repo.get("enabled", True)),
        "builtin": kind in ("builtin", "local"),
        "status": status,
        "last_error": repo.get("last_error") or "",
        "last_checked": float(repo.get("last_checked") or 0),
        "downloaded_count": int(repo.get("downloaded_count") or 0),
        "skipped_count": int(repo.get("skipped_count") or 0),
        "removed_count": int(repo.get("removed_count") or 0),
        "pose_count": count,
        "url": repo.get("source") or "",
    }


def _local_repo_payload(cfg: dict) -> dict:
    publish = cfg.get("publish") or {}
    return {
        "repo_id": USER_REPO,
        "title": "我的姿势",
        "kind": "local",
        "enabled": True,
        "builtin": True,
        "pose_count": len(_user_entries()),
        "publish_repo_id": publish.get("repo_id") or "",
        "has_hf_token": bool(cfg.get("hf_token")),
        "last_publish": float(publish.get("last_publish") or 0),
        "last_publish_result": publish.get("last_result") or {},
        "hf_endpoint": cfg.get("hf_endpoint") or DEFAULT_HF_ENDPOINT,
    }


def list_repositories() -> dict:
    cfg = _load_config()
    repos = _seed_repos(cfg)
    return {
        "status": "success",
        "repositories": [_repo_summary(r) for r in repos],
        "local_repository": _local_repo_payload(cfg),
        "hf_token_set": bool(cfg.get("hf_token")),
        "hf_endpoint": cfg.get("hf_endpoint") or DEFAULT_HF_ENDPOINT,
    }


def _repositories_payload() -> dict:
    return list_repositories()


# ---------------------------------------------------------------- Hugging Face
def _apply_hf_env(cfg: dict, token: str = "") -> str:
    """HF_ENDPOINT 必须同时写环境变量和 constants，否则已 import 过的 huggingface_hub 仍打 huggingface.co。"""
    endpoint = str(cfg.get("hf_endpoint") or DEFAULT_HF_ENDPOINT).rstrip("/")
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
        try:
            import huggingface_hub.constants as hf_constants

            for name in ("ENDPOINT", "HF_ENDPOINT"):
                if hasattr(hf_constants, name):
                    setattr(hf_constants, name, endpoint)
            try:
                import huggingface_hub.hf_api as hf_api_module

                if hasattr(hf_api_module, "ENDPOINT"):
                    setattr(hf_api_module, "ENDPOINT", endpoint)
            except Exception:
                pass
        except Exception:
            pass
    proxy = str(cfg.get("hf_proxy") or "").strip()
    if proxy:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ[key] = proxy
    if token:
        os.environ["HF_TOKEN"] = token
    return endpoint


def _hf_api(cfg: dict, token: str = ""):
    endpoint = _apply_hf_env(cfg, token)
    from huggingface_hub import HfApi

    return HfApi(endpoint=endpoint, token=(token or cfg.get("hf_token") or None))


def _hf_headers(cfg: dict, token: str = "") -> dict:
    tok = str(token or cfg.get("hf_token") or "").strip()
    headers = {"User-Agent": "arkv-pose-library/1.0"}
    if tok:
        headers["Authorization"] = "Bearer " + tok
    return headers


def _hf_proxies(cfg: dict) -> dict | None:
    proxy = str(cfg.get("hf_proxy") or "").strip()
    if not proxy:
        return None
    return {"http": proxy, "https": proxy}


def _hf_manifest(repo_id: str, cfg: dict, token: str = "") -> dict:
    """仓库里我们关心的文件 → 字节数（走 /api/datasets 目录树，不依赖 huggingface_hub）。"""
    import requests

    endpoint = _apply_hf_env(cfg, token)
    url = "%s/api/datasets/%s/tree/main?recursive=True&expand=True" % (endpoint, repo_id)
    resp = requests.get(url, headers=_hf_headers(cfg, token), proxies=_hf_proxies(cfg), timeout=45)
    if resp.status_code in (401, 403):
        raise RuntimeError("仓库需要授权（HTTP %d），请在设置里填 HF token" % resp.status_code)
    if resp.status_code == 404:
        raise RuntimeError("仓库不存在：%s" % repo_id)
    resp.raise_for_status()
    items = resp.json()
    manifest = {}
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        path = str(item.get("path") or "")
        if not path.lower().endswith(UPLOAD_EXTS):
            continue
        size = item.get("size")
        manifest[path] = int(size) if size is not None else None
    return manifest


def _hf_download_file(repo_id: str, path: str, dest: str, cfg: dict, token: str = "") -> None:
    import requests

    endpoint = _apply_hf_env(cfg, token)
    from urllib.parse import quote

    rel = "/".join(quote(part) for part in str(path).split("/"))
    url = "%s/datasets/%s/resolve/main/%s" % (endpoint, repo_id, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with requests.get(url, headers=_hf_headers(cfg, token), proxies=_hf_proxies(cfg), timeout=120, stream=True) as resp:
        if resp.status_code in (401, 403):
            raise RuntimeError("下载被拒（HTTP %d），检查 token 权限" % resp.status_code)
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=262144):
                if chunk:
                    fh.write(chunk)
    os.replace(tmp, dest)


def _count_files(root: str) -> int:
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        total += len(filenames)
    return total


def _sync_hf_repo(repo: dict, cfg: dict, task_id: str, base: int, span: int) -> None:
    repo_id = str(repo.get("repo_id"))
    source = str(repo.get("source") or "")
    dest = repo_root(repo)
    os.makedirs(dest, exist_ok=True)

    _task_set(task_id, progress=base + 2, message="读取仓库文件列表：%s" % source)
    manifest = _hf_manifest(source, cfg)
    if not manifest:
        raise RuntimeError("仓库里没有 .json / 图片文件")

    items = sorted(manifest.items())
    downloaded = skipped = 0
    total = max(1, len(items))
    for index, (path, size) in enumerate(items, start=1):
        target = os.path.join(dest, path)
        local_ok = False
        if os.path.isfile(target):
            local_size = os.path.getsize(target)
            local_ok = size is None or int(size) == int(local_size)
        if local_ok:
            skipped += 1
        else:
            _task_set(
                task_id,
                progress=base + int(span * index / total),
                message="下载 %s" % path,
                current_file=path,
                file_index=index,
                total_files=total,
            )
            _hf_download_file(source, path, target, cfg)
            downloaded += 1

    removed = 0
    keep = {str(p).replace("\\", "/").lower() for p in manifest}
    for dirpath, dirnames, filenames in os.walk(dest):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            if not fn.lower().endswith(UPLOAD_EXTS):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, dest).replace("\\", "/")
            if rel.lower() not in keep:
                try:
                    os.remove(full)
                    removed += 1
                except Exception:
                    pass

    repo["downloaded_count"] = downloaded
    repo["skipped_count"] = skipped
    repo["removed_count"] = removed
    repo["pose_count"] = len(_scan_dir(dest, repo_id))


def _sync_repo(repo: dict, task_id: str, base: int, span: int) -> dict:
    cfg = _load_config()
    kind = repo.get("kind")
    try:
        if kind == "folder":
            source = str(repo.get("source") or "")
            if not os.path.isdir(source):
                raise RuntimeError("文件夹不存在：%s" % source)
            _task_set(task_id, progress=base + span, message="扫描文件夹：%s" % source)
            repo["downloaded_count"] = repo["skipped_count"] = repo["removed_count"] = 0
            repo["pose_count"] = len(_scan_dir(source, str(repo.get("repo_id"))))
        elif kind == "hf":
            _sync_hf_repo(repo, cfg, task_id, base, span)
        else:
            repo["pose_count"] = len(_repo_entries(repo))
        repo["status"] = "success" if kind != "builtin" else "ready"
        repo["last_error"] = ""
        repo["last_checked"] = time.time()
    except Exception as exc:
        repo["status"] = "error"
        repo["last_error"] = str(exc)
        repo["last_checked"] = time.time()
    with _CFG_LOCK:
        saved = _load_config()
        target = _find_repo(saved, str(repo.get("repo_id")))
        if target is not None:
            for key in ("status", "last_error", "last_checked", "downloaded_count", "skipped_count", "removed_count", "pose_count"):
                if key in repo:
                    target[key] = repo[key]
        _save_config(saved)
    return repo


# ---------------------------------------------------------------- 仓库增删改
def add_repository(payload: dict) -> dict:
    raw = str(payload.get("repo_id") or payload.get("source") or "").strip().strip('"')
    if not raw:
        return {"status": "error", "error": "请填写 Hugging Face 仓库（owner/name）或本地文件夹路径"}
    cfg = _load_config()
    repos = _seed_repos(cfg)

    looks_path = (
        os.path.isdir(raw)
        or os.path.isabs(raw)
        or ("\\" in raw)
        or raw.startswith("~")
        or bool(re.match(r"^[A-Za-z]:", raw))
    )
    if looks_path:
        root = os.path.abspath(os.path.expanduser(raw))
        if not os.path.isdir(root):
            return {"status": "error", "error": "文件夹不存在：%s" % root}
        for repo in repos:
            if repo.get("kind") == "folder" and os.path.normcase(str(repo.get("source") or "")) == os.path.normcase(root):
                return {"status": "error", "error": "这个文件夹已经在列表里了"}
        base = _slug("folder_" + os.path.basename(root.rstrip("\\/")))
        folder_name = os.path.basename(root.rstrip("\\/")) or root
        repo = {
            "repo_id": _unique_repo_id(cfg, base),
            "title": "📁 " + folder_name,
            "kind": "folder",
            "source": root,
            "enabled": True,
            "status": "ready",
            "last_checked": time.time(),
        }
        repo["pose_count"] = len(_scan_dir(root, repo["repo_id"]))
        cfg["repositories"].append(repo)
        _save_config(cfg)
        return {**_repositories_payload(), "status": "success", "added": repo["repo_id"]}

    source = raw.replace("https://huggingface.co/datasets/", "").replace("https://hf-mirror.com/datasets/", "")
    source = source.strip("/")
    if "/" not in source:
        return {"status": "error", "error": "Hugging Face 仓库要写成 owner/name；本地文件夹请填完整路径"}
    for repo in repos:
        if repo.get("kind") == "hf" and str(repo.get("source") or "").lower() == source.lower():
            return {"status": "error", "error": "这个仓库已经在列表里了"}
    repo_id = _unique_repo_id(cfg, _slug("hf_" + source.replace("/", "__")))
    repo = {
        "repo_id": repo_id,
        "title": "🤗 " + source,
        "kind": "hf",
        "source": source,
        "enabled": True,
        "status": "not checked",
        "last_checked": 0,
    }
    cfg["repositories"].append(repo)
    _save_config(cfg)

    # 加完立刻在后台拉一次，界面上能看到进度条
    task_id = _task_new()
    synced = [repo]

    def worker():
        _task_set(task_id, progress=1, message="开始同步 %s" % source)
        for item in synced:
            _sync_repo(item, task_id, 1, 96)
        _task_set(task_id, status="success", progress=100, message="%s 同步完成" % source)

    threading.Thread(target=worker, daemon=True, name="arkv-hf-add").start()
    return {**_repositories_payload(), "status": "success", "added": repo_id, "task_id": task_id, "started": True, "running": True}


def toggle_repository(payload: dict) -> dict:
    repo_id = str(payload.get("repo_id") or "").strip()
    enabled = bool(payload.get("enabled"))
    cfg = _load_config()
    repo = _find_repo(cfg, repo_id)
    if not repo:
        return {"status": "error", "error": "仓库不存在：%s" % repo_id}
    repo["enabled"] = enabled
    _save_config(cfg)
    return {**_repositories_payload(), "status": "success", "repo_id": repo_id, "enabled": enabled}


def delete_repository(repo_id: str) -> dict:
    cfg = _load_config()
    repo = _find_repo(cfg, str(repo_id))
    if not repo:
        return {"status": "error", "error": "仓库不存在：%s" % repo_id}
    if repo.get("kind") in ("builtin", "local"):
        return {"status": "error", "error": "内置仓库只能停用，不能删除"}
    removed = 0
    if repo.get("kind") == "hf":
        root = repo_root(repo)
        if os.path.isdir(root):
            removed = _count_files(root)
            shutil.rmtree(root, ignore_errors=True)
    cfg["repositories"] = [r for r in cfg.get("repositories") or [] if r.get("repo_id") != repo_id]
    _save_config(cfg)
    return {**_repositories_payload(), "status": "success", "removed_count": removed}


def refresh_repositories(payload: dict) -> dict:
    task_id = _task_new(str(payload.get("task_id") or ""))
    repo_id = str(payload.get("repo_id") or "").strip()
    cfg = _load_config()
    if repo_id:
        targets = [_find_repo(cfg, repo_id)]
        if not targets[0]:
            _task_set(task_id, status="error", progress=100, message="仓库不存在：%s" % repo_id)
            return {"status": "error", "error": "仓库不存在：%s" % repo_id}
    else:
        targets = [r for r in _seed_repos(cfg) if r.get("enabled", True)]
    targets = [t for t in targets if t and t.get("kind") in ("hf", "folder", "builtin", "local")]
    if not _SYNC_LOCK.acquire(blocking=False):
        _task_set(task_id, status="error", progress=100, message="已有同步任务在跑，稍后再试")
        return {"status": "error", "error": "已有同步任务在跑，稍后再试"}
    refreshed = []
    try:
        span = max(4, int(96 / max(1, len(targets))))
        for index, repo in enumerate(targets):
            _task_set(task_id, progress=2 + index * span, message="同步 %s…" % (repo.get("title") or repo.get("repo_id")))
            refreshed.append(_repo_summary(_sync_repo(repo, task_id, 2 + index * span, span)))
        _task_set(
            task_id,
            status="success",
            progress=100,
            message="同步完成，共 %d 个仓库" % len(refreshed),
        )
    finally:
        _SYNC_LOCK.release()
    return {**_repositories_payload(), "status": "success", "task_id": task_id, "started": True, "running": False, "refreshed": refreshed}


def start_auto_refresh(payload: dict) -> dict:
    force = bool(payload.get("force"))
    cfg = _load_config()
    now = time.time()
    gap = AUTO_REFRESH_MIN_GAP if force else AUTO_REFRESH_INTERVAL
    due = []
    for repo in _seed_repos(cfg):
        if not repo.get("enabled", True):
            continue
        if repo.get("kind") not in ("hf", "folder"):
            continue
        if now - float(repo.get("last_checked") or 0) >= gap:
            due.append(repo)
    if not due:
        return {**_repositories_payload(), "status": "success", "started": False, "running": False}
    task_id = _task_new()

    def worker():
        try:
            _task_set(task_id, progress=1, message="后台刷新 %d 个仓库" % len(due))
            span = max(4, int(96 / len(due)))
            for index, repo in enumerate(due):
                _sync_repo(repo, task_id, 1 + index * span, span)
            _task_set(task_id, status="success", progress=100, message="后台刷新完成")
        except Exception as exc:  # pragma: no cover - 兜底
            _task_set(task_id, status="error", progress=100, message=str(exc))

    threading.Thread(target=worker, daemon=True, name="arkv-hf-auto").start()
    return {**_repositories_payload(), "status": "success", "task_id": task_id, "started": True, "running": True}


def update_config(payload: dict) -> dict:
    cfg = _load_config()
    if "hf_token" in payload:
        cfg["hf_token"] = str(payload.get("hf_token") or "").strip()
    if payload.get("clear_token"):
        cfg["hf_token"] = ""
    if "hf_endpoint" in payload:
        cfg["hf_endpoint"] = str(payload.get("hf_endpoint") or "").strip() or DEFAULT_HF_ENDPOINT
    if "hf_proxy" in payload:
        cfg["hf_proxy"] = str(payload.get("hf_proxy") or "").strip()
    _save_config(cfg)
    return {**_repositories_payload(), "status": "success"}


# ---------------------------------------------------------------- 发布到 HF
def publish_local(payload: dict) -> dict:
    task_id = _task_new(str(payload.get("task_id") or ""))
    cfg = _load_config()
    repo_id = str(payload.get("repo_id") or "").strip().strip("/")
    token = str(payload.get("hf_token") or "").strip() or str(cfg.get("hf_token") or "")
    try:
        if "/" not in repo_id:
            raise RuntimeError("仓库 id 要写成 owner/name")
        if not token:
            raise RuntimeError("缺少 Hugging Face token")
        _task_set(task_id, progress=3, message="连接 Hugging Face…")
        api = _hf_api(cfg, token)
        if payload.get("create"):
            _task_set(task_id, progress=6, message="创建数据集仓库 %s…" % repo_id)
            api.create_repo(
                repo_id,
                repo_type="dataset",
                private=bool(payload.get("private")),
                exist_ok=True,
            )
            try:
                api.update_repo_settings(repo_id=repo_id, repo_type="dataset", visibility="private" if payload.get("private") else "public")
            except Exception:
                pass
        who = api.whoami()
        who_name = getattr(who, "username", None) or (who.get("name") if isinstance(who, dict) else "") or "?"
        _task_set(task_id, progress=9, message="已连接：%s" % who_name)

        remote = _hf_manifest(repo_id, cfg, token)
        root = user_dir()
        local_files = []
        for name in sorted(os.listdir(root)):
            full = os.path.join(root, name)
            if not os.path.isfile(full):
                continue
            if not name.lower().endswith(UPLOAD_EXTS):
                continue
            if name in ("repositories.json",):
                continue
            local_files.append(name)
        local_set = {n.lower() for n in local_files}

        uploaded = skipped = 0
        total = max(1, len(local_files))
        for index, name in enumerate(local_files, start=1):
            full = os.path.join(root, name)
            size = os.path.getsize(full)
            remote_size = remote.get(name)
            if remote_size is not None and int(remote_size) == int(size):
                skipped += 1
            else:
                _task_set(
                    task_id,
                    progress=10 + int(80 * index / total),
                    message="上传 %s" % name,
                    current_file=name,
                    file_index=index,
                    total_files=total,
                )
                api.upload_file(
                    path_or_fileobj=full,
                    path_in_repo=name,
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message="pose library sync",
                )
                uploaded += 1

        deleted = 0
        for remote_name in list(remote.keys()):
            if remote_name.lower() in local_set:
                continue
            if "/" in remote_name:  # 子目录里的历史文件不动，避免误删别人的整理
                continue
            try:
                _task_set(task_id, progress=min(95, 10 + int(80 * (uploaded + deleted + 1) / total)), message="删除远端多余文件 %s" % remote_name)
                api.delete_file(remote_name, repo_id=repo_id, repo_type="dataset", commit_message="pose library sync: drop stale")
                deleted += 1
            except Exception:
                pass

        result = {"uploaded_count": uploaded, "deleted_count": deleted, "skipped_count": skipped}
        cfg = _load_config()
        cfg["hf_token"] = token
        cfg["publish"] = {"repo_id": repo_id, "last_publish": time.time(), "last_result": result}
        _save_config(cfg)
        _task_set(
            task_id,
            status="success",
            progress=100,
            message="发布完成：上传 %d / 跳过 %d / 删除 %d" % (uploaded, skipped, deleted),
        )
        return {**_repositories_payload(), "status": "success", "result": result, "task_id": task_id}
    except Exception as exc:
        _task_set(task_id, status="error", progress=100, message=str(exc))
        return {**_repositories_payload(), "status": "error", "error": str(exc), "task_id": task_id}