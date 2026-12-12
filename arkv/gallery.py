"""ai-pose-gallery-zh 本地镜像索引 + 图库路由。

数据组织对齐作者 Web Studio（ai-pose-gallery.anhao.app/studio）：

  pose      data/pose-zh.json     1,439 条   体系 / 分类 / 姿势名称 / 角度
            白模 thumbs/{id}.jpg   img/{id}.png
            深度 thumbs/depth/{id}.webp  img/depth/{id}.webp（同 id 推导）
  costume   data/costume-zh.json  1,407 条   分类 / 服装名称 / 标签 / 英文关键词
            thumbs/costume/{id}.webp  img/costume/{id}.webp
  portrait  data/portrait-zh.json 1,499 条   分区 / 发长 / 发型名称
            thumbs/portrait/{id}.webp img/portrait/{id}.webp

外部接口（挂在 Forge 的 aiohttp app 上）：
  GET  /arkv/gallery/meta            索引状态 + 三个维度的筛选项
  GET  /arkv/gallery/items           分页取素材（kind/series/cat/extra/q/view）
  GET  /arkv/gallery/file?p=...      读镜像里的图（限制在镜像根内）
  GET  /arkv/gallery/state           轮询状态（更新中 / 上次拉取结果）
  POST /arkv/gallery/select          记录某槽位选中的素材
  POST /arkv/gallery/refresh         重建内存索引
  POST /arkv/gallery/gitpull         后台 git pull 并重建索引
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import threading
import time

# FastAPI 的类型注解必须在模块全局可见，否则 Request 会被当成查询参数
try:
    from fastapi import HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse, Response
except Exception:  # pragma: no cover - 非 Web 环境
    HTTPException = Request = None
    FileResponse = JSONResponse = Response = None

REPO_URL = "https://github.com/anhao/ai-pose-gallery-zh.git"
ENV_ROOT = "ARKV_GALLERY_ROOT"
ENV_AUTOPULL = "ARKV_AUTO_PULL"

# 图库镜像的候选位置。
# 通用位置放在这里随仓库分发；个人机器上的额外路径写进 arkv/local_paths.py
# （该文件被 .gitignore 排除，不会进入公开仓库）。
DEFAULT_ROOTS = (
    os.path.join(os.path.expanduser("~"), "ai-pose-gallery-zh"),
    os.path.join(os.path.expanduser("~"), "Documents", "ai-pose-gallery-zh"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "ai-pose-gallery-zh"),
)

try:  # 本机私有的候选路径（可选）
    from .local_paths import LOCAL_ROOTS as _LOCAL_ROOTS
except Exception:  # pragma: no cover - 没有该文件是正常情况
    _LOCAL_ROOTS = ()

if _LOCAL_ROOTS:
    DEFAULT_ROOTS = tuple(_LOCAL_ROOTS) + DEFAULT_ROOTS

KIND_LABEL = {"pose": "姿势", "costume": "服装", "portrait": "人像"}
KIND_FILE = {
    "pose": "pose-zh.json",
    "costume": "costume-zh.json",
    "portrait": "portrait-zh.json",
}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif"}

STATE = {
    "root": None,
    "ready": False,
    "error": "",
    "index": {},
    "counts": {},
    "facets": {},
    "pulling": False,
    "pull_log": "",
    "pulled_at": 0.0,
    "built_at": 0.0,
    "selected": {},  # slot -> item（带 selected_view）
}

LOCK = threading.RLock()
PULL_LOCK = threading.Lock()


def log(msg):
    print(f"[ARKV Gallery] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 镜像根目录
# ---------------------------------------------------------------------------


def resolve_root():
    env = os.environ.get(ENV_ROOT)
    cands = [env] if env else []
    cands.extend(DEFAULT_ROOTS)
    for cand in cands:
        if cand and os.path.isdir(os.path.join(cand, "data")):
            return os.path.abspath(cand)
    return None


def abs_path(rel):
    """相对镜像根的路径 → 绝对路径（越界返回 None）。"""
    root = STATE.get("root") or resolve_root()
    if not root or not rel:
        return None
    rel = str(rel).replace("\\", "/").lstrip("/")
    if ".." in rel.split("/"):
        return None
    target = os.path.abspath(os.path.join(root, rel))
    if not target.startswith(os.path.abspath(root) + os.sep):
        return None
    return target


# ---------------------------------------------------------------------------
# 索引
# ---------------------------------------------------------------------------


def _read_json(root, kind):
    path = os.path.join(root, "data", KIND_FILE[kind])
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, list):
                return value
        return []
    return data if isinstance(data, list) else []


def _n(item, key, default=""):
    value = item.get(key)
    if value in (None, ""):
        return default
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value)
    return str(value)


def _norm_pose(raw):
    out = []
    for r in raw:
        iid = _n(r, "id")
        if not iid:
            continue
        out.append(
            {
                "id": iid,
                "kind": "pose",
                "code": _n(r, "姿势编号"),
                "name": _n(r, "姿势名称", iid),
                "series": _n(r, "体系"),
                "cat": _n(r, "分类"),
                "extra": _n(r, "角度"),
                "prompt": "",
                "thumb": _n(r, "缩略图").replace("\\", "/"),
                "full": _n(r, "原图").replace("\\", "/"),
                "thumb_depth": f"thumbs/depth/{iid}.webp",
                "full_depth": f"img/depth/{iid}.webp",
                "search": _n(r, "检索"),
            }
        )
    return out


def _norm_costume(raw):
    out = []
    for r in raw:
        iid = _n(r, "id")
        if not iid:
            continue
        full = _n(r, "原图") or _n(r, "预览图")
        out.append(
            {
                "id": iid,
                "kind": "costume",
                "code": iid,
                "name": _n(r, "服装名称", iid),
                "series": _n(r, "来源") or _n(r, "一级分类"),
                "cat": _n(r, "分类") or _n(r, "一级分类"),
                "extra": "、".join(r.get("标签") or []) if isinstance(r.get("标签"), list) else _n(r, "标签"),
                "prompt": _n(r, "关键词"),
                "thumb": _n(r, "缩略图").replace("\\", "/"),
                "full": full.replace("\\", "/"),
                "search": _n(r, "检索"),
            }
        )
    return out


def _norm_portrait(raw):
    out = []
    for r in raw:
        iid = _n(r, "id")
        if not iid:
            continue
        out.append(
            {
                "id": iid,
                "kind": "portrait",
                "code": iid,
                "name": _n(r, "标题") or _n(r, "发型名称", iid),
                "series": _n(r, "分区"),
                "cat": _n(r, "发长"),
                "extra": _n(r, "发型名称"),
                "prompt": "",
                "thumb": _n(r, "缩略图").replace("\\", "/"),
                "full": _n(r, "原图").replace("\\", "/"),
                "search": _n(r, "检索"),
            }
        )
    return out


NORMALIZER = {"pose": _norm_pose, "costume": _norm_costume, "portrait": _norm_portrait}


def _facets(items, keys=("series", "cat", "extra")):
    out = {}
    for key in keys:
        vals = sorted({it[key] for it in items if it.get(key)})
        out[key] = vals
    return out


def build_index(force=True):
    with LOCK:
        root = resolve_root()
        if not root:
            STATE.update(
                ready=False,
                root=None,
                error="没有找到 ai-pose-gallery-zh 镜像目录（设置环境变量 ARKV_GALLERY_ROOT 指向它）",
            )
            log(STATE["error"])
            return False
        index, facets, counts, errors = {}, {}, {}, []
        for kind, normalizer in NORMALIZER.items():
            try:
                index[kind] = normalizer(_read_json(root, kind))
                counts[kind] = len(index[kind])
                facets[kind] = _facets(index[kind])
            except Exception as exc:  # 单库失败不影响其它库
                index[kind] = []
                counts[kind] = 0
                facets[kind] = {}
                errors.append(f"{kind}: {exc}")
        STATE.update(
            root=root,
            index=index,
            counts=counts,
            facets=facets,
            ready=any(counts.values()),
            error="; ".join(errors),
            built_at=time.time(),
        )
        log(
            "索引就绪 root=%s 姿势=%s 服装=%s 人像=%s%s"
            % (root, counts.get("pose"), counts.get("costume"), counts.get("portrait"),
               f" 错误={STATE['error']}" if errors else "")
        )
        return STATE["ready"]


def find_item(kind, item_id):
    for it in STATE["index"].get(kind, []):
        if it["id"] == item_id:
            return it
    return None


def query(kind, series="", cat="", extra="", q="", view="model", offset=0, limit=80):
    items = STATE["index"].get(kind) or []
    if series:
        items = [it for it in items if it["series"] == series]
    if cat:
        items = [it for it in items if it["cat"] == cat]
    if extra:
        items = [it for it in items if it["extra"] == extra]
    if q:
        needle = q.strip().lower()
        if needle:
            items = [
                it
                for it in items
                if needle in (it.get("search") or "").lower()
                or needle in it["name"].lower()
                or needle in (it.get("prompt") or "").lower()
            ]
    total = len(items)
    page = items[offset : offset + limit]
    use_depth = view == "depth"
    key_thumb = "thumb_depth" if use_depth else "thumb"
    key_full = "full_depth" if use_depth else "full"
    out = []
    for it in page:
        thumb = it.get(key_thumb) or it.get("thumb")
        full = it.get(key_full) or it.get("full") or thumb
        out.append(
            {
                "id": it["id"],
                "name": it["name"],
                "code": it.get("code") or "",
                "series": it["series"],
                "cat": it["cat"],
                "extra": it["extra"],
                "thumb": thumb,
                "full": full,
            }
        )
    return {"total": total, "offset": offset, "items": out}


# ---------------------------------------------------------------------------
# git 同步
# ---------------------------------------------------------------------------


def _run_git(args, cwd, timeout=1800):
    exe = shutil.which("git") or "git"
    proc = subprocess.run(
        [exe, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def pull_now():
    """阻塞式同步：不存在则浅克隆，存在则 fast-forward 拉取。"""
    if not PULL_LOCK.acquire(blocking=False):
        return False, "已有同步任务在进行"
    STATE["pulling"] = True
    try:
        root = resolve_root()
        if root is None:
            parent = os.path.dirname(DEFAULT_ROOTS[0])
            root = DEFAULT_ROOTS[0]
            os.makedirs(parent, exist_ok=True)
            log(f"镜像不存在，开始浅克隆 → {root}")
            code, out = _run_git(["clone", "--depth", "1", REPO_URL, root], parent, timeout=3600)
        else:
            log(f"镜像存在，git pull 增量更新 → {root}")
            code, out = _run_git(["pull", "--ff-only"], root, timeout=1800)
        tail = "\n".join(out.strip().splitlines()[-6:])
        STATE["pull_log"] = tail
        STATE["pulled_at"] = time.time()
        if code != 0:
            log(f"git 返回 {code}：{tail}")
            build_index()
            return False, tail
        build_index()
        return True, tail
    except Exception as exc:
        STATE["pull_log"] = f"{exc}"
        log(f"同步失败：{exc}")
        build_index()
        return False, str(exc)
    finally:
        STATE["pulling"] = False
        PULL_LOCK.release()


def pull_async():
    if STATE.get("pulling"):
        return False
    threading.Thread(target=pull_now, daemon=True).start()
    return True


# ---------------------------------------------------------------------------
# aiohttp 路由
# ---------------------------------------------------------------------------


def register_routes():
    """Forge Neo 的 Web 服务是 Gradio 4（FastAPI/Starlette），不是 aiohttp。"""
    try:
        if Request is None:
            raise ImportError("fastapi 不可用")
        from modules import script_callbacks
    except Exception as exc:
        log(f"注册路由失败（缺少依赖）：{exc}")
        return

    async def api_meta():
        return JSONResponse(
            {
                "ready": STATE["ready"],
                "root": STATE["root"],
                "counts": STATE["counts"],
                "facets": STATE["facets"],
                "labels": KIND_LABEL,
                "error": STATE["error"],
                "pulling": STATE["pulling"],
                "pull_log": STATE["pull_log"],
                "pulled_at": STATE["pulled_at"],
            }
        )

    async def api_items(request: Request):
        params = request.query_params
        try:
            offset = int(params.get("offset", 0))
            limit = max(1, min(int(params.get("limit", 80)), 300))
        except ValueError:
            raise HTTPException(status_code=400, detail="offset/limit 不是整数")
        kind = params.get("kind", "pose")
        if kind not in KIND_FILE:
            raise HTTPException(status_code=400, detail=f"未知 kind：{kind}")
        data = query(
            kind,
            series=params.get("series", ""),
            cat=params.get("cat", ""),
            extra=params.get("extra", ""),
            q=params.get("q", ""),
            view=params.get("view", "model"),
            offset=offset,
            limit=limit,
        )
        data["kind"] = kind
        return JSONResponse(data)

    async def api_file(request: Request):
        target = abs_path(request.query_params.get("p", ""))
        if not target:
            raise HTTPException(status_code=404, detail="文件不存在")
        if os.path.splitext(target)[1].lower() not in IMAGE_EXT:
            raise HTTPException(status_code=403, detail="不支持的扩展名")
        if not os.path.isfile(target):
            raise HTTPException(status_code=404, detail="文件不存在")
        return FileResponse(target, headers={"Cache-Control": "public, max-age=86400"})

    async def api_state():
        return JSONResponse(
            {
                "ready": STATE["ready"],
                "counts": STATE["counts"],
                "pulling": STATE["pulling"],
                "pull_log": STATE["pull_log"],
                "pulled_at": STATE["pulled_at"],
                "built_at": STATE["built_at"],
                "error": STATE["error"],
            }
        )

    async def api_select(request: Request):
        try:
            data = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="需要 JSON 请求体")
        slot = str(data.get("slot") or "").strip()
        kind = str(data.get("kind") or "").strip()
        item_id = str(data.get("id") or "").strip()
        view = str(data.get("view") or "model").strip()
        if slot not in {"role", "pose", "costume"}:
            raise HTTPException(status_code=400, detail=f"未知槽位：{slot}")
        if kind not in KIND_FILE:
            raise HTTPException(status_code=400, detail=f"未知 kind：{kind}")
        item = find_item(kind, item_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"找不到素材 {kind}/{item_id}")
        record = dict(item)
        record["selected_view"] = "depth" if (view == "depth" and kind == "pose") else "model"
        STATE["selected"][slot] = record
        log(f"槽位 {slot} 选中 {kind}/{item_id}（{record['name']}）")
        rel = (
            record.get("full_depth")
            if record["selected_view"] == "depth"
            else (record.get("full") or record.get("thumb"))
        )
        return JSONResponse({"ok": True, "item": record, "path": abs_path(rel)})

    async def api_refresh():
        ok = build_index()
        return JSONResponse({"ok": ok, "counts": STATE["counts"], "error": STATE["error"]})

    async def api_gitpull():
        started = pull_async()
        return JSONResponse({"started": started, "pulling": STATE["pulling"]})

    CLIENT_JS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "client", "gallery.js")
    POSE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "client", "pose3d")
    POSE_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

    async def api_client_js():
        """选图器实现本体：每次从磁盘实时读，禁缓存。

        这样改 arkv/client/gallery.js 之后，浏览器刷新即生效，
        不需要重启 Forge（javascript/ 下的 loader 才会被 mtime 版本号锁住）。
        """
        if not os.path.isfile(CLIENT_JS):
            raise HTTPException(status_code=404, detail="client/gallery.js 不存在")
        with open(CLIENT_JS, "r", encoding="utf-8") as fh:
            body = fh.read()
        return Response(
            content=body,
            media_type="application/javascript; charset=utf-8",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    POSE_MIME = {
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".webp": "image/webp",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".wasm": "application/wasm",
        ".gz": "application/gzip",
        ".bin": "application/octet-stream",
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
    }

    async def api_pose_file(file_path: str):
        """Pose Studio 的静态资源：内核实现在根目录，姿势库在 poses/ 子目录。

        允许子目录，但用 realpath 夹在 POSE_DIR 内，防止目录穿越。
        """
        rel = (file_path or "").replace("\\", "/").strip("/")
        if not rel or any(part in ("", ".", "..") for part in rel.split("/")):
            raise HTTPException(status_code=403, detail="非法路径")
        root = os.path.realpath(POSE_DIR)
        target = os.path.realpath(os.path.join(root, rel.replace("/", os.sep)))
        if target != root and not target.startswith(root + os.sep):
            raise HTTPException(status_code=403, detail="越界路径")
        ext = os.path.splitext(target)[1].lower()
        mime = POSE_MIME.get(ext)
        if not mime:
            raise HTTPException(status_code=403, detail="不支持的扩展名")
        if not os.path.isfile(target):
            raise HTTPException(status_code=404, detail="文件不存在")
        if mime.startswith("image/") or mime in (
            "application/gzip",
            "application/octet-stream",
            "application/wasm",
            "model/gltf-binary",
        ):
            with open(target, "rb") as fh:
                body = fh.read()
        else:
            with open(target, "r", encoding="utf-8") as fh:
                body = fh.read()
        return Response(
            content=body,
            media_type=mime,
            headers={
                "Cache-Control": "no-store" if ext in (".js", ".mjs") else "public, max-age=3600"
            },
        )

    async def api_pose_save(request: Request):
        """接收 Pose Studio 导出的 PNG(dataURL)，落到 cache 并登记为姿势槽素材。"""
        try:
            data = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="请求体不是合法 JSON")
        uri = str(data.get("dataUrl") or "")
        if not uri.startswith("data:image"):
            raise HTTPException(status_code=400, detail="缺少 dataUrl")
        slot = str(data.get("slot") or "pose")
        if slot not in {"role", "pose", "costume"}:
            raise HTTPException(status_code=400, detail="未知槽位")
        try:
            import base64
            raw = base64.b64decode(uri.split(",", 1)[-1])
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"PNG 解码失败：{exc}")

        os.makedirs(POSE_CACHE, exist_ok=True)
        name = "pose_{0}.png".format(int(time.time() * 1000))
        path = os.path.join(POSE_CACHE, name)
        with open(path, "wb") as fh:
            fh.write(raw)
        STATE["selected"][slot] = {
            "id": name,
            "name": "Pose Studio 白模 {0}×{1}".format(data.get("width") or 0, data.get("height") or 0),
            "abs_path": path,
            "selected_view": data.get("style") or "clay",
        }
        log("Pose Studio 导出 → {0}（{1} 字节）".format(path, len(raw)))
        return JSONResponse({"ok": True, "path": path, "name": name})

    async def api_character_preview(request: Request):
        """体型滑块实时重建网格（MakeHuman 求解，首次调用会加载 117MB 数据）。"""
        try:
            params = await request.json()
        except Exception:
            params = {}
        if not isinstance(params, dict):
            params = {}
        try:
            from .character_api import build_preview

            data = build_preview(params)
        except Exception as exc:  # 数据缺失/求解失败都要把原因带回前端
            log("角色网格求解失败：{0}".format(exc))
            return JSONResponse({"error": str(exc)}, status_code=500)
        return JSONResponse(data)

    async def api_pose_lib_list():
        from . import pose_library_api as lib

        return JSONResponse(lib.list_poses())

    async def api_pose_lib_get(name: str, repository: str = "", category: str = ""):
        from . import pose_library_api as lib

        data = lib.read_pose(name, repository, category)
        if data.get("status") == "error":
            raise HTTPException(status_code=404, detail=data.get("message"))
        return JSONResponse(data)

    async def api_pose_lib_preview(name: str, repository: str = ""):
        from . import pose_library_api as lib

        path = lib.preview_path(name, repository)
        if not path:
            raise HTTPException(status_code=404, detail="没有缩略图")
        with open(path, "rb") as fh:
            body = fh.read()
        # 内置是 webp，用户保存的是 png，按扩展名给 media type
        ext = os.path.splitext(path)[1].lower()
        media = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(ext, "application/octet-stream")
        return Response(
            content=body,
            media_type=media,
            headers={"Cache-Control": "public, max-age=3600"},
        )

    async def api_pose_lib_save(request: Request):
        from . import pose_library_api as lib

        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="请求体不是合法 JSON")
        if not isinstance(payload, dict):
            payload = {}
        return JSONResponse(lib.save_pose(payload))

    async def api_pose_lib_delete(name: str, repository: str = ""):
        from . import pose_library_api as lib

        return JSONResponse(lib.delete_pose(name, repository))

    async def api_pose_lib_repos():
        from . import pose_library_api as lib

        return JSONResponse(lib.list_repositories())

    async def _pose_lib_body(request: Request) -> dict:
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        return payload if isinstance(payload, dict) else {}

    async def api_pose_lib_repos_add(request: Request):
        from . import pose_library_api as lib

        result = await asyncio.to_thread(lib.add_repository, await _pose_lib_body(request))
        code = 200 if result.get("status") == "success" else 400
        return JSONResponse(result, status_code=code)

    async def api_pose_lib_repos_toggle(request: Request):
        from . import pose_library_api as lib

        result = await asyncio.to_thread(lib.toggle_repository, await _pose_lib_body(request))
        code = 200 if result.get("status") == "success" else 400
        return JSONResponse(result, status_code=code)

    async def api_pose_lib_repos_delete(repo_id: str):
        from . import pose_library_api as lib

        result = await asyncio.to_thread(lib.delete_repository, repo_id)
        code = 200 if result.get("status") == "success" else 400
        return JSONResponse(result, status_code=code)

    async def api_pose_lib_repos_refresh(request: Request):
        from . import pose_library_api as lib

        result = await asyncio.to_thread(lib.refresh_repositories, await _pose_lib_body(request))
        code = 200 if result.get("status") == "success" else 400
        return JSONResponse(result, status_code=code)

    async def api_pose_lib_repos_auto_refresh(request: Request):
        from . import pose_library_api as lib

        result = await asyncio.to_thread(lib.start_auto_refresh, await _pose_lib_body(request))
        return JSONResponse(result)

    async def api_pose_lib_repos_progress(task_id: str):
        from . import pose_library_api as lib

        task = lib.get_task(task_id)
        if not task:
            return JSONResponse({"status": "unknown", "message": "任务不存在或已过期"}, status_code=404)
        return JSONResponse(task)

    async def api_pose_lib_repos_config(request: Request):
        from . import pose_library_api as lib

        return JSONResponse(await asyncio.to_thread(lib.update_config, await _pose_lib_body(request)))

    async def api_pose_lib_local_publish(request: Request):
        from . import pose_library_api as lib

        result = await asyncio.to_thread(lib.publish_local, await _pose_lib_body(request))
        code = 200 if result.get("status") == "success" else 400
        return JSONResponse(result, status_code=code)

    async def api_prompt_pose(request: Request):
        from . import prompt_pose as pp

        body = await _pose_lib_body(request)
        base = body.get("base_bones") if isinstance(body.get("base_bones"), dict) else None
        result = await asyncio.to_thread(
            pp.generate, str(body.get("prompt") or ""), str(body.get("engine") or "auto"), base
        )
        return JSONResponse(result)

    async def api_prompt_pose_config():
        from . import prompt_pose as pp

        return JSONResponse(pp.config_status())

    async def api_pose_lib_noop():
        """其它同步类接口的空实现，避免控制台 404。"""
        return JSONResponse({"status": "success", "started": False, "running": False})

    # ---- 姿势解析服务（SAM 3D Body / OpenPose），按需拉起独立子进程 ----
    async def api_sam3d_status():
        import asyncio

        from . import sam3d_launcher as launcher

        return JSONResponse(await asyncio.to_thread(launcher.status))

    async def api_sam3d_ensure():
        import asyncio

        from . import sam3d_launcher as launcher

        return JSONResponse(await asyncio.to_thread(launcher.ensure, 120))

    async def api_sam3d_shutdown():
        import asyncio

        from . import sam3d_launcher as launcher

        return JSONResponse(await asyncio.to_thread(launcher.shutdown))

    def on_app_called(demo, app):
        routes = [
            ("/arkv/gallery/meta", api_meta, "GET"),
            ("/arkv/gallery/items", api_items, "GET"),
            ("/arkv/gallery/file", api_file, "GET"),
            ("/arkv/gallery/state", api_state, "GET"),
            ("/arkv/gallery/select", api_select, "POST"),
            ("/arkv/gallery/refresh", api_refresh, "POST"),
            ("/arkv/gallery/gitpull", api_gitpull, "POST"),
            ("/arkv/gallery/client.js", api_client_js, "GET"),
            ("/arkv/pose3d/{file_path:path}", api_pose_file, "GET"),
            ("/arkv/pose/save", api_pose_save, "POST"),
            ("/arkv/character_studio/update_preview", api_character_preview, "POST"),
            ("/arkv/pose_library/list", api_pose_lib_list, "GET"),
            ("/arkv/pose_library/get/{name}", api_pose_lib_get, "GET"),
            ("/arkv/pose_library/preview/{name}", api_pose_lib_preview, "GET"),
            ("/arkv/pose_library/save", api_pose_lib_save, "POST"),
            ("/arkv/pose_library/delete/{name}", api_pose_lib_delete, "DELETE"),
            ("/arkv/pose_library/repositories", api_pose_lib_repos, "GET"),
            ("/arkv/pose_library/repositories/add", api_pose_lib_repos_add, "POST"),
            ("/arkv/pose_library/repositories/toggle", api_pose_lib_repos_toggle, "POST"),
            ("/arkv/pose_library/repositories/delete/{repo_id}", api_pose_lib_repos_delete, "DELETE"),
            ("/arkv/pose_library/repositories/refresh", api_pose_lib_repos_refresh, "POST"),
            ("/arkv/pose_library/repositories/auto_refresh", api_pose_lib_repos_auto_refresh, "POST"),
            ("/arkv/pose_library/repositories/progress/{task_id}", api_pose_lib_repos_progress, "GET"),
            ("/arkv/pose_library/repositories/config", api_pose_lib_repos_config, "POST"),
            ("/arkv/pose_library/repositories/local/publish", api_pose_lib_local_publish, "POST"),
            # 文本 → 姿势（本地规则 / 云端 LLM 双引擎）
            ("/arkv/pose_studio/prompt_pose", api_prompt_pose, "POST"),
            ("/arkv/pose_studio/prompt_pose/config", api_prompt_pose_config, "GET"),
            # 原版 Pose Studio 的节点同步会打这个地址（ComfyUI 侧用来回传截图），
            # Forge 没有节点可同步，这里接一个空实现，避免控制台里一堆 404。
            ("/arkv/pose_sync/upload_capture", api_pose_lib_noop, "POST"),
            # 姿势解析服务（图片 → 姿势），SAM 3D Body 与 OpenPose 两条链路
            ("/arkv/sam3d/service", api_sam3d_status, "GET"),
            ("/arkv/sam3d/service/ensure", api_sam3d_ensure, "POST"),
            ("/arkv/sam3d/service/shutdown", api_sam3d_shutdown, "POST"),
        ]
        added = 0
        for path, endpoint, method in routes:
            try:
                app.add_api_route(path, endpoint, methods=[method])
                added += 1
                # 姿势库在 <img src> 里直接拼 /vnccs/... ，fetch 改写管不到图片，
                # 这里给同一批接口再挂一份 /vnccs/ 别名。
                if path.startswith("/arkv/pose_library/") or path.startswith("/arkv/pose_studio/"):
                    alias = "/vnccs/" + path[len("/arkv/"):]
                    app.add_api_route(alias, endpoint, methods=[method])
            except Exception as exc:
                log(f"路由 {path} 注册失败：{exc}")
        log(f"图库路由已注册 {added}/{len(routes)}")

        def bootstrap():
            build_index()
            if os.environ.get(ENV_AUTOPULL, "1") != "0":
                pull_now()

        threading.Thread(target=bootstrap, daemon=True).start()

    if hasattr(script_callbacks, "on_app_called"):
        script_callbacks.on_app_called(on_app_called)
    else:
        # Forge Neo 只暴露 on_app_started(demo, app)
        script_callbacks.on_app_started(on_app_called)


def selected_image_path(slot):
    """取某槽位已选素材的绝对图片路径（按选中时的白模/深度视图）。"""
    item = STATE["selected"].get(slot)
    if not item:
        return None
    # Pose Studio 导出的白模等外部产物直接给绝对路径
    direct = item.get("abs_path")
    if direct and os.path.isfile(direct):
        return direct
    rel = item.get("full_depth") if item.get("selected_view") == "depth" else item.get("full")
    if not rel:
        rel = item.get("thumb")
    target = abs_path(rel)
    if target and os.path.isfile(target):
        return target
    return None


def clear_slot(slot):
    STATE["selected"].pop(slot, None)


register_routes()