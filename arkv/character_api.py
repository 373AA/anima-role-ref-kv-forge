"""Pose Studio 的角色网格求解（MakeHuman）。

把 VNCCS CharacterData 的求解链搬进本插件，对外提供与 ComfyUI 版同构的
`POST /arkv/character_studio/update_preview`：前端拖动体型滑块 → 这里重算顶点 →
返回 {vertices, indices, bones, weights}，前端 viewer.loadData() 直接刷新。

与上游的差别只有两处：
  * 数据目录指向本插件的 arkv/character_data（自包含，不依赖 SimpAI）
  * 不生成 landmarks / landmark_indices（前端对缺省值有兜底，不影响摆姿势）
"""

from __future__ import annotations

import json
import os
import threading

import numpy as np

_CACHE = {
    "base_mesh": None,
    "targets": None,
    "parser": None,
    "skeleton": None,
}
_LOCK = threading.Lock()

# 面组白名单：只保留身体和必要的辅助片，头发/裙子/丝袜/关节球一律剔除
_KEEP_GROUPS = {
    "body",
    "helper-r-eye",
    "helper-l-eye",
    "helper-upper-teeth",
    "helper-lower-teeth",
    "helper-tongue",
    "helper-genital",
}
_DROP_GROUPS = {"helper-skirt", "helper-tights", "helper-hair"}


def data_root() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "character_data")


def ensure_loaded() -> dict:
    """按需加载 MakeHuman 基础网格 / 变形目标 / 骨骼，只做一次。"""
    with _LOCK:
        if _CACHE["base_mesh"] is not None:
            return _CACHE

        from .character_data.mh_parser import TargetParser
        from .character_data.obj_loader import load_obj
        from .character_data.mh_skeleton import Skeleton

        root = data_root()
        mh_path = os.path.join(root, "makehuman")
        if not os.path.isdir(mh_path):
            raise RuntimeError("MakeHuman 数据缺失：%s" % mh_path)

        candidates = [
            os.path.join(mh_path, "makehuman", "data", "3dobjs", "base.obj"),
            os.path.join(mh_path, "data", "3dobjs", "base.obj"),
        ]
        base_path = next((p for p in candidates if os.path.isfile(p)), None)
        if not base_path:
            raise RuntimeError("找不到 base.obj")

        _CACHE["base_mesh"] = load_obj(base_path)
        parser = TargetParser(mh_path)
        _CACHE["targets"] = parser.scan_targets()
        _CACHE["parser"] = parser

        skel_path = os.path.join(mh_path, "makehuman", "data", "rigs", "game_engine.mhskel")
        if not os.path.isfile(skel_path):
            skel_path = os.path.join(mh_path, "makehuman", "data", "rigs", "default.mhskel")
        if os.path.isfile(skel_path):
            skel = Skeleton()
            skel.fromFile(skel_path, _CACHE["base_mesh"])
            _CACHE["skeleton"] = skel

        print(
            "[ARKV PoseStudio] MakeHuman 就绪：%d 面 / %d 个 target / 骨骼 %s"
            % (
                len(_CACHE["base_mesh"].faces),
                len(_CACHE["targets"]),
                "有" if _CACHE["skeleton"] else "无",
            )
        )
        return _CACHE


def _num(params: dict, key: str, default: float) -> float:
    try:
        value = float(params.get(key, default))
    except (TypeError, ValueError):
        return default
    if not np.isfinite(value):
        return default
    return value


def _triangle_indices(base_mesh, gender: float):
    """筛面组 + 四边形拆三角，产出扁平的索引数组。"""
    faces = []
    groups = getattr(base_mesh, "face_groups", None) or []
    for index, group in enumerate(groups):
        name = str(group).strip()
        ok = name in _KEEP_GROUPS
        if name.startswith("joint-"):
            ok = False
        if name in _DROP_GROUPS:
            ok = False
        if name == "helper-genital" and gender < 0.99:
            ok = False
        if ok:
            faces.append(base_mesh.faces[index])

    out = []
    for face in faces:
        idx = [item[0] if isinstance(item, (list, tuple)) else item for item in face]
        if len(idx) == 3:
            out.extend([idx[0], idx[1], idx[2]])
        elif len(idx) == 4:
            out.extend([idx[0], idx[1], idx[2], idx[0], idx[2], idx[3]])
    return out


def build_preview(params: dict) -> dict:
    """按前端传来的体型参数求解一份网格，结构对齐 ComfyUI 版 update_preview。"""
    cache = ensure_loaded()
    from .character_data.mh_parser import HumanSolver

    age = _num(params, "age", 25.0)
    gender = min(1.0, max(0.0, _num(params, "gender", 0.5)))

    # 年龄 1..90 归一化到 0..1
    mh_age = max(0.0, min(1.0, (age - 1.0) / (90.0 - 1.0)))

    solver = HumanSolver()
    factors = solver.calculate_factors(
        mh_age,
        gender,
        _num(params, "weight", 0.5),
        _num(params, "muscle", 0.5),
        _num(params, "height", 0.5),
        _num(params, "breast_size", 0.5),
        _num(params, "firmness", 0.5),
        _num(params, "penis_len", 0.5),
        _num(params, "penis_circ", 0.5),
        _num(params, "penis_test", 0.5),
    )
    verts = solver.solve_mesh(cache["base_mesh"], cache["targets"], factors)

    indices = _triangle_indices(cache["base_mesh"], gender)

    bones = []
    weights = {}
    skel = cache.get("skeleton")
    if skel is not None:
        class _Mesh:
            def __init__(self, vertices):
                self.vertices = vertices

        skel.updateJointPositions(_Mesh(verts))
        for bone in skel.getBones():
            head = bone.headPos.tolist() if hasattr(bone.headPos, "tolist") else list(bone.headPos)
            tail = bone.tailPos.tolist() if hasattr(bone.tailPos, "tolist") else list(bone.tailPos)
            rest = bone.matRestGlobal.flatten().tolist() if bone.matRestGlobal is not None else None
            bones.append(
                {
                    "name": bone.name,
                    "headPos": head,
                    "tailPos": tail,
                    "parent": bone.parent.name if bone.parent else None,
                    "length": float(bone.length) if hasattr(bone, "length") else 0.0,
                    "restMatrix": rest,
                }
            )
        store = getattr(skel, "vertexWeights", None)
        if store:
            for bone_name, (idx, wv) in store.data.items():
                weights[bone_name] = {
                    "indices": idx.tolist() if hasattr(idx, "tolist") else list(idx),
                    "weights": wv.tolist() if hasattr(wv, "tolist") else list(wv),
                }

    return {
        "status": "success",
        "vertices": np.asarray(verts, dtype=np.float32).flatten().tolist(),
        "uvs": [],
        "indices": indices,
        "normals": [],
        "bones": bones,
        "weights": weights,
        "landmarks": {},
        "landmark_indices": {},
    }