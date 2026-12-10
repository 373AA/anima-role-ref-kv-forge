# -*- coding: utf-8 -*-
"""离线工具：导出 VNCCS Pose Studio 的人偶网格数据（vertices/indices/bones/weights）。

产物 arkv/client/pose3d/character.json 由前端静态加载，Forge 运行时不需要任何 MakeHuman 依赖。

依赖全部在插件内部：数据与 VNCCS 解析代码位于 tools/_vnccs_data/，
不读取插件目录以外的任何文件。用法：
    python tools/export_character.py

注意：本文件**必须留在 tools/**，不能放回 scripts/。scripts/ 是 Forge 扩展的自动加载目录，
放进去会在每次启动 Forge 时被执行并覆写 character.json。
"""
import sys, os, types, importlib, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, '_vnccs_data')
OUT = os.path.normpath(os.path.join(HERE, '..', 'arkv', 'client', 'pose3d', 'character.json'))

if not os.path.isdir(os.path.join(BASE, 'CharacterData', 'makehuman')):
    raise SystemExit(
        '[export] 缺少 tools/_vnccs_data/CharacterData/makehuman（603 文件 / 约 117 MB，CC0 资产）。\n'
        '         跑一次 python tools/fetch_makehuman.py 从镜像仓库补齐，然后重试。'
    )

# 造一个假父包，让 nodes/pose_studio.py 里的 ..CharacterData 相对导入能解析
pkg = types.ModuleType('vnccs')
pkg.__path__ = [BASE]
sys.modules['vnccs'] = pkg
for sub in ('CharacterData', 'nodes'):
    m = types.ModuleType('vnccs.' + sub)
    m.__path__ = [os.path.join(BASE, sub)]
    sys.modules['vnccs.' + sub] = m

ps = importlib.import_module('vnccs.nodes.pose_studio')
print('[export] 加载 MakeHuman 数据...')
ps._ensure_data_loaded()
cache = ps.POSE_STUDIO_CACHE
base_mesh = cache['base_mesh']
skel = cache['skeleton']
print('[export] base_mesh faces=%d, targets=%d' % (len(base_mesh.faces), len(cache['targets'] or {})))

from vnccs.CharacterData.mh_parser import HumanSolver

# (mh_age, gender, weight, muscle, height, breast, firmness, penis_len, penis_circ, penis_test)
# 偏女性、年轻、普通体型
GENDER = 0.08
solver = HumanSolver()
factors = solver.calculate_factors(0.27, GENDER, 0.45, 0.35, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5)
verts = solver.solve_mesh(base_mesh, cache['targets'], factors)
print('[export] 求解完成 vertices=%s' % (verts.shape,))

# 面：过滤掉 joint-* / 裙 / 丝袜 / 头发，男性才保留 helper-genital
valid_prefixes = ["body", "helper-r-eye", "helper-l-eye", "helper-upper-teeth",
                  "helper-lower-teeth", "helper-tongue", "helper-genital"]
valid_faces = []
for i, group in enumerate(base_mesh.face_groups or []):
    g = group.strip()
    ok = g in valid_prefixes
    if g.startswith("joint-"):
        ok = False
    if g in ["helper-skirt", "helper-tights", "helper-hair"]:
        ok = False
    if g == "helper-genital" and GENDER < 0.99:
        ok = False
    if ok:
        valid_faces.append(base_mesh.faces[i])

tri = []
for face in valid_faces:
    vi = []
    for item in face:
        vi.append(item[0] if isinstance(item, (list, tuple)) else item)
    if len(vi) == 3:
        tri.extend([vi[0], vi[1], vi[2]])
    elif len(vi) == 4:
        tri.extend([vi[0], vi[1], vi[2], vi[0], vi[2], vi[3]])
print('[export] 三角面 indices=%d' % len(tri))

# 骨骼
bones = []
if skel:
    class MeshWrapper:
        def __init__(self, v):
            self.vertices = v
    skel.updateJointPositions(MeshWrapper(verts))
    for bone in skel.getBones():
        head = bone.headPos.tolist() if hasattr(bone.headPos, 'tolist') else list(bone.headPos)
        tail = bone.tailPos.tolist() if hasattr(bone.tailPos, 'tolist') else list(bone.tailPos)
        rest = bone.matRestGlobal.flatten().tolist() if bone.matRestGlobal is not None else None
        bones.append({
            "name": bone.name,
            "headPos": head,
            "tailPos": tail,
            "parent": bone.parent.name if bone.parent else None,
            "length": float(bone.length) if hasattr(bone, 'length') else 0.0,
            "restMatrix": rest,
        })
print('[export] 骨骼 %d 根' % len(bones))

weights = {}
if skel and getattr(skel, 'vertexWeights', None):
    for bone_name, (idx, wv) in skel.vertexWeights.data.items():
        weights[bone_name] = {
            "indices": idx.tolist() if hasattr(idx, 'tolist') else list(idx),
            "weights": wv.tolist() if hasattr(wv, 'tolist') else list(wv),
        }
print('[export] 权重骨骼 %d 根' % len(weights))

data = {
    "vertices": np.asarray(verts, dtype=np.float32).flatten().tolist(),
    "indices": tri,
    "bones": bones,
    "weights": weights,
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w', encoding='utf-8') as fh:
    json.dump(data, fh, ensure_ascii=False)
print('[export] 已写出 %s  %.2f MB' % (OUT, os.path.getsize(OUT) / 1048576.0))