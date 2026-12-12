"""文本 → 姿势（双引擎）。

本地规则引擎：把中文/英文描述解析成一串「语义操作（ops）」，再叠加成骨骼欧拉角。
云端引擎：把同一套 ops 目录交给 OpenAI 兼容的 Chat Completions 接口，让模型只输出 ops，
          再由本模块叠加成角度——两条引擎共用同一份渲染逻辑，云端不会瞎报角度。

坐标系标定（2026-12-12 用 probeA / probeB 实测，骨骼 rotation 全 identity，局部轴≈世界轴）：
  * 模型面朝 +Z，+Y 向上，角色左手边为 +X；骨骼呈 T-pose 时上臂沿 +X（左）/ -X（右）。
  * 上臂 z：左 + 抬、右 + 落  → 统一写成 z = side_sign * lift，side_sign: 左 +1 / 右 -1。
  * 上臂 y：左 - 前摆、右 + 前摆 → y = -side_sign * forward。
  * 小臂 y 与上臂同号方向：屈肘 y = -side_sign * bend。
  * 脊柱 x + 前屈，脊柱 z + 向屏幕左倾，脊柱 y 为扭转。
  * 头 x + 低头，y 转头，z 侧歪。
  * 大腿骨沿 -Y：x + 后摆 / x - 前抬；小腿 x + 屈膝（脚跟向后上）。
"""

from __future__ import annotations

import json
import os
import re

BONES = [
    "pelvis",
    "spine_01", "spine_02", "spine_03",
    "neck_01", "head",
    "clavicle_l", "clavicle_r",
    "upperarm_l", "upperarm_r",
    "lowerarm_l", "lowerarm_r",
    "hand_l", "hand_r",
    "thigh_l", "thigh_r",
    "calf_l", "calf_r",
    "foot_l", "foot_r",
]
for _side in ("l", "r"):
    BONES += [f"{f}_{i:02d}_{_side}" for f in ("index", "middle", "pinky", "ring", "thumb") for i in (1, 2, 3)]

_SIDE_SIGN = {"l": 1.0, "r": -1.0}
_LIMIT = 170.0


def _blank():
    return {b: [0.0, 0.0, 0.0] for b in BONES}


def _set(bones, name, axis, value):
    if name not in bones:
        return
    idx = "xyz".index(axis)
    bones[name][idx] = max(-_LIMIT, min(_LIMIT, float(value)))


def _add(bones, name, axis, value):
    if name not in bones:
        return
    idx = "xyz".index(axis)
    bones[name][idx] = max(-_LIMIT, min(_LIMIT, bones[name][idx] + float(value)))


def _expand_side(value):
    v = str(value or "").strip().lower()
    if v in ("l", "left", "左", "左手", "左臂", "左腿"):
        return ["l"]
    if v in ("r", "right", "右", "右手", "右臂", "右腿"):
        return ["r"]
    return ["l", "r"]


def _num(value, default):
    try:
        return float(value)
    except Exception:
        return float(default)


# ---------------------------------------------------------------- 语义操作

def op_arms_down(bones, down=68):
    # 已经有抬臂动作的就不覆盖：云端偶尔把 arms_down 排在 raise_arm 之后
    for side, sign in _SIDE_SIGN.items():
        if abs(bones[f"upperarm_{side}"][2]) > 1:
            continue
        _add(bones, f"upperarm_{side}", "z", -sign * _num(down, 68))


def op_arms_up(bones, deg=80):
    for side, sign in _SIDE_SIGN.items():
        if abs(bones[f"upperarm_{side}"][2]) > 1:
            continue
        _add(bones, f"upperarm_{side}", "z", sign * _num(deg, 80))


def op_raise_arm(bones, side="both", deg=85):
    # 抬臂按「相对 T-pose 的绝对仰角」处理，后面叠加的抬臂会覆盖前面的垂手
    for s in _expand_side(side):
        _set(bones, f"upperarm_{s}", "z", _SIDE_SIGN[s] * _num(deg, 85))


def op_arm_forward(bones, side="both", deg=45):
    for s in _expand_side(side):
        _add(bones, f"upperarm_{s}", "y", -_SIDE_SIGN[s] * _num(deg, 45))


def op_arm_back(bones, side="both", deg=30):
    for s in _expand_side(side):
        _add(bones, f"upperarm_{s}", "y", _SIDE_SIGN[s] * _num(deg, 30))


def op_elbow_bend(bones, side="both", deg=75):
    for s in _expand_side(side):
        _add(bones, f"lowerarm_{s}", "y", -_SIDE_SIGN[s] * _num(deg, 75))


def op_wave(bones, side="r"):
    for s in _expand_side(side)[:1]:
        sign = _SIDE_SIGN[s]
        _set(bones, f"upperarm_{s}", "z", sign * 105)
        _set(bones, f"upperarm_{s}", "y", -sign * 15)
        _set(bones, f"lowerarm_{s}", "y", -sign * 55)
        _add(bones, f"hand_{s}", "z", sign * 10)


def op_hands_on_hips(bones, _unused=None):
    for side, sign in _SIDE_SIGN.items():
        _set(bones, f"upperarm_{side}", "z", -sign * 42)
        _set(bones, f"upperarm_{side}", "y", sign * 18)
        _set(bones, f"lowerarm_{side}", "y", -sign * 88)


def op_cross_arms(bones, _unused=None):
    for side, sign in _SIDE_SIGN.items():
        _set(bones, f"upperarm_{side}", "z", -sign * 62)
        _set(bones, f"upperarm_{side}", "y", -sign * 52)
        _set(bones, f"lowerarm_{side}", "y", -sign * 96)


def op_spine_bend(bones, deg=35):
    d = _num(deg, 35)
    _add(bones, "spine_01", "x", d * 0.40)
    _add(bones, "spine_02", "x", d * 0.35)
    _add(bones, "spine_03", "x", d * 0.15)
    _add(bones, "neck_01", "x", d * 0.10)


def op_bow(bones, deg=45):
    op_spine_bend(bones, deg)
    _add(bones, "head", "x", _num(deg, 45) * 0.12)


def op_lean_back(bones, deg=25):
    d = _num(deg, 25)
    _add(bones, "spine_01", "x", -d * 0.45)
    _add(bones, "spine_02", "x", -d * 0.35)
    _add(bones, "neck_01", "x", -d * 0.10)


def op_twist(bones, deg=30):
    d = _num(deg, 30)
    _add(bones, "spine_01", "y", d * 0.30)
    _add(bones, "spine_02", "y", d * 0.40)
    _add(bones, "spine_03", "y", d * 0.30)


def op_side_bend(bones, deg=20):
    d = _num(deg, 20)
    _add(bones, "spine_01", "z", d * 0.35)
    _add(bones, "spine_02", "z", d * 0.45)
    _add(bones, "spine_03", "z", d * 0.20)


def op_head(bones, turn=0, nod=0, tilt=0):
    _add(bones, "neck_01", "y", _num(turn, 0) * 0.4)
    _add(bones, "head", "y", _num(turn, 0) * 0.6)
    _add(bones, "neck_01", "x", _num(nod, 0) * 0.4)
    _add(bones, "head", "x", _num(nod, 0) * 0.6)
    _add(bones, "head", "z", _num(tilt, 0))


def op_squat(bones, deg=60):
    d = _num(deg, 60)
    for side in ("l", "r"):
        _add(bones, f"thigh_{side}", "x", -d * 1.05)
        _add(bones, f"calf_{side}", "x", d * 1.55)
        _add(bones, f"foot_{side}", "x", -d * 0.45)
        _add(bones, f"thigh_{side}", "z", (10 if side == "l" else -10))
    op_spine_bend(bones, d * 0.35)
    op_arms_down(bones, 55)


def op_kneel(bones, side="both"):
    for s in _expand_side(side):
        _set(bones, f"thigh_{s}", "x", -78)
        _set(bones, f"calf_{s}", "x", 118)
    op_spine_bend(bones, 8)
    op_arms_down(bones, 62)


def op_sit(bones, _unused=None):
    for side in ("l", "r"):
        _set(bones, f"thigh_{side}", "x", -88)
        _set(bones, f"calf_{side}", "x", 88)
        _set(bones, f"foot_{side}", "x", -12)
    op_spine_bend(bones, 8)
    op_arms_down(bones, 58)


def op_kick(bones, side="r", deg=70):
    s = _expand_side(side)[0]
    d = _num(deg, 70)
    _add(bones, f"thigh_{s}", "x", -d)
    _add(bones, f"calf_{s}", "x", d * 0.15)
    op_arms_down(bones, 45)


def op_leg_apart(bones, deg=18):
    d = _num(deg, 18)
    _add(bones, "thigh_l", "z", d)
    _add(bones, "thigh_r", "z", -d)


def op_run(bones, _unused=None):
    _set(bones, "thigh_l", "x", -48)
    _set(bones, "calf_l", "x", 62)
    _set(bones, "thigh_r", "x", 34)
    _set(bones, "calf_r", "x", 26)
    for side, sign in _SIDE_SIGN.items():
        _set(bones, f"upperarm_{side}", "z", -sign * 55)
    _set(bones, "upperarm_l", "y", -48)
    _set(bones, "lowerarm_l", "y", -85)
    _set(bones, "upperarm_r", "y", -26)
    _set(bones, "lowerarm_r", "y", 80)
    _add(bones, "spine_01", "x", 10)


def op_t_pose(bones, _unused=None):
    for b in BONES:
        bones[b] = [0.0, 0.0, 0.0]


OPS = {
    "arms_down": (op_arms_down, "双臂自然下垂", {"down": 68}),
    "arms_up": (op_arms_up, "双臂上举", {"deg": 80}),
    "raise_arm": (op_raise_arm, "抬手臂", {"side": "both", "deg": 85}),
    "arm_forward": (op_arm_forward, "手臂前摆", {"side": "both", "deg": 45}),
    "arm_back": (op_arm_back, "手臂后摆", {"side": "both", "deg": 30}),
    "elbow_bend": (op_elbow_bend, "屈肘", {"side": "both", "deg": 75}),
    "wave": (op_wave, "挥手", {"side": "r"}),
    "hands_on_hips": (op_hands_on_hips, "双手叉腰", {}),
    "cross_arms": (op_cross_arms, "双臂抱胸", {}),
    "spine_bend": (op_spine_bend, "躯干前屈", {"deg": 35}),
    "bow": (op_bow, "鞠躬", {"deg": 45}),
    "lean_back": (op_lean_back, "躯干后仰", {"deg": 25}),
    "twist": (op_twist, "躯干扭转", {"deg": 30}),
    "side_bend": (op_side_bend, "躯干侧倾", {"deg": 20}),
    "head": (op_head, "头部转向/点头", {"turn": 0, "nod": 0, "tilt": 0}),
    "squat": (op_squat, "下蹲", {"deg": 60}),
    "kneel": (op_kneel, "跪姿", {"side": "both"}),
    "sit": (op_sit, "坐姿", {}),
    "kick": (op_kick, "踢腿", {"side": "r", "deg": 70}),
    "leg_apart": (op_leg_apart, "双腿分开", {"deg": 18}),
    "run": (op_run, "奔跑", {}),
    "t_pose": (op_t_pose, "T 字站姿", {}),
}


def apply_ops(ops):
    bones = _blank()
    applied = []
    for raw in ops or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("op") or raw.get("name") or "").strip()
        if name not in OPS:
            continue
        fn, label, defaults = OPS[name]
        kwargs = {k: raw.get(k, v) for k, v in defaults.items()}
        snapshot = {b: tuple(v) for b, v in bones.items()}
        try:
            fn(bones, **kwargs)
        except TypeError:
            fn(bones)
        if snapshot != {b: tuple(v) for b, v in bones.items()}:
            applied.append({"op": name, "label": label, "args": kwargs})
    for b in bones:
        bones[b] = [round(v, 2) for v in bones[b]]
    return bones, applied


def ops_catalog():
    out = []
    for name, (_fn, label, defaults) in OPS.items():
        out.append({"op": name, "desc": label, "params": defaults})
    return out


# ---------------------------------------------------------------- 本地规则引擎

_NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?)")


def _degree_in(text, default):
    m = _NUM_RE.search(text)
    if not m:
        return default
    try:
        v = float(m.group(1))
    except Exception:
        return default
    return v if 0 < v <= 170 else default


def _side_in(text, default="both"):
    has_left = any(k in text for k in ("左", "left"))
    has_right = any(k in text for k in ("右", "right"))
    if has_left and not has_right:
        return "l"
    if has_right and not has_left:
        return "r"
    return default


def local_ops(prompt):
    text = (prompt or "").strip()
    low = text.lower()
    ops = []
    if not text:
        return ops

    def hit(*words):
        return any(w in low if w.isascii() else w in text for w in words)

    if hit("t-pose", "tpose", "t字", "t 字"):
        ops.append({"op": "t_pose"})
        return ops

    if hit("跑", "run", "sprint", "冲刺"):
        ops.append({"op": "run"})
        return ops

    if hit("蹲", "squat", "crouch"):
        ops.append({"op": "squat", "deg": _degree_in(text, 60)})
    elif hit("跪", "kneel", "kneeling"):
        ops.append({"op": "kneel", "side": _side_in(text, "both")})
    elif hit("坐", "sit", "seated"):
        ops.append({"op": "sit"})

    if hit("叉腰", "hands on hips", "hand on hip"):
        ops.append({"op": "hands_on_hips"})
    elif hit("抱胸", "交叉手臂", "cross arms", "crossed arms", "双臂交叉"):
        ops.append({"op": "cross_arms"})
    elif hit("挥手", "打招呼", "wave", "greet"):
        ops.append({"op": "wave", "side": _side_in(text, "r")})
    elif hit("举", "raise", "up hand", "举手", "抬起", "抬高") and "抬腿" not in text:
        ops.append({"op": "raise_arm", "side": _side_in(text, "both"), "deg": _degree_in(text, 85)})
    elif hit("伸出手", "前伸", "reach", "伸手"):
        ops.append({"op": "arm_forward", "side": _side_in(text, "both"), "deg": _degree_in(text, 70)})
        ops.append({"op": "elbow_bend", "side": _side_in(text, "both"), "deg": 15})

    if hit("抱头", "手放头", "hands behind head"):
        ops.append({"op": "raise_arm", "side": "both", "deg": 115})
        ops.append({"op": "elbow_bend", "side": "both", "deg": 100})

    if hit("鞠躬", "bow"):
        ops.append({"op": "bow", "deg": _degree_in(text, 45)})
    elif hit("弯腰", "前屈", "bend forward", "bend over"):
        ops.append({"op": "spine_bend", "deg": _degree_in(text, 45)})
    if hit("后仰", "lean back", "向后仰"):
        ops.append({"op": "lean_back", "deg": _degree_in(text, 25)})
    if hit("侧倾", "侧弯", "side bend", "lean side"):
        ops.append({"op": "side_bend", "deg": _degree_in(text, 20)})
    if hit("转身", "扭腰", "twist", "转体"):
        ops.append({"op": "twist", "deg": _degree_in(text, 35)})

    if hit("回头", "look back", "转头", "turn head"):
        ops.append({"op": "head", "turn": _degree_in(text, 45) * (1 if "左" in text else -1)})
    if hit("低头", "nod", "look down", "点头"):
        ops.append({"op": "head", "nod": _degree_in(text, 25)})
    if hit("抬头", "look up"):
        ops.append({"op": "head", "nod": -_degree_in(text, 20)})
    if hit("歪头", "tilt head"):
        ops.append({"op": "head", "tilt": _degree_in(text, 15)})

    if hit("踢", "kick"):
        ops.append({"op": "kick", "side": _side_in(text, "r"), "deg": _degree_in(text, 70)})
    if hit("劈叉", "张开腿", "legs apart", "分开腿"):
        ops.append({"op": "leg_apart", "deg": _degree_in(text, 35)})

    # 没提到手臂时给一个自然的垂手，避免永远是僵硬 T-pose
    arm_words = ("手", "臂", "wave", "raise", "reach", "hip", "arm", "hands", "拳", "掌")
    if not any(w in low if w.isascii() else w in text for w in arm_words):
        if not any(o["op"] in ("raise_arm", "wave", "hands_on_hips", "cross_arms", "run", "t_pose") for o in ops):
            ops.append({"op": "arms_down"})
    return ops


# ---------------------------------------------------------------- 云端引擎

CONFIG_NAME = "prompt_pose_config.json"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"


def _config_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG_NAME)


def load_config():
    cfg = {
        "base_url": DEFAULT_BASE_URL,
        "api_key": "",
        "model": DEFAULT_MODEL,
        "proxy": "",
        "timeout": 60,
    }
    try:
        with open(_config_path(), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            for k in cfg:
                if data.get(k) not in (None, ""):
                    cfg[k] = data[k]
    except FileNotFoundError:
        pass
    except Exception as exc:
        print(f"[arkv.prompt_pose] 读取配置失败：{exc}")
    for k, env in (
        ("base_url", "ARKV_PROMPT_POSE_BASE_URL"),
        ("api_key", "ARKV_PROMPT_POSE_API_KEY"),
        ("model", "ARKV_PROMPT_POSE_MODEL"),
    ):
        v = os.environ.get(env)
        if v:
            cfg[k] = v
    cfg["api_key_set"] = bool(str(cfg.get("api_key") or "").strip())
    return cfg


def config_status():
    cfg = load_config()
    return {
        "cloud_ready": cfg["api_key_set"],
        "base_url": cfg["base_url"],
        "model": cfg["model"],
        "config_file": _config_path(),
    }


def _cloud_ops(prompt):
    import requests

    cfg = load_config()
    if not cfg["api_key_set"]:
        raise RuntimeError("云端未配置：请在 arkv/prompt_pose_config.json 里填 api_key（或用环境变量 ARKV_PROMPT_POSE_API_KEY）")

    catalog = json.dumps(ops_catalog(), ensure_ascii=False)
    system = (
        "你是 3D 人体摆姿势的指令解析器。只能从给定操作目录里挑操作，按顺序组合成一个姿势。\n"
        "操作目录（JSON）：" + catalog + "\n"
        "规则：\n"
        "1. 只输出 JSON：{\"ops\":[{\"op\":\"名称\", ...参数}]}，不要解释、不要代码块。\n"
        "2. side 取值 l / r / both；角度限制 0~170，通常 20~110 之间。\n"
        "3. 每个姿势先用 arms_down 或 raise_arm 定手臂基准，再叠加 elbow_bend / arm_forward 等。\n"
        "4. 最多 6 个操作；描述里没有的动作不要加。\n"
        "5. 「单膝跪地」只跪一条腿，kneel 的 side 用 l 或 r（默认 r），不要用 both。\n"
        "6. 「双手叉腰」「抱胸」已经含了手臂姿态，不要再加 arms_down 或 raise_arm。"
    )
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 400,
    }
    url = str(cfg["base_url"]).rstrip("/") + "/chat/completions"
    proxies = None
    if cfg.get("proxy"):
        proxies = {"http": cfg["proxy"], "https": cfg["proxy"]}
    resp = requests.post(
        url,
        json=payload,
        headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
        timeout=float(cfg.get("timeout") or 60),
        proxies=proxies,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"云端返回 {resp.status_code}：{resp.text[:200]}")
    data = resp.json()
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    text = str(content).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise RuntimeError(f"云端没有返回 JSON：{text[:160]}")
    parsed = json.loads(match.group(0))
    ops = parsed.get("ops")
    if not isinstance(ops, list):
        raise RuntimeError("云端 JSON 缺少 ops 数组")
    return ops


# ---------------------------------------------------------------- 对外入口

def _fixup_ops(ops, prompt):
    """云端偶尔把「单膝跪地」当成双腿跪，这里按原话纠回一条腿。"""
    text = prompt or ""
    for op in ops:
        if not isinstance(op, dict):
            continue
        if op.get("op") == "kneel" and "单膝" in text:
            op["side"] = "r" if "左" not in text else "l"
    return ops


def generate(prompt, engine="auto", base_bones=None):
    prompt = (prompt or "").strip()
    if not prompt:
        return {"status": "error", "message": "先写一句描述，比如「右手举手打招呼」"}
    engine = (engine or "auto").strip().lower()
    note = ""
    used = engine
    ops = []
    try:
        if engine in ("auto", "cloud"):
            status = config_status()
            if status["cloud_ready"]:
                ops = _cloud_ops(prompt)
                used = "cloud"
            elif engine == "cloud":
                return {"status": "error", "message": "云端引擎没配好：arkv/prompt_pose_config.json 里缺 api_key", "engine": "cloud"}
            else:
                used = "local"
                note = "云端未配置，已回落到本地规则引擎"
        if used == "local" or not ops:
            ops = local_ops(prompt)
            if used != "local":
                used = "local"
        ops = _fixup_ops(ops, prompt)
        bones, applied = apply_ops(ops)
        if base_bones:
            for name, val in bones.items():
                base = base_bones.get(name)
                if isinstance(base, (list, tuple)) and len(base) == 3:
                    val[0] = round(val[0] + float(base[0]), 2)
                    val[1] = round(val[1] + float(base[1]), 2)
                    val[2] = round(val[2] + float(base[2]), 2)
        labels = [a["label"] for a in applied]
        return {
            "status": "success",
            "engine": used,
            "prompt": prompt,
            "ops": applied,
            "bones": bones,
            "note": "、".join(labels) if labels else "没认出可用动作，返回了 T 字站姿",
            "message": note,
        }
    except Exception as exc:
        return {"status": "error", "message": f"{type(exc).__name__}: {exc}", "engine": used}