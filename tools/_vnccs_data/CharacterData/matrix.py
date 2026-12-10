# -*- coding: utf-8 -*-
"""4x4 变换矩阵的最小实现（本项目自写）。

上游 ComfyUI_VNCCS_Utils 的 CharacterData/matrix.py 来自 MakeHuman（AGPL-3.0），
本插件不引入该源码。实际用到的只有下面 5 个纯数学函数：
mh_skeleton 用 magnitude / normalize，pose_studio 用 rotx / roty / rotz。

这些都是标准线性代数公式，此处按右手坐标系、入参角度制的约定独立实现，
数值行为与上游保持一致，便于 character.json 的复现。
"""

import math

import numpy as np


def magnitude(v):
    """向量模长。"""
    return math.sqrt(float(np.sum(np.asarray(v, dtype=np.float64) ** 2)))


def normalize(v):
    """向量归一化，零向量原样返回。"""
    m = magnitude(v)
    if m == 0:
        return v
    return v / m


def _sincos(deg):
    """入参为角度，返回 (sin, cos)。"""
    r = math.radians(deg)
    return math.sin(r), math.cos(r)


def rotx(deg):
    """绕 X 轴旋转，入参角度制，返回 4x4。"""
    s, c = _sincos(deg)
    return np.matrix([[1, 0, 0, 0],
                      [0, c, -s, 0],
                      [0, s, c, 0],
                      [0, 0, 0, 1]])


def roty(deg):
    """绕 Y 轴旋转，入参角度制，返回 4x4。"""
    s, c = _sincos(deg)
    return np.matrix([[c, 0, s, 0],
                      [0, 1, 0, 0],
                      [-s, 0, c, 0],
                      [0, 0, 0, 1]])


def rotz(deg):
    """绕 Z 轴旋转，入参角度制，返回 4x4。"""
    s, c = _sincos(deg)
    return np.matrix([[c, -s, 0, 0],
                      [s, c, 0, 0],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]])