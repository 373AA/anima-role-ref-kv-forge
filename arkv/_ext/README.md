# `_ext` —— 随插件分发的推理代码

这里的代码**不是本仓库写的**，是从 SimpAI Studio 侧原样复制过来的，
目的是让 Pose Studio 的「导入图片」功能在只装了 Forge Neo 的机器上也能用，
不必先装一遍 SimpAI。

`arkv/sam3d_service.py` 启动时把这个目录插到 `sys.path`（在 `_vendor` 之后），
所以 `import vnccs_sam3d`、`from enhanced import layerforge_openpose`、
`from extras.easy_dwpose...` 都从这里解析。

## 目录来源

| 目录 | 原位置 | 说明 |
| --- | --- | --- |
| `vnccs_sam3d/` | `comfy/custom_nodes/ComfyUI_VNCCS_Utils/vnccs_sam3d` | SAM 3D Body 推理链 + Meta 的 `sam_3d_body` 源码树（含 `licenses/`） |
| `enhanced/layerforge_openpose.py` | `SimpAI_Studio/enhanced/layerforge_openpose.py` | OpenPose/DWPose 检测入口 |
| `enhanced/dwpose_torchscript/` | `SimpAI_Studio/enhanced/dwpose_torchscript` | TorchScript 版 det/pose 加载器 |
| `extras/easy_dwpose/` | `SimpAI_Studio/extras/easy_dwpose` | DWPose 检测/绘制实现 |
| `ldm_patched/` | —— | **本仓库新写的替身**：Forge 里没有 ComfyUI 的 `ldm_patched`，只补 `easy_dwpose` 用到的 `get_torch_device()` 等几个函数 |

## 与上游的差异

- `vnccs_sam3d`、`extras/easy_dwpose`、`enhanced/*` 均为**原样复制**，未改动逻辑
- 去掉了 `__pycache__` / `.pyc`
- `ldm_patched/` 是本仓库新写的空壳，不属于任何上游项目

## 运行时补的替身（在 `sam3d_service.py` 里，不在本目录）

- `folder_paths`：只提供 `models_dir` 等几个属性，指向解析出的权重根目录
- `modules.config`：只提供 `paths_controlnet` 与 `downloading_controlnet_dwpose()`
- `modules.model_loader`：只提供 `load_file_from_url()`，转发到插件自己的下载器

## 授权

- `vnccs_sam3d` 及其中的 `sam_3d_body` 许可见 `vnccs_sam3d/licenses/`
  （含 `LICENSE`、`LICENSE-SAM`、`LICENSE-MHR`、`THIRD_PARTY_NOTICES`）
- `easy_dwpose` / `dwpose_torchscript` / `layerforge_openpose.py` 来自 SimpAI 侧，
  上游许可请以其原仓库为准
- 完整第三方声明见仓库根目录 `NOTICE.md`