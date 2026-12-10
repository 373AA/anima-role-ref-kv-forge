# 上游声明与权利归属

本仓库是对他人作品的**非官方二次开发**，不代表任何上游项目的官方立场。

## 一、上游项目

### 1. anima-role-ref-kv（核心能力来源）

- 出处：SimpAI Studio 内置的 ComfyUI 自定义节点 `comfy/custom_nodes/anima-role-ref-kv`
- 提供：参考 K/V 注入的实现思路、LoRA 式 patch 结构、adapter 权重格式
  （`anima-role-ref-kv-v3.1.safetensors`）
- 本仓库不含该 adapter 权重文件，需使用者自行获取

### 2. ai-pose-gallery-zh（图库与交互来源）

- 出处：https://github.com/anhao/ai-pose-gallery-zh
- 作者：anhao（Web Studio）
- 提供：姿势 / 服装 / 人像三库的数据组织方式、编号与中文元数据、白模与深度双视图、
  选图交互流程
- 本仓库不含任何图库图片或元数据，全部由运行时 `git clone` 拉取

### 3. Forge Neo

- 出处：sd-webui-forge-neo
- 提供：运行宿主，以及 `backend/nn/anima.py` 中被 patch 的 `SelfCrossAttention`

### 4. Anima

- 被 patch 的扩散模型（`anima_baseV10` / `anima_aestheticV11`）
- 本仓库不含模型权重

## 二、随包分发的第三方组件

Pose Studio（3D 白模摆姿势）这一块移植自下列项目，**相关源文件已随本仓库分发**，
以便插件在 Forge 内自包含运行、不依赖使用者本机是否装过 SimpAI。

### 1. VNCCS Utils / Pose Studio —— MIT

- 出处：`ComfyUI_VNCCS_Utils`（SimpAI Studio 的 `comfy/custom_nodes/` 下）
- 许可：MIT License，Copyright (c) 2025 MiuProject
- 对应文件：
  - `arkv/client/pose3d/` 下除 three.js 相关外的全部 JS
    （`vnccs_pose_studio.js`、`vnccs_pose_studio_core.js`、
    `vnccs_mixamo_import.js`、`vnccs_openpose_import.js`、`vnccs_hand_presets.js` 等）
  - `arkv/character_data/` 下 VNCCS 自有的 Python
    （`__init__.py`、`mh_parser.py`、`mh_skeleton.py`、`mesh_processing.py`、`obj_loader.py`）
  - 姿势模板 `arkv/client/pose3d/poses/`、角色定义 `character.json`
- 本仓库对其所做的修改：改为 ESM 相对导入、抽离 Forge 侧 shim（`forge_shim.js`）、
  接入本插件自己的图片导入服务与姿势库接口、界面中文化
- **上游 MIT 许可证全文见 `LICENSES/VNCCS-MIT.txt`**

### 2. MakeHuman 资产 —— CC0 1.0

- 出处：http://www.makehumancommunity.org
- 对应目录：`arkv/character_data/makehuman/`
  （`data/targets/`、`data/3dobjs/`、`data/rigs/`、`data/modifiers/`、缩略图等）
- 资产许可：**CC0 1.0 Universal**（见 `arkv/character_data/makehuman/LICENSE.ASSETS.md`）
- 源码许可：MakeHuman 的**程序源码为 AGPL v3**（见 `arkv/character_data/makehuman/LICENSE.md`）
- **本仓库不包含 MakeHuman 的任何程序源码**。原移植链里曾用过一份
  MakeHuman 的 `matrix.py`，但只用到其中两个纯数学函数（向量长度、归一化），
  已改为在本仓库内自行实现（`mh_skeleton.py` 的 `_magnitude` / `_normalize`），
  该 AGPL 文件已从仓库移除。
- 因此本仓库与 MakeHuman 源码之间不存在 AGPL 派生关系；随包分发的只有 CC0 资产。

### 3. three.js —— MIT

- 出处：https://github.com/mrdoob/three.js
- 许可：MIT License，Copyright © 2010-2025 three.js authors
- 对应文件：`arkv/client/pose3d/three.module.js`、
  `arkv/client/pose3d/OrbitControls.js`、`arkv/client/pose3d/TransformControls.js`

### 4. transformations.py —— BSD 3-Clause

- 出处：Christoph Gohlke 的 `transformations.py`
  （http://www.lfd.uci.edu/~gohlke/code/transformations.py.html）
- 许可：BSD 3-Clause，Copyright (c) 2006-2012, Christoph Gohlke
- 对应文件：`arkv/character_data/transformations.py`（未修改）

### 5. 第三方 Python 包（`arkv/_vendor/`）

为让插件在 Forge 自带 Python 里跑通 SAM 3D Body 的推理链，下列包以源码形式随包分发：

| 包 | 许可 | 用途 |
| --- | --- | --- |
| `fsspec` | BSD 3-Clause | 权重/文件访问依赖 |
| `roma` | BSD 3-Clause | 旋转矩阵运算 |
| `pytorch_lightning` | Apache-2.0 | SAM 3D Body 依赖 |
| `lightning_utilities` | Apache-2.0 | 同上 |
| `lightning_fabric` | Apache-2.0 | 同上 |
| `torchmetrics` | Apache-2.0 | 同上（内含 24 KB 的 LPIPS 小权重，实际未启用） |

各包完整许可证文本随包保留在其 `*.dist-info/` 目录下。

### 6. 模型权重（不随本仓库分发）

以下权重**不包含**在本仓库中，由使用者按 `arkv/MODELS.md` 自行下载，
或由插件在后台自动拉取：

| 权重 | 出处 | 说明 |
| --- | --- | --- |
| SAM 3D Body（`sam3dbody/`） | HuggingFace `jetjodh/sam-3d-body-dinov3` | 参考图 → 3D 人体姿势，许可以上游仓库为准 |
| BiRefNet-lite | HuggingFace `ZhengPeng7/BiRefNet_lite`（搬运镜像 `longxianshen/anima-role-ref-kv-models`） | 人体抠图，许可以上游仓库为准 |
| DWPose（`yolox_l.onnx`、`dw-ll_ucoco_384_bs5.torchscript.pt`） | HuggingFace `yzd-v/DWPose`、`hr16/DWPose-TorchScript-BatchSize5` | OpenPose 兜底链路，可选，许可以上游仓库为准 |
| 人脸框检测（`face_yolov8m/n/s.pt`、`face_yolov9c.pt` 等） | HuggingFace `Bingsu/adetailer`（GitHub `Bing-su/adetailer`，AGPL-3.0） | 人像槽 🔍 矩形裁脸，许可以上游仓库为准 |
| 仅脸分割（`99coins_anime_girl_face_m_seg.pt`） | Civitai 模型 [#1076050](https://civitai.com/models/1076050)（作者 99coins） | 人像槽 ✂️ 仅脸抠脸，原站为 zip 包，许可以上游为准 |
| 头+发分割（`Anzhc HeadHair seg y8m/y8n.pt`） | HuggingFace `Anzhc/Anzhcs_YOLOs`（作者 Anzhc） | 人像槽 💇 整头+发型抠脸，许可以上游仓库为准 |
| 人物分割（`person_yolov8m/n/s-seg.pt`） | HuggingFace `Bingsu/adetailer` | 人像槽 🧍 全身抠人，许可以上游仓库为准 |

所有文件统一有自建镜像 `longxianshen/anima-role-ref-kv-models`（公开，仅搬运，
版权归各原作者），插件默认先取镜像、失败再回原作者仓库。

### 7. 图片导入推理链（`arkv/_ext/`）

Pose Studio 的「导入图片」需要 SAM 3D Body 与 DWPose 两套推理代码。为了让插件在
只装了 Forge Neo 的机器上也能用，这部分代码从 SimpAI 侧**原样复制**进插件：

| 目录 | 原位置 | 许可 |
| --- | --- | --- |
| `arkv/_ext/vnccs_sam3d/` | VNCCS Utils 的 `vnccs_sam3d` | 见该目录 `licenses/`（含 SAM / MHR 许可与 `THIRD_PARTY_NOTICES`） |
| `arkv/_ext/enhanced/layerforge_openpose.py` | SimpAI `enhanced/` | 以 SimpAI 上游为准 |
| `arkv/_ext/enhanced/dwpose_torchscript/` | SimpAI `enhanced/` | 以 SimpAI 上游为准，DWPose 原作为 `yzd-v/DWPose` / `hr16/DWPose-TorchScript-BatchSize5` |
| `arkv/_ext/extras/easy_dwpose/` | SimpAI `extras/easy_dwpose` | 以 SimpAI 上游为准 |
| `arkv/_ext/ldm_patched/` | —— | **本仓库新写**的最小替身（Forge 没有 ComfyUI 的 `ldm_patched`） |

上述代码均未改动逻辑，只去掉了 `__pycache__` / `.pyc`。
`models.config` / `models.model_loader` / `folder_paths` 由 `arkv/sam3d_service.py`
用轻量替身顶掉，避免为了几个函数把 SimpAI 主程序整条依赖链拉起来。

### 8. Mixamo 动画数据

- `vnccs_mixamo_import.js` 只是导入器，本仓库不包含 Mixamo 的模型或动画资源
- 使用者若导入 Mixamo 素材，需自行遵守 Adobe 的使用条款

## 关于许可证

- 本仓库**自己编写**的部分：移植层、Forge shim、`arkv/` 下自有的服务与接口代码、
  UI 中文化层等。
- 随包分发的第三方内容按上文各自许可执行；本仓库**不擅自为上游内容重新声明许可**。
- 如果上游作者认为本仓库的某些内容不当，请提 issue 或联系仓库维护者，
  会立即调整或移除相关部分。

## 使用提示

- 请自行确认所用模型、adapter、图库素材在你所在地区的合法性与授权范围
- 生成内容的使用责任由使用者承担