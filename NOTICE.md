# 上游声明与权利归属

本仓库是对他人作品的**非官方二次开发**，不代表任何上游项目的官方立场。

## 上游项目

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

## 关于许可证

上游项目的许可证状态以各自仓库为准，本仓库**不擅自为上游内容声明许可**。

本仓库仅包含自己编写的移植层与 UI 代码。如果上游作者认为本仓库的某些内容不当，
请提 issue 或联系仓库维护者，会立即调整或移除相关部分。

## 使用提示

- 请自行确认所用模型、adapter、图库素材在你所在地区的合法性与授权范围
- 生成内容的使用责任由使用者承担