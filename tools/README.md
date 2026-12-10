# tools/ — 离线构建工具

这里的脚本**不会被 Forge 自动加载**，只在需要重新生成静态产物时手动运行。

> 注意：`tools/` 是安全目录，`scripts/` 才是 Forge 扩展的自动加载目录。
> 任何一次性工具都不能放进 `scripts/`，否则每次启动 Forge 都会执行它。

---

## export_character.py

重新生成白模人偶网格数据 `arkv/client/pose3d/character.json`（顶点 / 三角面 / 骨骼 / 蒙皮权重）。

```powershell
<forge>\system\python\python.exe tools\export_character.py
```

产物约 2.44 MB，前端静态加载，Forge 运行时不需要任何 MakeHuman 相关依赖。
**日常使用不需要跑这个脚本**，仓库里已带好生成结果。

### 依赖全在插件内

`tools/_vnccs_data/` 是随插件携带的一份最小运行环境：

```
_vnccs_data/
├── CharacterData/
│   ├── makehuman/            603 文件 / 117 MB，MakeHuman 资产（CC0）
│   ├── matrix.py             自写实现（上游是 AGPL，未引入）
│   ├── mh_parser.py          VNCCS 代码（MIT）
│   ├── mh_skeleton.py        VNCCS 代码（MIT）
│   ├── mesh_processing.py    VNCCS 代码（MIT）
│   ├── obj_loader.py         VNCCS 代码（MIT）
│   └── transformations.py    Christoph Gohlke（BSD-3，见 LICENSES/）
└── nodes/
    └── pose_studio.py        VNCCS 代码（MIT），取其数据加载与体型求解部分
```

脚本不读取插件目录以外的任何文件。

### 数据目录被 git 忽略

`_vnccs_data/CharacterData/makehuman/`（117 MB）在 `.gitignore` 内，不进仓库。
换机克隆后若需要重新生成 `character.json`，从任一 `ComfyUI_VNCCS_Utils` 里把
`CharacterData/makehuman/` 整目录复制到该位置即可，目录层级保持不变：

```
.../ComfyUI_VNCCS_Utils/CharacterData/makehuman/  →  tools/_vnccs_data/CharacterData/makehuman/
```

只跑插件本身不需要这一步。

### 复现性

用本目录数据重新生成的结果与原 `character.json` 对比：
顶点 57474 个位置偏差 0.000e+00、三角面索引完全一致、53 根骨骼头位置偏差 0.000e+00、
52 组蒙皮权重最大偏差 1.192e-07（float32 舍入）。