# Anima 参考三槽 · Ref Slots（Forge Neo 扩展）

把 ComfyUI 侧的 `anima-role-ref-kv`（Anima DiT self-attention 参考 K/V 注入）移植到 **Forge Neo**，
并套上「人像 / 姿势 / 服装」三槽位配方 UI 与图库选图器。

不需要 ControlNet，不需要拼图，参考图直接以 K/V 形式注入注意力。

> 人像定长相、姿势定构图、服装定造型 —— 三个槽位各自独立，也能任意组合。

> 目录名 `anima-role-ref-kv-forge`、包名 `arkv` 是历史内部代号（arkv = anima ref k/v），展示名统一用「Anima 参考三槽 / Ref Slots」。

---

## 一键部署

**Windows PowerShell**（把第一行的 Forge 根目录改成你的）：

```powershell
$d = "D:\sd-webui-forge-neo-v3.6.8"
git clone https://github.com/373AA/anima-role-ref-kv-forge.git "$d\webui\extensions\anima-role-ref-kv-forge"
& "$d\system\python\python.exe" "$d\webui\extensions\anima-role-ref-kv-forge\install.py" --fetch-adapter
```

**Linux / macOS**：

```bash
d=/opt/sd-webui-forge-neo
git clone https://github.com/373AA/anima-role-ref-kv-forge.git "$d/webui/extensions/anima-role-ref-kv-forge"
"$d/system/python/python.exe" "$d/webui/extensions/anima-role-ref-kv-forge/install.py" --fetch-adapter
```

两条命令做完三件事：clone 进 `webui/extensions/`、跑自检（约 0.2 秒）、前台带进度拉 253 MB 的 adapter 到
`webui/models/Lora/`。之后重启 Forge，面板里就有「Anima 参考三槽」标签页。

- 不想等 adapter 下完就启动：去掉 `--fetch-adapter`，`install.py` 会在后台续传，进度看 `arkv_adapter_download.log`
- 已经装过想升级：`git -C "<Forge根>/webui/extensions/anima-role-ref-kv-forge" pull --ff-only`，重启 Forge
- 没有 git／想离线：下 [Release 分发包](https://github.com/373AA/anima-role-ref-kv-forge/releases/latest) 解压到 `webui/extensions/`
- 姿势解析权重（SAM 3D Body + BiRefNet + Depth-Anything，约 3.5 GB）不在包里，首次点「导入图片 → 生成姿势」时按 `arkv/models` 自动下载
- 不想走自动下载：下 [HF 离线模型包](https://huggingface.co/longxianshen/anima-role-ref-kv-models)，解压到 Forge 根目录即对齐全部路径
- 3D 摆姿势面板可以直接**拖入图片**或 **Ctrl+V 粘贴**当姿势参考（截图不用先存盘）；姿势、体型、机位、灯光等设置会自动记住，关掉重开接着摆
- 开**高清修复（Hires.fix）**时会按第二遍的实际 token 网格再建一套参考 K/V，两遍都注入；网格对不上就跳过并写日志，不会把参考塞错位置
- 槽里放好图后点 `📐 按参考图比例`：把「宽度/高度」改成参考图的宽高比（**面积不变**，1344×640 ↔ 640×1344），夹在 512–2048、对齐 8；勾上「换参考图时自动同步」就每次换图自动跟
- 3D 摆姿势面板里同样有一颗 `📐 画面比例`（在「填入姿势槽」左边）：按取景框的输出宽高比直接改出图尺寸，构图不会因为画幅比例不一致被裁掉

### 相关链接

| 链接 | 用途 |
| --- | --- |
| [Releases（最新分发包）](https://github.com/373AA/anima-role-ref-kv-forge/releases/latest) | 免 git 的离线 zip，含 SHA256 |
| [HF 模型镜像](https://huggingface.co/longxianshen/anima-role-ref-kv-models) | 3.47 GB 整包 zip + 按目录散文件，不含 adapter |
| [扩展索引 URL](https://raw.githubusercontent.com/373AA/anima-extensions-index/main/index.json) | 填进 `Extensions → Available → Extension index URL`，可在列表里直接装 |
| [install.py](install.py) | 启动自检 + adapter 自动下载，Forge 每次启动都会跑 |
| [tools/quick_install.py](tools/quick_install.py) | 已在本机时用脚本更新：`python tools/quick_install.py --forge <Forge根>` |
| [tools/make_dist.py](tools/make_dist.py) / [tools/publish_release.py](tools/publish_release.py) | 打分发包 / 发 Release 附件 |
| [NOTICE.md](NOTICE.md) | 上游版权声明与许可 |
| [AnticPan/Anima-Role-Ref-KV](https://huggingface.co/AnticPan/Anima-Role-Ref-KV) | adapter 原作者仓库（非商业许可） |
| [anhao/ai-pose-gallery-zh](https://github.com/anhao/ai-pose-gallery-zh) | 图库数据来源（运行时浅克隆） |

---

## 上游来源（Upstream）

本插件不是从零实现，主体能力来自以下上游，二次开发部分见「本插件做了什么」。

| 上游 | 出处 | 本插件用到的部分 |
| --- | --- | --- |
| **anima-role-ref-kv** | SimpAI Studio（ComfyUI 自定义节点 `comfy/custom_nodes/anima-role-ref-kv`），配套 adapter `anima-role-ref-kv-v3.1.safetensors` | 核心思路与权重格式：LoRA 式 patch 六个模块（`self_attn.q/k/v/output_proj`、`mlp.layer1/2`）、参考前向抓取每 block 的 K/V、按 RoPE frame 区分主生成与参考流的空间定位 |
| **ai-pose-gallery-zh** | https://github.com/anhao/ai-pose-gallery-zh （作者 anhao，Web Studio） | 图库数据组织（pose / costume / portrait 三库、白模与深度双视图、编号与中文元数据）与选图交互流程 |
| **Forge Neo** | sd-webui-forge-neo | 运行宿主；本插件复用其 `backend/nn/anima.py` 的 `SelfCrossAttention` 与 `Anima.forward` |
| **Anima** | anima_baseV10 / anima_aestheticV11 | 被 patch 的扩散模型 |

**注意**：本仓库**不包含**任何上游模型权重、adapter 文件或图库图片。adapter 需自行放置，
图库数据由运行时 `git clone` 拉取。上游版权归各自作者，详见 [NOTICE.md](NOTICE.md)。

### 本插件做了什么（相对上游的差异）

- 把 ComfyUI 节点移植到 Forge Neo：改写模型加载与 patch 时序，避免在推理态原地改权重
- 三槽位 UI 与配方组装：人像 → 角色流（RoPE frame 10）、姿势 → 姿势流（frame 20，空间坐标铺满）、服装 → 只进提示词
- 图库选图器：全屏弹窗、三库切换、白模/深度视图、分类筛选、中文搜索、卡片悬浮完整信息
- 前端热更新：选图器 JS 走后端路由（`no-store`），改完刷新页面即生效，不必重启 Forge

---

## 安装

上面的一键部署是最短路径。习惯用网页端的，下面四种任选一种，效果一样。

**方式一：Install from URL（最省事）**

`Extensions → Install from URL`，粘贴：

```
https://github.com/373AA/anima-role-ref-kv-forge.git
```

点 Install，装完重启 UI。

**方式二：从扩展索引里装**

`Extensions → Available`，把 `Load from:` 右边的 **Extension index URL** 输入框换成下面这个，点 `Load from`，列表里会出现「Anima 参考三槽 · Ref Slots」，点 Install：

```
https://raw.githubusercontent.com/373AA/anima-extensions-index/main/index.json
```

（官方索引 `AUTOMATIC1111/stable-diffusion-webui-extensions` 自 2024 年底起停更，提交的 PR 不会汇编进 `index.json`，所以这里用自建索引。）

**方式三：手动放目录**

把本目录放到 `webui/extensions/anima-role-ref-kv-forge/`。

**方式四：仓库已在本机时用脚本更新**

```bash
python tools/quick_install.py --forge "D:\sd-webui-forge-neo-v3.6.8"
```

会自动 clone（或 `ff-only` 更新）到 `webui/extensions/`、拉指定分支、跑一遍 `install.py`。重复执行即更新。

### 装完后的自检（install.py）

Forge 每次启动都会跑根目录的 `install.py`，它只做三件事，耗时 0.2 秒左右：

1. **adapter 自检**：`models/Lora` 里没有 `*role-ref-kv*.safetensors` 时，丢一个后台进程去原作者仓库
   （`AnticPan/Anima-Role-Ref-KV`，hf-mirror 加速）下 253 MB 的 v3.1，断点续传，进度写
   `arkv_adapter_download.log`。下完刷新页面，Adapter 下拉里就有了。
   不想自动下：`ARKV_AUTO_ADAPTER=0`；想前台带进度下：`python install.py --fetch-adapter`。
2. **可选依赖**：`transformers`（深度图）、`ultralytics`（人脸框）、`onnxruntime`（DWPose）、`cv2`，
   缺哪个就打印对应 `pip install`。不替你装，避免顶掉 Forge 自己的 torch 版本。
3. **素材完整性**：`character.json`、MakeHuman 体型数据、3D 面板 JS 缺一个就报「安装不完整」。

启动日志出现以下两行即正常：

```
[Anima RoleRefKV] SelfCrossAttention 已打补丁
[ARKV Gallery] 图库路由已注册 8/8
```

### 首次运行的网络开销

| 时机 | 内容 | 大小 | 能不能关 |
| --- | --- | --- | --- |
| 首次启动 | adapter（install.py 后台） | 253 MB | `ARKV_AUTO_ADAPTER=0` |
| 首次启动 | 图库镜像浅克隆（后台线程） | ~1.1 GB | `ARKV_AUTO_PULL=0` |
| 首次「导入图片 → 生成姿势」 | SAM 3D Body + BiRefNet（+ 可选 DWPose） | ~2.9 GB | 不放模型就只用 DWPose 兜底 |
| 首次切到深度视图 | Depth-Anything-V2 Base | 372 MB | 不用深度视图就不下 |

### 分发包

不想用 git 的人可以直接下载离线包（zip 解压后放进 `webui/extensions/` 即可）：

https://github.com/373AA/anima-role-ref-kv-forge/releases/latest

`python tools/make_dist.py --tag vX.Y.Z` 按 git 已跟踪文件打 zip（天然不含任何权重，
脚本还会再拦一次 `*.safetensors/.ckpt/.pth/.pt`），产出 `dist/` 下的 zip + SHA256。
发布到 GitHub Release 附件：`python tools/publish_release.py --tag vX.Y.Z`（需要 `GITHUB_TOKEN`）。

### 离线模型包（HuggingFace）

自动下载不稳时，直接拿整包权重（**3.47 GB**，12 个文件，不含 adapter）：

https://huggingface.co/longxianshen/anima-role-ref-kv-models/blob/main/arkv-models-2026-12-13-noadapter.zip

```bash
unzip arkv-models-2026-12-13-noadapter.zip -d <Forge 根目录>
# → webui/extensions/anima-role-ref-kv-forge/arkv/models/{sam3dbody,depth,birefnet,controlnet}/...
```

- 包内层级就是 Forge 根目录，解压即对位；包根 `README_MODELS.txt` 带逐文件字节数与 SHA256
- SHA256：`f98c97df45ad2da35dc6f28e3cdedd801611a0ca1dcb0d23859b069cc0567cc2`
- adapter 不在包里（原作者非商业许可），仍由 `python install.py --fetch-adapter` 从原站拉
- 同一仓库也有按目录的散文件，可以只挑需要的：`hf download longxianshen/anima-role-ref-kv-models --include "depth/*" --local-dir ./models`
- 本地自己重打包：`python tools/pack_models.py --forge <Forge根> --no-adapter`（`--no-optional` 再去掉 DWPose 兜底）

## 图库

按以下顺序查找 `ai-pose-gallery-zh` 镜像：环境变量 `ARKV_GALLERY_ROOT` → 用户主目录 →
插件相对位置 → 插件目录下的 `arkv/local_paths.py`（本机私有，不随仓库分发）。
都没有时启动后台 `git clone --depth 1` 拉取 `anhao/ai-pose-gallery-zh`。

| 环境变量 | 作用 |
| --- | --- |
| `ARKV_GALLERY_ROOT` | 指定图库镜像根目录 |
| `ARKV_AUTO_PULL=0` | 关闭启动时的 `git pull` 增量更新 |

---

## 用法：三槽位任意组合

| 人像 | 姿势 | 服装 | KV 注入 | 提示词 |
| --- | :---: | :---: | --- | --- |
| ✓ | | | 角色流 frame 10 | 原样 |
| | ✓ | | 姿势流 frame 20 | 原样 |
| | | ✓ | 无 | 原样 + 服装关键词 |
| ✓ | ✓ | | 双路拼接（角色在前） | 原样 |
| ✓ | | ✓ | 角色流 | 原样 + 服装关键词 |
| | ✓ | ✓ | 姿势流 | 原样 + 服装关键词 |
| ✓ | ✓ | ✓ | 双路拼接 | 原样 + 服装关键词 |

- **每个槽只看自己有没有内容**，空就跳过，有就参与；有几个就叠几个
- 服装、画风属于提示词层，两个图槽都空时照样生效，只是不注入 KV
- 关掉「启用插件」= 完全不动提示词，也不注入 KV
- 想关掉某个槽：点槽位右上角 ×，或把服装关键词删空（选中记录会同步清除，不会被后端捡回来）

## 参数

实测定档，**参考强度 1.0 · MP 0.5625**。

- 姿势不跟随 → 先加参考强度：0.6 基本失效，1.0 起效，超过 1.2 只增加失真、不再增强跟随
- 不要把 MP 当强度用：MP 到 1.0 时参考图占满画布，主体被挤出构图
- 只放姿势时，姿势图建议用**深度图**或**素体白模**，写实照片会把材质和背景一起带进来

## 人脸提取（可选）

人像槽最前面是一个无模型的视图切换图标按钮，下面四个动作图标按钮各并排自己的模型下拉（按钮仅图标、44px 宽）：

| 图标 | 作用 | 并排的模型下拉 |
| --- | --- | --- |
| 🔄 | 在 原图 / 矩形脸 / 仅脸 / 头发 / 全身 间循环；KV 用当前槽位显示的那张（无模型） | — |
| 🔍 | 框模型检测，出矩形裁脸 | 框模型（`face_yolov8m.pt` 等） |
| ✂️ | 脸部分割，只抠脸部 | 脸部分割（`*_face_seg.pt`） |
| 💇 | 头+发分割，保留整头与发型 | HeadHair 类模型（`Anzhc HeadHair seg y8m.pt`） |
| 🧍 | 人物分割，抠出可见整个人物 | 人物分割（`person_*-seg.pt`） |

- **不依赖 ADetailer 扩展**：检测/分割推理由插件自带（`arkv/face_detect.py`，直接用 ultralytics），
  没装 ADetailer 扩展也能用。
- 每个下拉留「自动」按规则找对应模型，也可手动选任意 `.pt`。
- **模型存放**：框 / 分割 `.pt` 放到 `webui/models/adetailer` 或 `webui/models/ultralytics`（路径约定不变），
  下拉会自动列出这两个目录下全部 `.pt`；权重**不随本仓库分发**，来源见下表。
- 分割抠脸质量取决于所选模型；动漫脸模型用到写实照片上额头/头发可能有缺块，属模型本身局限。

### 模型来源（检测 / 分割）

| 用途 | 本地模型 | 原作者出处 | 许可 |
| --- | --- | --- | --- |
| 框检测（🔍） | `face_yolov8m.pt` / `face_yolov8n.pt` / `face_yolov8s.pt` / `face_yolov8n_v2.pt` / `face_yolov9c.pt` | HF [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer)（GitHub [Bing-su/adetailer](https://github.com/Bing-su/adetailer)） | AGPL-3.0，以上游为准 |
| 仅脸分割（✂️） | `99coins_anime_girl_face_m_seg.pt` | Civitai [#1076050](https://civitai.com/models/1076050)（作者 99coins；原站是 zip 包，解压后取 `.pt`） | 以上游仓库为准 |
| 头+发分割（💇） | `Anzhc HeadHair seg y8m.pt`（另有 `y8n`） | HF [Anzhc/Anzhcs_YOLOs](https://huggingface.co/Anzhc/Anzhcs_YOLOs) | 以上游仓库为准 |
| 人物分割（🧍） | `person_yolov8m-seg.pt` / `person_yolov8n-seg.pt` / `person_yolov8s-seg.pt` | HF [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) | AGPL-3.0，以上游为准 |

## 已知限制

- 仅验证 Anima 2B（28 blocks）；2.9B（40 blocks）的块索引重映射未实现
- 姿势流会连体型一起跟随，参考图腿粗则出图腿粗
- 参考图与生成画幅比例差异大时，姿势朝向可能被误读（如正面直立被解读成仰面贴地）
- 俯卧双腿上抬这类极端姿势会解剖崩坏，属模型泛化上限
- 与 ControlNet-LLLite（如 `anima-lllite-pose`）互斥，需用未 patch 的 Anima

---

## 目录结构

```
anima-role-ref-kv-forge/
├── arkv/
│   ├── gallery.py        图库索引 + FastAPI 路由 + git 同步 + client.js 路由
│   ├── recipe.py         12 种画风预设 + 三槽位 → 提示词组装
│   ├── face_detect.py    自带 YOLO 检测/分割推理（不依赖 ADetailer 扩展）
│   └── client/gallery.js 选图器实现（走后端路由，改完刷新即生效）
├── scripts/
│   └── anima_role_ref_kv.py  KV 核心 + Script + ApiScript
└── javascript/
    └── arkv_gallery.js   引导层 loader
```

## 建议的仓库 topics

`forge-neo` `stable-diffusion` `anima` `comfyui` `pose-reference` `kv-injection`

## 收录到 WebUI 扩展列表

WebUI（A1111）与 Forge / Forge Neo 共用同一份扩展索引：
[AUTOMATIC1111/stable-diffusion-webui-extensions](https://github.com/AUTOMATIC1111/stable-diffusion-webui-extensions)。
Forge Neo 没有独立的索引仓库，要出现在「Extensions → Available」里，只能提交到这个仓库。

已备好可直接提交的条目：[index-entry/anima-role-ref-kv.json](index-entry/anima-role-ref-kv.json)

1. Fork 该仓库
2. 把上面这个 json 放进 fork 的 `extensions/` 目录（文件名随意，用扩展名即可）
3. 提 Pull Request，**目标分支选 `extensions`**（不是 master）
4. 合并后由 GitHub Actions 自动汇编进 master 的 `index.json`，`added` 日期自动填充

注意：不要直接改 `index.json`；扩展必须在本机能正常跑通才会被收录；审核不保证通过。