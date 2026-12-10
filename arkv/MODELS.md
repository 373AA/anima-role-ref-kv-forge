# 姿势解析模型（Pose Studio 图片导入）

插件本身不打包权重。首次使用「导入图片 → 生成姿势」时，如果本机没有这些文件，
插件的后台服务会自己把它们下下来，下完自动继续，不用重启也不用手动操作。

下面这份说明是给需要离线部署、或者想自己管权重的人看的。

---

## 一、放在哪里

权重根目录由 `arkv/sam3d_config.json` 的 `models_root` 决定。留空（默认）时按顺序自动探测：

1. `arkv/models`（插件自带，自动下载默认落这里）
2. `<ComfyUI>/models`（Forge 的标准模型目录）
3. `<插件根>/../../models`

插件不读取任何外部软件的目录，全部权重都在上表范围内自给自足。

也可以在 `models_root` 里写一个绝对路径，插件就只用那个目录。

目录结构（相对 `models_root`）：

```
models/
├── sam3dbody/
│   ├── model.ckpt                          2.0 GB   ← 必需
│   ├── model_config.yaml                   1.5 KB   ← 必需
│   └── assets/
│       └── mhr_model.pt                    664 MB   ← 必需
├── birefnet/
│   └── BiRefNet_lite/
│       ├── model.safetensors               169 MB   ← 必需
│       ├── config.json                     410 B    ← 必需
│       ├── birefnet.py                     90 KB    ← 必需
│       └── BiRefNet_config.py              298 B    ← 必需
└── controlnet/
    ├── yzd-v/DWPose/
    │   └── yolox_l.onnx                    207 MB   ← 可选（OpenPose 兜底）
    └── hr16/DWPose-TorchScript-BatchSize5/
        └── dw-ll_ucoco_384_bs5.torchscript.pt  123 MB  ← 可选（OpenPose 兜底）
```

必需项合计约 **2.9 GB**，全部（含可选）约 **3.2 GB**。

---

## 二、下载链接

插件优先从自建镜像仓库 `longxianshen/anima-role-ref-kv-models` 取，取不到再回退到各组件原作者仓库。
镜像仓库的目录结构与本文第一节完全一致，因此单个文件也可以直接用相对路径拼出来。

国内直连 `huggingface.co` 经常不通，插件默认走镜像 `https://hf-mirror.com`。
把下面链接里的 `{EP}` 换成镜像或原站即可：

### 自建镜像（首选）

`{EP}/longxianshen/anima-role-ref-kv-models/resolve/main/<第一节里的相对路径>`

例如 `{EP}/longxianshen/anima-role-ref-kv-models/resolve/main/sam3dbody/model.ckpt`

公开仓库地址：https://huggingface.co/longxianshen/anima-role-ref-kv-models
（949 个文件 / 约 3.4 GB，搬运自各组件原作者仓库，版权归原作者）

仓库里除这三组权重，还放了离线导出工具要用的 MakeHuman 资产
（`tools/_vnccs_data/CharacterData/makehuman/`，603 文件 / 117 MB，CC0），
用 `python tools/fetch_makehuman.py` 拉取，与运行时权重无关。

### SAM 3D Body（原作者）

| 文件 | 链接 |
| --- | --- |
| `model.ckpt` | `{EP}/jetjodh/sam-3d-body-dinov3/resolve/main/model.ckpt` |
| `model_config.yaml` | `{EP}/jetjodh/sam-3d-body-dinov3/resolve/main/model_config.yaml` |
| `assets/mhr_model.pt` | `{EP}/jetjodh/sam-3d-body-dinov3/resolve/main/assets/mhr_model.pt` |

`{EP}` = `https://hf-mirror.com`（默认）或 `https://huggingface.co`

### DWPose（原作者，可选）

| 文件 | 链接 |
| --- | --- |
| `yolox_l.onnx` | `{EP}/yzd-v/DWPose/resolve/main/yolox_l.onnx` |
| `dw-ll_ucoco_384_bs5.torchscript.pt` | `{EP}/hr16/DWPose-TorchScript-BatchSize5/resolve/main/dw-ll_ucoco_384_bs5.torchscript.pt` |

### BiRefNet lite

镜像里四个文件齐全；原作者 `ZhengPeng7/BiRefNet_lite` 只有同名平铺的前三个，`BiRefNet_config.py` 是
VNCCS 侧的适配代码，仅镜像提供。

| 文件 | 链接 |
| --- | --- |
| `model.safetensors` | `{EP}/longxianshen/anima-role-ref-kv-models/resolve/main/birefnet/BiRefNet_lite/model.safetensors` |
| `config.json` | 同上，换文件名 |
| `birefnet.py` | 同上，换文件名 |
| `BiRefNet_config.py` | 同上，换文件名 |

---

## 三、自动下载怎么工作

- 服务启动时先做一次文件自检，只补缺的那几个，已经存在的（哪怕版本略旧）不会重下、不会被覆盖
- 下载中先写 `.part` 临时文件，支持断点续传；完成后校验大小，再原子改名
- 进度可以在 `GET http://127.0.0.1:8199/health` 的 `models` 字段看到：
  `phase`（downloading / ready / error）、`percent`、`current`、`speed_bps`
- 前端点「导入」时如果撞上正在下载，会显示进度条并等它下完，然后自动继续解析
- 下载源在 `sam3d_config.json` 的 `hf_endpoint` 里改，默认 `https://hf-mirror.com`
- 单个文件先试自建镜像，镜像不通或校验失败会自动回退到原作者仓库，两个都失败才算这次下载失败

---

## 四、常见情况

**想完全离线**：按上面的目录结构把文件放好，`models_root` 指到那个目录，服务启动后自检通过就不会联网。

**只想要兜底、不要 SAM 3D Body**：不放 `sam3dbody`，只放 `controlnet` 下的两个 DWPose 文件。缺点是 DWPose 对二次元图、半身照效果差，容易只剩头或髋部缺失导致人偶变形。

**下载老是失败**：多半是网络。可以直接用浏览器把上面链接里的文件下下来，按目录结构放好即可，插件会认为是准备好了。

---

模型来源与授权：SAM 3D Body 来自 `jetjodh/sam-3d-body-dinov3`，DWPose 来自 `yzd-v/DWPose` 与 `hr16/DWPose-TorchScript-BatchSize5`，BiRefNet lite 来自 `ZhengPeng7/BiRefNet`。使用前请各自确认原始仓库的许可条款。