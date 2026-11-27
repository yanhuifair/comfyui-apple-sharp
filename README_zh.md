# ComfyUI Apple SHARP

为 [Apple SHARP](https://huggingface.co/apple/Sharp) 提供的 ComfyUI 节点：从单张图像重建具有绝对尺度的 3D 高斯泼溅（3DGS）场景。

仓库地址：https://github.com/yanhuifair/comfyui-apple-sharp

加载器和推理节点刻意拆开，同一个已加载的检查点可以连续处理多张图像。

## 节点

| 节点 | 输入 | 输出 | 作用 |
| --- | --- | --- | --- |
| **Sharp Model Loader** | `checkpoint`、`device` | `model`（`SHARP_MODEL`） | 加载检查点，并在指定设备上构建预测器。 |
| **Sharp Image to Gaussians** | `model`、`image`、`focal_length_mm` | `gaussians`（`SHARP_GAUSSIANS`） | 对批次中每张图像执行一次前向推理。 |
| **Sharp Save PLY** | `gaussians`、`filename_prefix` | `ply`（`SHARP_PLY`） | 写出 3DGS `.ply` 文件，并输出文件路径。 |
| **Sharp Gaussians to Splat** | `gaussians` | `splat`（`SPLAT`） | 转换为 ComfyUI 原生 splat 对象，可直接连接 **Render Splat**。 |
| **Sharp Save Splat** | `splat`、`filename_prefix` | 无 | 将 splat 写成 `.splat` 文件，保存到 ComfyUI 的 `output/` 目录。 |

典型工作流：`Load Image → Sharp Model Loader → Sharp Image to Gaussians → Sharp Save PLY`，或 `→ Sharp Gaussians to Splat → Render Splat` / `Sharp Save Splat`。

## 安装

在运行 ComfyUI 的 Python 环境中安装 Apple 官方参考实现：

```bash
git clone https://github.com/apple/ml-sharp.git
python -m pip install -e ml-sharp
```

推理只用到 `sharp.models` 和 `sharp.utils.gaussians`。若 `gsplat` 在你的平台上装不上，可以用精简安装：

```bash
python -m pip install -e ml-sharp --no-deps
python -m pip install timm plyfile scipy huggingface-hub
```

本插件的下载选项需要 `huggingface-hub`，兜底下载还需要 `certifi`；ComfyUI-Manager 会按 `requirements.txt` 安装。

## 检查点

`sharp_2572gikvuh.pt` 约 2.8 GB。加载器只显示权重文件名，不显示下载选项。首次运行时即使没有权重，下拉框也会显示 `sharp_2572gikvuh.pt`，执行节点时自动把文件下载到 `ComfyUI/models/apple-sharp/`；也可以手动把文件放到该目录。若 Hugging Face 因代理/TLS 无法访问，加载器会自动回退到 Apple 官方 CDN。模型权重遵循 Apple 的 `apple-amlr` 许可。

## 说明

- `focal_length_mm` 是等效 35mm 焦距；SHARP 官方 CLI 在 EXIF 缺失时默认 30mm。ComfyUI 的图像不携带 EXIF，建议手动填写。
- `device` 支持 `auto`、`mps`、`cuda`、`cpu`。高斯预测在 CUDA、MPS、CPU 上均可用；SHARP 的轨迹渲染（`sharp render` / `--render`）仅支持 CUDA，本插件未暴露该功能。若工作流在 CUDA 机器上保存了 `cuda`，拿到 MPS 机器上打开（或反过来），加载器会自动回退到当前可用的最佳设备并打印提示，而不是直接报错。
- 输入为批次时，每张图像生成一个高斯对象，每个已连接的保存节点各输出一个文件。
- PLY 使用 OpenCV 坐标约定（x 向右、y 向下、z 向前），场景中心约在 `(0, 0, +z)`；第三方查看器可能需要旋转或缩放。
- `splat` 输出使用 ComfyUI 原生 `SPLAT` 张量类型，可直接连接 **Render Splat**、**Transform Splat** 等内置节点；文件导出仍由 **Sharp Save Splat** 负责。
- `.splat` 文件采用网页查看器的 32 字节/高斯格式（float32 xyz + float32 尺度 + uint8 RGBA + uint8 四元数），颜色转为 sRGB，并按尺寸/不透明度排序，与 antimatter15 的转换脚本一致。

## 更新记录

- **1.2.3** — 加载器只显示权重文件名；未下载时也显示 `sharp_2572gikvuh.pt`，首次执行时自动下载。
- **1.2.2** — 首次运行自动下载：HF 不可达时回退到 Apple 官方 CDN。
- **1.2.1** — `splat` 改用 ComfyUI 原生 `SPLAT` 类型，可直接连接 **Render Splat** 等内置节点。
- **1.2.0** — `Sharp Save PLY` 增加 `ply` 输出口；splat 导出拆为转换（输出 `splat`）与保存两个节点。
- **1.1.0** — 新增 **Sharp Gaussians to Splat** 节点，支持 `.splat` 导出。
- **1.0.4** — ComfyUI 封装采用 MIT 许可。
- **1.0.3** — README 底部添加微信赞赏码。
- **1.0.2** — 模型检查点目录改为 `ComfyUI/models/apple-sharp/`。
- **1.0.1** — 跨设备兼容：工作流在 CUDA/MPS 之间迁移时自动回退到可用设备。
- **1.0.0** — 初始版本：独立的加载器、生成节点与 PLY 保存节点。

## 许可

本 ComfyUI 封装采用 [MIT 许可](LICENSE)。SHARP 模型与参考代码版权归 Apple Inc.（2025）所有，仍遵循其原许可，参见 [ml-sharp/LICENSE](https://github.com/apple/ml-sharp/blob/main/LICENSE) 与 [LICENSE_MODEL](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL)。

## 赞赏

如果这个项目对你有帮助，可以请我喝杯咖啡：

<img src="tip.JPG" width="320" />
