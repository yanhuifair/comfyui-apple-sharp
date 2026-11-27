# ComfyUI Apple SHARP

ComfyUI nodes for [Apple SHARP](https://huggingface.co/apple/Sharp) — single-image monocular view synthesis into metric 3D Gaussian splats.

Repository: https://github.com/yanhuifair/comfyui-apple-sharp

The loader and the inference node are deliberately separate so one loaded checkpoint can feed multiple images.

## Nodes

| Node | Inputs | Output | Purpose |
| --- | --- | --- | --- |
| **Sharp Model Loader** | `checkpoint`, `device` | `model` (`SHARP_MODEL`) | Loads the checkpoint and builds the predictor on the selected device. |
| **Sharp Image to Gaussians** | `model`, `image`, `focal_length_mm` | `gaussians` (`SHARP_GAUSSIANS`) | Runs one feedforward pass per image in the batch. |
| **Sharp Save PLY** | `gaussians`, `filename_prefix` | `ply` (`SHARP_PLY`) | Writes 3DGS `.ply` files and outputs their paths. |
| **Sharp Gaussians to Splat** | `gaussians` | `splat` (`SPLAT`) | Converts Gaussians to ComfyUI's native splat object; connects directly to **Render Splat**. |
| **Sharp Save Splat** | `splat`, `filename_prefix` | none | Writes `.splat` files into ComfyUI's `output/` directory. |

Typical workflow: `Load Image → Sharp Model Loader → Sharp Image to Gaussians → Sharp Save PLY` or `→ Sharp Gaussians to Splat → Render Splat` / `Sharp Save Splat`.

## Installation

Install Apple's reference implementation into the Python environment that runs ComfyUI:

```bash
git clone https://github.com/apple/ml-sharp.git
python -m pip install -e ml-sharp
```

Prediction only needs the `sharp.models` and `sharp.utils.gaussians` modules. If the `gsplat` dependency fails to install on your platform, use the lighter path:

```bash
python -m pip install -e ml-sharp --no-deps
python -m pip install timm plyfile scipy huggingface-hub
```

This plugin uses `huggingface-hub` for the download option and `certifi` for the fallback downloader; ComfyUI-Manager installs both from `requirements.txt`.

## Checkpoint

`sharp_2572gikvuh.pt` is about 2.8 GB. The loader shows checkpoint filenames only — no download action. On first run, with no checkpoint present, the dropdown still shows `sharp_2572gikvuh.pt`, and executing the node fetches the file into `ComfyUI/models/apple-sharp/` automatically. You can also place the file there manually. If Hugging Face is unreachable (proxy or TLS issues), the loader falls back to Apple's official CDN. The checkpoint is governed by Apple's `apple-amlr` model license.

## Notes

- `focal_length_mm` is the 35mm-equivalent focal length; SHARP's CLI falls back to 30mm when EXIF has no focal length. ComfyUI images carry no EXIF, so set this manually for best results.
- `device` accepts `auto`, `mps`, `cuda`, `cpu`. Gaussian prediction works on CUDA, MPS and CPU; SHARP's trajectory rendering (`sharp render` / `--render`) is CUDA-only and is not exposed here. If a workflow was saved on a CUDA machine and asks for `cuda` on an MPS machine (or vice versa), the loader falls back to the best available device and prints a notice instead of failing.
- A batch input produces one Gaussian object and one output file per image for each connected save node.
- PLY files follow the OpenCV convention (x right, y down, z forward), scene centered near `(0, 0, +z)`. Third-party viewers may need a rotation/scale adjustment.
- The `splat` output uses ComfyUI's native `SPLAT` tensor type, so it connects to built-in nodes such as **Render Splat** and **Transform Splat**. File export stays in **Sharp Save Splat**.
- `.splat` files use the 32-byte-per-splat web-viewer format (float32 xyz + float32 scales + uint8 RGBA + uint8 quaternion), with sRGB colors and splats ordered by size/opacity like antimatter15's converter.

## Changelog

- **1.2.3** — The loader lists checkpoint filenames only; `sharp_2572gikvuh.pt` is shown even before download and is fetched on first run.
- **1.2.2** — First-run auto-download falls back to Apple's CDN when Hugging Face is unreachable.
- **1.2.1** — `splat` now uses ComfyUI's native `SPLAT` type, so it connects to **Render Splat** and other built-in splat nodes.
- **1.2.0** — `Sharp Save PLY` now exposes a `ply` output; splat export is split into conversion (`splat` output) and save nodes.
- **1.1.0** — Added the **Sharp Gaussians to Splat** node for `.splat` export.
- **1.0.4** — Released the ComfyUI wrapper under the MIT License.
- **1.0.3** — Added WeChat tip QR code to the README.
- **1.0.2** — Model checkpoint directory changed to `ComfyUI/models/apple-sharp/`.
- **1.0.1** — Fall back to an available device when a saved workflow requests CUDA on MPS, or MPS on CUDA.
- **1.0.0** — Initial release: separate loader, generation, and PLY save nodes.

## License

This ComfyUI wrapper is released under the [MIT License](LICENSE). The SHARP model and reference code are Copyright (C) 2025 Apple Inc. and remain under their own licenses; see [ml-sharp/LICENSE](https://github.com/apple/ml-sharp/blob/main/LICENSE) and [LICENSE_MODEL](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL).

## Support

If this project helps you, you can buy me a coffee via WeChat:

<img src="tip.JPG" width="320" />
