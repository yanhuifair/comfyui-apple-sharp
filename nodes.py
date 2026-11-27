"""ComfyUI nodes for Apple SHARP monocular view synthesis.

The inference code follows Apple's `sharp.cli.predict.predict_image`, but does not
import the CLI module: that module also imports the CUDA-only gsplat renderer.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

import folder_paths
import torch
import torch.nn.functional as F

MODEL_FOLDER = "apple-sharp"
CHECKPOINT_FILE = "sharp_2572gikvuh.pt"
DOWNLOAD_OPTION = "Download apple/Sharp from Hugging Face"
HF_REPO = "apple/Sharp"
APPLE_CDN_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
INTERNAL_RESOLUTION = 1536
SH_C0 = 0.28209479177387814

_sharp_dir = os.path.join(folder_paths.models_dir, MODEL_FOLDER)
if MODEL_FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths[MODEL_FOLDER] = (
        [_sharp_dir],
        set(folder_paths.supported_pt_extensions),
    )
elif _sharp_dir not in folder_paths.get_folder_paths(MODEL_FOLDER):
    folder_paths.add_model_folder_path(MODEL_FOLDER, _sharp_dir)


class SharpModel(NamedTuple):
    predictor: object
    device: torch.device
    checkpoint: str


class SharpGaussians(NamedTuple):
    data: object
    focal_px: float
    height: int
    width: int


class SharpPly(NamedTuple):
    path: Path


def _checkpoints() -> list[str]:
    return [DOWNLOAD_OPTION, *folder_paths.get_filename_list(MODEL_FOLDER)]


def _download_checkpoint() -> str:
    local_dir = folder_paths.get_folder_paths(MODEL_FOLDER)[0]
    os.makedirs(local_dir, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=HF_REPO, filename=CHECKPOINT_FILE, local_dir=local_dir)
    except Exception as exc:
        print(f"[Sharp] Hugging Face download failed ({exc}); trying Apple CDN.")

    import certifi
    import ssl
    import urllib.request

    path = os.path.join(local_dir, CHECKPOINT_FILE)
    part = path + ".part"
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(APPLE_CDN_URL, context=context) as response, open(part, "wb") as f:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        while chunk := response.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r[Sharp] {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    if total and done != total:
        os.remove(part)
        raise ValueError(f"Incomplete SHARP checkpoint download: {done}/{total} bytes.")
    os.replace(part, path)
    return path


def _resolve_checkpoint(checkpoint: str) -> str:
    if checkpoint == DOWNLOAD_OPTION:
        return _download_checkpoint()
    for directory in folder_paths.get_folder_paths(MODEL_FOLDER):
        path = os.path.join(directory, checkpoint)
        if os.path.isfile(path):
            return path
    raise ValueError(
        f"Checkpoint {checkpoint!r} was not found in "
        f"{', '.join(folder_paths.get_folder_paths(MODEL_FOLDER))}."
    )


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return mps is not None and mps.is_available()


def _resolve_device(device: str) -> torch.device:
    cuda = torch.cuda.is_available()
    mps = _mps_available()
    if device == "cuda" and cuda:
        return torch.device("cuda")
    if device == "mps" and mps:
        return torch.device("mps")
    if device == "cpu":
        return torch.device("cpu")
    if device != "auto":
        print(f"[Sharp] Device {device!r} is unavailable; falling back to an available device.")
    if cuda:
        return torch.device("cuda")
    if mps:
        return torch.device("mps")
    return torch.device("cpu")


class SharpModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (_checkpoints(),),
                "device": (["auto", "mps", "cuda", "cpu"],),
            }
        }

    RETURN_TYPES = ("SHARP_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "Sharp"

    def load(self, checkpoint: str, device: str):
        try:
            from sharp.models import PredictorParams, create_predictor
        except ImportError as exc:
            raise ValueError(
                "Apple SHARP is not installed. Install it with: "
                "git clone https://github.com/apple/ml-sharp.git && pip install -e ml-sharp"
            ) from exc

        path = _resolve_checkpoint(checkpoint)
        torch_device = _resolve_device(device)
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        predictor = create_predictor(PredictorParams())
        predictor.load_state_dict(state_dict)
        predictor.eval()
        predictor.to(torch_device)
        return (SharpModel(predictor, torch_device, path),)


def _predict(image: torch.Tensor, model: SharpModel, focal_length_mm: float) -> SharpGaussians:
    """One ComfyUI image (H, W, C) in [0, 1] to metric 3D Gaussians on CPU."""
    from sharp.utils.gaussians import unproject_gaussians

    device = model.device
    height, width = image.shape[:2]
    f_px = focal_length_mm * (width**2 + height**2) ** 0.5 / (36.0**2 + 24.0**2) ** 0.5

    image_pt = image.to(device, dtype=torch.float32).permute(2, 0, 1)[None].clamp(0.0, 1.0)
    disparity_factor = torch.tensor([f_px / width], device=device, dtype=torch.float32)
    image_resized_pt = F.interpolate(
        image_pt,
        size=(INTERNAL_RESOLUTION, INTERNAL_RESOLUTION),
        mode="bilinear",
        align_corners=True,
    )

    gaussians_ndc = model.predictor(image_resized_pt, disparity_factor)

    intrinsics = torch.tensor(
        [
            [f_px, 0, width / 2, 0],
            [0, f_px, height / 2, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        device=device,
        dtype=torch.float32,
    )
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= INTERNAL_RESOLUTION / width
    intrinsics_resized[1] *= INTERNAL_RESOLUTION / height
    gaussians = unproject_gaussians(
        gaussians_ndc,
        torch.eye(4, device=device),
        intrinsics_resized,
        (INTERNAL_RESOLUTION, INTERNAL_RESOLUTION),
    )
    return SharpGaussians(gaussians.to("cpu"), f_px, height, width)


class SharpImageToGaussians:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SHARP_MODEL",),
                "image": ("IMAGE",),
                "focal_length_mm": (
                    "FLOAT",
                    {
                        "default": 30.0,
                        "min": 1.0,
                        "max": 300.0,
                        "step": 0.5,
                        "tooltip": "35mm-equivalent focal length; SHARP defaults to 30mm when EXIF is absent.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("SHARP_GAUSSIANS",)
    RETURN_NAMES = ("gaussians",)
    FUNCTION = "generate"
    CATEGORY = "Sharp"

    def generate(self, model: SharpModel, image: torch.Tensor, focal_length_mm: float):
        return ([_predict(image[i], model, focal_length_mm) for i in range(image.shape[0])],)


class SharpSavePly:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gaussians": ("SHARP_GAUSSIANS",),
                "filename_prefix": ("STRING", {"default": "Sharp_"}),
            }
        }

    RETURN_TYPES = ("SHARP_PLY",)
    RETURN_NAMES = ("ply",)
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "Sharp"

    def save(self, gaussians: list[SharpGaussians], filename_prefix: str):
        from sharp.utils.gaussians import save_ply

        folder, filename, _, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        paths = []
        for index, item in enumerate(gaussians):
            path = Path(folder) / f"{filename}_{index:04d}.ply"
            save_ply(item.data.to("cpu"), item.focal_px, (item.width, item.height), path)
            paths.append(SharpPly(path))
        return (paths,)


def _native_splat(gaussians: list[SharpGaussians]):
    """ComfyUI's native SPLAT: (B, N, ...) tensors, DC spherical harmonics, world space."""
    from comfy_api.latest import Types

    positions, scales, rotations, opacities, sh = [], [], [], [], []
    for item in gaussians:
        data = item.data.to("cpu")
        pos = data.mean_vectors.float().reshape(1, -1, 3)
        sc = data.singular_values.float().reshape(1, -1, 3)
        rot = data.quaternions.float().reshape(1, -1, 4)
        rot = rot / rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        op = data.opacities.float().reshape(1, -1, 1).clamp(0, 1)
        color = data.colors.float().reshape(1, -1, 3).clamp(0, 1)
        dc = (color - 0.5) / SH_C0
        positions.append(pos)
        scales.append(sc)
        rotations.append(rot)
        opacities.append(op)
        sh.append(dc[:, :, None, :])
    return Types.SPLAT(
        torch.cat(positions), torch.cat(scales), torch.cat(rotations),
        torch.cat(opacities), torch.cat(sh),
    )


def _splat_len(splat, index: int) -> int:
    if splat.counts is not None:
        return int(splat.counts[index].item())
    return splat.positions.shape[1]


def _splat_bytes(splat, index: int) -> bytes:
    """Serialize one item of a native SPLAT to the 32-byte web-viewer format."""
    import numpy as np
    from sharp.utils import color_space as cs

    end = _splat_len(splat, index)
    means = splat.positions[index, :end].detach().cpu().float().numpy()
    scales = splat.scales[index, :end].detach().cpu().float().numpy()
    quats = splat.rotations[index, :end].detach().cpu().float().numpy()
    opacities = splat.opacities[index, :end].detach().cpu().float().numpy().reshape(-1).clip(0, 1)
    dc = splat.sh[index, :end, 0].detach().cpu().float().numpy()
    linear = np.clip(0.5 + SH_C0 * dc, 0, 1)
    colors = cs.linearRGB2sRGB(torch.from_numpy(linear)).numpy()

    # antimatter15's converter draws largest/least transparent splats first.
    importance = scales.prod(axis=1) / np.clip(opacities, 1e-6, None)
    order = np.argsort(-importance)

    rgba_u8 = np.clip(np.concatenate([colors, opacities[:, None]], axis=1) * 255.0, 0, 255).astype(np.uint8)
    norms = np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8)
    rot_u8 = np.clip(quats / norms * 128.0 + 128.0, 0, 255).astype(np.uint8)

    dtype = np.dtype(
        [
            ("mean", "<f4", (3,)),
            ("scale", "<f4", (3,)),
            ("rgba", "u1", (4,)),
            ("rot", "u1", (4,)),
        ]
    )
    records = np.empty(len(order), dtype=dtype)
    records["mean"] = means[order]
    records["scale"] = scales[order]
    records["rgba"] = rgba_u8[order]
    records["rot"] = rot_u8[order]
    return records.tobytes()


class SharpGaussiansToSplat:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"gaussians": ("SHARP_GAUSSIANS",)}}

    RETURN_TYPES = ("SPLAT",)
    RETURN_NAMES = ("splat",)
    FUNCTION = "convert"
    CATEGORY = "Sharp"

    def convert(self, gaussians: list[SharpGaussians]):
        return (_native_splat(gaussians),)


class SharpSaveSplat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "splat": ("SPLAT",),
                "filename_prefix": ("STRING", {"default": "Sharp_"}),
            }
        }

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "Sharp"

    def save(self, splat, filename_prefix: str):
        folder, filename, _, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        for index in range(splat.positions.shape[0]):
            path = Path(folder) / f"{filename}_{index:04d}.splat"
            path.write_bytes(_splat_bytes(splat, index))
        return ()


NODE_CLASS_MAPPINGS = {
    "SharpModelLoader": SharpModelLoader,
    "SharpImageToGaussians": SharpImageToGaussians,
    "SharpSavePly": SharpSavePly,
    "SharpGaussiansToSplat": SharpGaussiansToSplat,
    "SharpSaveSplat": SharpSaveSplat,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SharpModelLoader": "Sharp Model Loader",
    "SharpImageToGaussians": "Sharp Image to Gaussians",
    "SharpSavePly": "Sharp Save PLY",
    "SharpGaussiansToSplat": "Sharp Gaussians to Splat",
    "SharpSaveSplat": "Sharp Save Splat",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
