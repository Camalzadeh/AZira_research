"""Image preprocessing and field-realistic augmentation (torchvision transforms v2).

Training augmentations imitate farmer phone photos: arbitrary insect orientation, framing,
lighting, defocus, motion-free blur, JPEG compression, sensor noise and partial occlusion.
Evaluation preprocessing follows the backbone's pretrained config (resize + center crop) and is
the exact recipe the mobile app must reproduce (it is written to deployment_config.json).
"""
from __future__ import annotations

import random

import torch
from torchvision.transforms import InterpolationMode, v2
from torchvision.transforms.v2 import functional as TF

_INTERP = {"bicubic": InterpolationMode.BICUBIC, "bilinear": InterpolationMode.BILINEAR,
           "nearest": InterpolationMode.NEAREST}


def interpolation_mode(name: str) -> InterpolationMode:
    return _INTERP.get(str(name).lower(), InterpolationMode.BICUBIC)


class RandomRot90(torch.nn.Module):
    """Rotate by a random multiple of 90 degrees (lossless, no border fill)."""

    def forward(self, img):
        k = random.randint(0, 3)
        return TF.rotate(img, 90 * k, expand=True) if k else img


def _odd(n: int) -> int:
    n = max(3, int(n))
    return n if n % 2 else n + 1


def build_train_transform(dc: dict, aug: dict) -> v2.Compose:
    """dc = resolved data config (input_size, mean, std, interpolation, crop_pct); aug = data.augment."""
    size, interp = dc["input_size"], interpolation_mode(dc["interpolation"])
    t: list = [
        v2.ToImage(),  # uint8 tensor [3, H, W]
        v2.RandomResizedCrop(size, scale=tuple(aug["random_resized_crop_scale"]),
                             ratio=tuple(aug["random_resized_crop_ratio"]), interpolation=interp, antialias=True),
    ]
    if aug.get("rot90"):
        t.append(RandomRot90())
    if aug.get("rotation_degrees"):
        t.append(v2.RandomApply([v2.RandomRotation(aug["rotation_degrees"], interpolation=InterpolationMode.BILINEAR)], p=0.5))
    if aug.get("hflip_p"):
        t.append(v2.RandomHorizontalFlip(aug["hflip_p"]))
    if aug.get("vflip_p"):
        t.append(v2.RandomVerticalFlip(aug["vflip_p"]))
    if aug.get("perspective_p"):
        t.append(v2.RandomPerspective(aug["perspective_distortion"], p=aug["perspective_p"]))
    if aug.get("color_jitter_p"):
        t.append(v2.RandomApply([v2.ColorJitter(aug["brightness"], aug["contrast"], aug["saturation"], aug["hue"])],
                                p=aug["color_jitter_p"]))
    if aug.get("blur_p"):
        t.append(v2.RandomApply([v2.GaussianBlur(_odd(size * 0.1), sigma=tuple(aug["blur_sigma"]))], p=aug["blur_p"]))
    if aug.get("jpeg_p"):
        t.append(v2.RandomApply([v2.JPEG(tuple(aug["jpeg_quality"]))], p=aug["jpeg_p"]))
    t.append(v2.ToDtype(torch.float32, scale=True))
    if aug.get("noise_p"):
        t.append(v2.RandomApply([v2.GaussianNoise(sigma=aug["noise_sigma"], clip=True)], p=aug["noise_p"]))
    t.append(v2.Normalize(dc["mean"], dc["std"]))
    if aug.get("erasing_p"):
        t.append(v2.RandomErasing(p=aug["erasing_p"], scale=(0.02, 0.15), value=0))
    return v2.Compose(t)


def eval_preprocessing(dc: dict) -> dict:
    """The evaluation preprocessing as plain parameters: build_eval_transform is built from them and
    export writes them to deployment_config.json (the recipe the mobile app must reproduce)."""
    size = int(dc["input_size"])
    return {"exif_transpose": True, "color": "RGB",
            "resize_shorter_side": int(round(size / float(dc.get("crop_pct") or 1.0))),
            "interpolation": dc["interpolation"], "antialias": True, "center_crop": [size, size],
            "scale": 1.0 / 255.0, "mean": list(dc["mean"]), "std": list(dc["std"])}


def build_eval_transform(dc: dict) -> v2.Compose:
    p = eval_preprocessing(dc)
    return v2.Compose([
        v2.ToImage(),
        v2.Resize(p["resize_shorter_side"], interpolation=interpolation_mode(p["interpolation"]),
                  antialias=p["antialias"]),
        v2.CenterCrop(p["center_crop"]),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(p["mean"], p["std"]),
    ])
