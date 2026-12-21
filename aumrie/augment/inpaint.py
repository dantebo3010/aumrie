"""Stable Diffusion in-painting augmenter (from the 2024 augmenter notebook).

GPU-ONLY in practice: it loads the pipeline in fp16 on CUDA, as the notebook did.
It refuses to run without CUDA unless ``--allow-cpu`` is given (expect minutes
per image on CPU). Extra ``[augment]``.

For each labelled image with a mask, it repaints the *masked* region from a text
prompt (e.g. "person holding blueberries box") and writes the new images with
the original mask and YOLO label, so the detector sees more item appearances.

Model: ``stable-diffusion-v1-5/stable-diffusion-inpainting`` at a pinned revision.
Its weights are under the CreativeML OpenRAIL-M licence, which carries use-based
restrictions; read it before using generated data. The notebook's original
``runwayml/...`` repository no longer exists on the Hub.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

MODEL = (
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
    "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb",
)


def load_pipeline(
    allow_cpu: bool = False, model_id: str = MODEL[0], revision: str | None = MODEL[1]
):
    try:
        import torch
        from diffusers import StableDiffusionInpaintPipeline
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError("the augmenter needs pip install 'aumrie[augment]'") from exc
    cuda = torch.cuda.is_available()
    if not cuda and not allow_cpu:
        raise RuntimeError("Stable Diffusion augmentation is GPU-only; pass --allow-cpu to force")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.float16 if cuda else torch.float32
    )
    return pipe.to("cuda" if cuda else "cpu"), torch


def augment(
    root: str | Path,
    prompt: str,
    num_samples: int = 5,
    seed: int = 30,
    guidance_scale: float = 7.5,
    split: str = "train",
    allow_cpu: bool = False,
) -> int:
    """Augment every ``images/<split>/X.jpg`` that has ``masks/X.png``."""
    from PIL import Image

    root = Path(root)
    pipe, torch = load_pipeline(allow_cpu)
    gen = torch.Generator(device=pipe.device.type).manual_seed(seed)
    n = 0
    for img_path in sorted((root / "images" / split).glob("*.jpg")):
        if img_path.stem.startswith("aug_"):
            continue
        mask_path = root / "masks" / f"{img_path.stem}.png"
        if not mask_path.exists():
            continue
        image = Image.open(img_path).convert("RGB").resize((512, 512))
        mask = Image.open(mask_path).convert("L").resize((512, 512))
        mask = mask.point(lambda v: 255 if v else 0)
        outs = pipe(
            prompt=prompt,
            image=image,
            mask_image=mask,
            guidance_scale=guidance_scale,
            generator=gen,
            num_images_per_prompt=num_samples,
        ).images
        label = root / "labels" / split / f"{img_path.stem}.txt"
        for k, out in enumerate(outs):
            stem = f"aug_{k:02d}_{img_path.stem}"
            out.save(root / "images" / split / f"{stem}.jpg")
            mask.save(root / "masks" / f"{stem}.png")
            if label.exists():  # YOLO labels are normalised, so resizing keeps them valid
                shutil.copy(label, root / "labels" / split / f"{stem}.txt")
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="aumrie augment",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("root", help="YOLO-format folder with images/, labels/, masks/")
    p.add_argument("--prompt", required=True)
    p.add_argument("--num-samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=30)
    p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args(argv)
    print(
        f"wrote {augment(a.root, a.prompt, a.num_samples, a.seed, allow_cpu=a.allow_cpu)} "
        "augmented images"
    )
    return 0
