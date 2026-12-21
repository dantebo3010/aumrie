"""SSD item detector (torchvision SSDlite320-MobileNetV3, BSD-3-Clause).

The non-AGPL alternative to the YOLO route, small enough for CPU and edge
boards. Training reads the same YOLO-format folders the annotators write.
Untested beyond import in CI (needs torch); no accuracy numbers exist yet.
"""

from __future__ import annotations

from pathlib import Path

from .labels import Detection


def _torch():
    try:
        import torch
        import torchvision
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError("SSD needs pip install 'aumrie[detect-ssd]'") from exc
    return torch, torchvision


def build(num_classes: int, pretrained_backbone: bool = True):
    """SSDlite with a fresh head for ``num_classes`` item classes (+ background)."""
    _, tv = _torch()
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large

    weights_backbone = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained_backbone else None
    return ssdlite320_mobilenet_v3_large(
        weights=None, weights_backbone=weights_backbone, num_classes=num_classes + 1
    )


class YoloFolder:
    """``images/<split>/*.jpg`` + ``labels/<split>/*.txt`` (YOLO format) as a torch dataset."""

    def __init__(self, root: str | Path, split: str = "train"):
        self.images = sorted((Path(root) / "images" / split).glob("*.jpg"))
        self.labels_dir = Path(root) / "labels" / split

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i):
        torch, _ = _torch()
        from PIL import Image
        from torchvision.transforms.functional import to_tensor

        img = Image.open(self.images[i]).convert("RGB")
        w, h = img.size
        boxes, labels = [], []
        lbl = self.labels_dir / (self.images[i].stem + ".txt")
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                c, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:])
                boxes.append(
                    [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]
                )
                labels.append(c + 1)  # 0 is background
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return to_tensor(img), target


def train(
    root: str | Path,
    num_classes: int,
    epochs: int = 20,
    lr: float = 1e-3,
    batch_size: int = 8,
    device: str = "cpu",
    out: str | Path = "ssd.pt",
):
    torch, _ = _torch()
    model = build(num_classes).to(device)
    ds = YoloFolder(root, "train")
    dl = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=True, collate_fn=lambda b: tuple(zip(*b))
    )
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=4e-5)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for imgs, targets in dl:
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(imgs, targets).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
        print(f"epoch {epoch + 1}/{epochs} loss {total / max(1, len(dl)):.4f}")
    torch.save(model.state_dict(), out)
    return out


def predict(
    weights: str | Path, image, class_names: list[str], conf: float = 0.5, device: str = "cpu"
) -> list[Detection]:
    torch, _ = _torch()
    from torchvision.transforms.functional import to_tensor

    model = build(len(class_names), pretrained_backbone=False)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device).eval()
    with torch.no_grad():
        out = model([to_tensor(image.convert("RGB")).to(device)])[0]
    return [
        Detection(
            label=class_names[int(lbl) - 1], score=float(s), box=tuple(float(v) for v in b.tolist())
        )
        for b, lbl, s in zip(out["boxes"], out["labels"], out["scores"])
        if s >= conf
    ]
