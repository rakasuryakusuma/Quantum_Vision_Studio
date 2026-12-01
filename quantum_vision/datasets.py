"""
Datasets for Quantum Image Segmentation and Object Detection.

Includes:
- SyntheticQuantumVisionDataset: zero-setup synthetic multi-shape dataset with
  ground-truth pixel masks and bounding boxes for instant training & testing.
- CustomFolderDataset: loads user-provided images + masks or YOLO-format labels.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Literal, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset


TaskType = Literal["segmentation", "detection"]

CLASS_NAMES = ["circle", "square", "triangle"]
SEG_CLASS_NAMES = ["background", "circle", "square", "triangle"]


class SyntheticQuantumVisionDataset(Dataset):
    """
    Generates synthetic RGB images containing 1 to 3 geometric objects (circle, square, triangle)
    on a noisy gradient background, along with exact segmentation masks and normalized YOLO boxes.
    """

    def __init__(
        self,
        num_samples: int = 80,
        image_size: int = 64,
        task: TaskType = "segmentation",
        binary_seg: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.image_size = image_size
        self.task = task
        self.binary_seg = binary_seg
        self.seed = seed

        self.samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._generate_all()

    def _generate_all(self) -> None:
        rng = np.random.default_rng(self.seed)
        s = self.image_size

        for _ in range(self.num_samples):
            # Gradient background
            c1 = rng.integers(15, 65, size=(1, 1, 3), dtype=np.int32)
            c2 = rng.integers(30, 95, size=(1, 1, 3), dtype=np.int32)
            grad = np.linspace(0.0, 1.0, s, dtype=np.float32)[:, None, None]
            bg = (c1 * (1.0 - grad) + c2 * grad).repeat(s, axis=1)
            bg += rng.normal(0, 6.0, size=(s, s, 3))
            bg = np.clip(bg, 0, 255).astype(np.uint8)

            img_pil = Image.fromarray(bg, mode="RGB")
            mask_pil = Image.new("L", (s, s), 0)
            draw_img = ImageDraw.Draw(img_pil)
            draw_mask = ImageDraw.Draw(mask_pil)

            n_objs = int(rng.integers(1, 4))
            boxes: List[List[float]] = []

            palette = [
                (235, 87, 87),   # circle: coral red
                (86, 204, 242),  # square: cyan blue
                (111, 207, 151), # triangle: mint green
            ]

            for _ in range(n_objs):
                cls_id = int(rng.integers(0, 3))
                radius = int(rng.integers(max(6, s // 10), max(9, s // 4)))
                cx = int(rng.integers(radius + 2, s - radius - 2))
                cy = int(rng.integers(radius + 2, s - radius - 2))

                base_color = palette[cls_id]
                jitter = rng.integers(-25, 25, size=3)
                color = tuple(int(np.clip(c + j, 40, 255)) for c, j in zip(base_color, jitter))
                mask_val = 1 if self.binary_seg else (cls_id + 1)

                x1, y1, x2, y2 = cx - radius, cy - radius, cx + radius, cy + radius
                if cls_id == 0:
                    draw_img.ellipse([x1, y1, x2, y2], fill=color)
                    draw_mask.ellipse([x1, y1, x2, y2], fill=mask_val)
                elif cls_id == 1:
                    draw_img.rectangle([x1, y1, x2, y2], fill=color)
                    draw_mask.rectangle([x1, y1, x2, y2], fill=mask_val)
                else:
                    pts = [(cx, y1), (x1, y2), (x2, y2)]
                    draw_img.polygon(pts, fill=color)
                    draw_mask.polygon(pts, fill=mask_val)

                boxes.append([float(cls_id), cx / s, cy / s, (2 * radius) / s, (2 * radius) / s])

            img_t = torch.from_numpy(np.array(img_pil, dtype=np.float32) / 255.0).permute(2, 0, 1)
            mask_t = torch.from_numpy(np.array(mask_pil, dtype=np.int64))
            boxes_t = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 5), dtype=torch.float32)
            self.samples.append((img_t, mask_t, boxes_t))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img, mask, boxes = self.samples[idx]
        if self.task == "segmentation":
            return img, mask
        return img, boxes


class CustomFolderDataset(Dataset):
    """
    Loads custom images from `<root>/images` and:
      - `<root>/masks` (PNG/JPG grayscale class masks) for segmentation
      - `<root>/labels` (YOLO `.txt` files: `class_id cx cy w h`) for detection
    """

    def __init__(
        self,
        root_dir: str,
        image_size: int = 64,
        task: TaskType = "segmentation",
        binary_seg: bool = False,
    ) -> None:
        super().__init__()
        self.root = Path(root_dir)
        self.image_size = image_size
        self.task = task
        self.binary_seg = binary_seg

        img_dir = self.root / "images"
        if not img_dir.exists():
            raise FileNotFoundError(f"Expected images directory at: {img_dir}")

        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        self.image_paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in exts])
        if not self.image_paths:
            raise ValueError(f"No images found in {img_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
        img_t = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)

        if self.task == "segmentation":
            mask_dir = self.root / "masks"
            candidates = [mask_dir / f"{img_path.stem}.png", mask_dir / img_path.name]
            mask_path = next((c for c in candidates if c.exists()), None)
            if mask_path is None:
                raise FileNotFoundError(f"Mask not found for {img_path.name} in {mask_dir}")
            mask = Image.open(mask_path).convert("L").resize((self.image_size, self.image_size), Image.NEAREST)
            mask_np = np.array(mask, dtype=np.int64)
            if self.binary_seg:
                mask_np = (mask_np > 0).astype(np.int64)
            return img_t, torch.from_numpy(mask_np)

        label_path = self.root / "labels" / f"{img_path.stem}.txt"
        boxes: List[List[float]] = []
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    boxes.append([float(x) for x in parts[:5]])
        boxes_t = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 5), dtype=torch.float32)
        return img_t, boxes_t


def detection_collate_fn(batch):
    imgs = torch.stack([item[0] for item in batch], dim=0)
    boxes = [item[1] for item in batch]
    return imgs, boxes
