"""
Datasets for the two trainable models.

SegDataset   → images + labelme polygon JSON  →  (image, semantic mask)
DinoCropDataset → crops/Class{1_TP,2_FP}/*.jpg →  (image, label)
"""

import os, json, glob
import numpy as np
import cv2
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset
from torchvision import transforms

LABEL2IDX = {"Dent": 1, "Scratch": 2}   # 0 = background


class SegDataset(Dataset):
    """LabelMe polygons -> semantic segmentation mask for SegFormer."""

    def __init__(self, images_dir, labels_dir, img_size=1024):
        self.img_size = img_size
        self.items = []
        for img_path in sorted(glob.glob(os.path.join(images_dir, "*"))):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            json_path = os.path.join(labels_dir, stem + ".json")
            if os.path.exists(json_path):
                self.items.append((img_path, json_path))
        if not self.items:
            raise RuntimeError(f"No (image, labelme-json) pairs in {images_dir} / {labels_dir}")

    def __len__(self):
        return len(self.items)

    def _mask_from_labelme(self, json_path, w, h):
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        data = json.load(open(json_path))
        for shape in data.get("shapes", []):
            cls = LABEL2IDX.get(shape["label"])
            if cls is None:
                continue
            pts = [tuple(p) for p in shape["points"]]
            if len(pts) >= 3:
                draw.polygon(pts, fill=cls)
        return np.array(mask, dtype=np.int64)

    def __getitem__(self, i):
        img_path, json_path = self.items[i]
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        mask = self._mask_from_labelme(json_path, w, h)

        img = cv2.resize(img, (self.img_size, self.img_size))
        mask = cv2.resize(mask.astype(np.uint8), (self.img_size, self.img_size),
                          interpolation=cv2.INTER_NEAREST).astype(np.int64)

        img = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        return img, torch.from_numpy(mask)


class DinoCropDataset(Dataset):
    """crops/Class1_TP/*.jpg (label 1) and crops/Class2_FP/*.jpg (label 0)."""

    def __init__(self, crops_dir, img_size=224):
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.items = []
        for label, sub in [(1, "Class1_TP"), (0, "Class2_FP")]:
            for p in glob.glob(os.path.join(crops_dir, sub, "*")):
                self.items.append((p, label))
        if not self.items:
            raise RuntimeError(f"No crops under {crops_dir}/Class1_TP or /Class2_FP")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.tf(img), label
