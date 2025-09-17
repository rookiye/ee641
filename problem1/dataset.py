import torch
from torch.utils.data import Dataset
from PIL import Image
import json
import os

class ShapeDetectionDataset(Dataset):
    def __init__(self, img_dir, ann_file, transform=None):
        self.img_dir = img_dir
        self.transform = transform

        with open(ann_file, "r") as f:
            data = json.load(f)

        self.imgs = {img["id"]: img["file_name"] for img in data["images"]}

        self.anns = {img_id: [] for img_id in self.imgs.keys()}
        for ann in data["annotations"]:
            self.anns[ann["image_id"]].append(ann)

        self.ids = list(self.imgs.keys())

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        path = os.path.join(self.img_dir, self.imgs[img_id])

        img = Image.open(path).convert("RGB")
        
        anns = self.anns[img_id]
        boxes, labels = [], []
        for ann in anns:
            x1, y1, x2, y2 = ann["bbox"]
            boxes.append([x1, y1, x2, y2])
            labels.append(ann["category_id"])

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.long)

        target = {"boxes": boxes, "labels": labels}

        if self.transform:
            img = self.transform(img)

        return img, target