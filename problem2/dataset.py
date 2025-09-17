import os, json
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

class KeypointDataset(Dataset):
    def __init__(self, image_dir, annotation_file, output_type='heatmap',
                 heatmap_size=64, sigma=2.0):
        self.img_dir = image_dir
        self.out_type = output_type
        self.hm_size = int(heatmap_size)
        self.sigma = float(sigma)

        with open(annotation_file, 'r') as f:
            data = json.load(f)
        self.items = data['images']                 # [{'id', 'file_name', 'keypoints'}, ...]
        self.k = int(data.get('num_keypoints', 5))  

    def __len__(self):
        return len(self.items)

    def _to_tensor_gray(self, img_pil):
        arr = np.array(img_pil, dtype=np.float32) / 255.0   # [H,W]
        arr = arr[None, ...]                                # [1,H,W]
        return torch.from_numpy(arr)

    def generate_heatmap(self, keypoints, h, w):
        hm = np.zeros((self.k, h, w), dtype=np.float32)
        xs = keypoints[:, 0]
        ys = keypoints[:, 1]

        scale_x = w / 128.0
        scale_y = h / 128.0
        xs = xs * scale_x
        ys = ys * scale_y

        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        for i in range(self.k):
            cx, cy = xs[i], ys[i]
            if cx < 0 or cy < 0 or cx > w - 1 or cy > h - 1:
                continue
            g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * self.sigma ** 2))
            hm[i] = g
        return torch.from_numpy(hm)

    def __getitem__(self, idx):
        item = self.items[idx]
        path = os.path.join(self.img_dir, item['file_name'])
        img = Image.open(path).convert('L')         # 128x128 灰度
        x = self._to_tensor_gray(img)

        kps = np.array(item['keypoints'], dtype=np.float32)  # [5,2] (x,y)
        if self.out_type == 'heatmap':
            y = self.generate_heatmap(kps, self.hm_size, self.hm_size)  # [5,hm,hm]
        else:
            # normalize to [0,1]
            kps_norm = kps.copy()
            kps_norm[:, 0] = kps_norm[:, 0] / 128.0
            kps_norm[:, 1] = kps_norm[:, 1] / 128.0
            y = torch.from_numpy(kps_norm.reshape(-1))       # [10]
        return x.float(), y.float()
