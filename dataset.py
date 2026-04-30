import os
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

class FloodDataset(Dataset):
    def __init__(self, s1_dir, label_dir, transform=None):
        self.s1_files = sorted([
            f for f in os.listdir(s1_dir) if f.endswith('.tif')
        ])
        self.s1_dir = s1_dir
        self.label_dir = label_dir
        self.transform = transform

    def __len__(self):
        return len(self.s1_files)

    def __getitem__(self, idx):
        name = self.s1_files[idx]

        with rasterio.open(os.path.join(self.s1_dir, name)) as src:
            image = src.read().astype(np.float32)  
        with rasterio.open(os.path.join(self.label_dir, name)) as src:
            mask = src.read(1).astype(np.float32) 

        image = np.clip(image, -30, 10)
        image = (image + 30) / 40.0 

        mask = np.where(mask == -1, 0, mask)

        image = torch.tensor(image)
        mask = torch.tensor(mask).unsqueeze(0)

        return image, mask