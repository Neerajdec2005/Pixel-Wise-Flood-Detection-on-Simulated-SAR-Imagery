import os
import numpy as np
import rasterio
from rasterio.transform import from_bounds

os.makedirs("data/S1", exist_ok=True)
os.makedirs("data/labels", exist_ok=True)

def save_tif(path, array, count):
    transform = from_bounds(0, 0, 1, 1, 256, 256)
    with rasterio.open(path, 'w', driver='GTiff',
                       height=256, width=256, count=count,
                       dtype=array.dtype, crs='EPSG:4326',
                       transform=transform) as dst:
        if count == 1:
            dst.write(array, 1)
        else:
            for i in range(count):
                dst.write(array[i], i+1)

np.random.seed(42)
for i in range(100): 
    sar = np.random.uniform(-25, 0, (2, 256, 256)).astype(np.float32)
    
    mask = np.zeros((256, 256), dtype=np.float32)
    x, y = np.random.randint(30, 200, 2)
    w, h = np.random.randint(30, 80, 2)
    mask[y:y+h, x:x+w] = 1.0
    
    sar[:, mask == 1] -= 10

    save_tif(f"data/S1/{i:04d}.tif",     sar,  count=2)
    save_tif(f"data/labels/{i:04d}.tif", mask, count=1)

print("Generated 100 chips in data/S1 and data/labels")