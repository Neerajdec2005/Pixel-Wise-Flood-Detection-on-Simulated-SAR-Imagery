import torch, matplotlib.pyplot as plt
from dataset import FloodDataset
from model import get_model

DEVICE = "cuda" if torch.cuda.is_available() else "mps"

model = get_model().to(DEVICE)
model.load_state_dict(torch.load("flood_unet.pth", map_location=DEVICE))
model.eval()

ds = FloodDataset("data/S1", "data/labels")
image, mask = ds[0]

with torch.no_grad():
    pred = torch.sigmoid(model(image.unsqueeze(0).to(DEVICE)))
    pred = (pred > 0.5).float().squeeze().cpu()

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].imshow(image[0], cmap='gray');  axes[0].set_title("SAR - VV band")
axes[1].imshow(mask[0],  cmap='Blues'); axes[1].set_title("Ground Truth")
axes[2].imshow(pred,     cmap='Blues'); axes[2].set_title("Prediction")
plt.tight_layout()
plt.savefig("result.png", dpi=150)
plt.show()