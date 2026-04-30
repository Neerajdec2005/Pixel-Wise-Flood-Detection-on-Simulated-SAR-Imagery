import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchmetrics.classification import BinaryJaccardIndex
from dataset import FloodDataset
from model import get_model

S1_DIR    = "data/S1"
LABEL_DIR = "data/labels"
EPOCHS    = 50
BATCH     = 8
LR        = 1e-4
DEVICE    = "cuda" if torch.cuda.is_available() else "mps"
ENCODER_WEIGHTS = None

ds = FloodDataset(S1_DIR, LABEL_DIR)
train_size = int(0.8 * len(ds))
val_size   = len(ds) - train_size
train_ds, val_ds = random_split(ds, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH)

model = get_model(encoder_weights=ENCODER_WEIGHTS).to(DEVICE)

pos_weight = torch.tensor([5.0]).to(DEVICE)
criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer  = torch.optim.Adam(model.parameters(), lr=LR)
iou_metric = BinaryJaccardIndex().to(DEVICE)

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for images, masks in train_loader:
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        optimizer.zero_grad()
        preds = model(images)
        loss  = criterion(preds, masks)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    val_iou = 0
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            preds = torch.sigmoid(model(images))
            val_iou += iou_metric(preds, masks.int()).item()

    print(f"Epoch {epoch+1}/{EPOCHS} | "
          f"Loss: {train_loss/len(train_loader):.4f} | "
          f"Val IoU: {val_iou/len(val_loader):.4f}")

torch.save(model.state_dict(), "flood_unet.pth")
print("Model saved.")