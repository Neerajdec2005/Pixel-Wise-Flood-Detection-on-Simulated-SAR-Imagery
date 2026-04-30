# Flood Detection

This project is a simple flood detection demo built with PyTorch and `segmentation_models_pytorch`.
It takes Sentinel-1 SAR images with 2 channels (`VV` and `VH`) and predicts a pixel-level flood mask.

## What it does

- `train.py` trains a U-Net model on paired SAR images and flood masks.
- `predict.py` loads the saved model and predicts flood areas for one sample image.
- `dataset.py` reads the `.tif` files from `data/S1` and `data/labels`.
- `model.py` defines a U-Net with a ResNet-34 encoder.

## Output

The file below shows the prediction result produced by `predict.py`.

![Prediction result](result.png)

## Dataset

The project expects this folder structure:

- `data/S1/` for SAR image chips
- `data/labels/` for matching flood masks

The current setup can work with synthetic data or real Sentinel-1 flood chips if they follow the same layout.

## Run

Install dependencies and run:

```bash
uv run train.py
uv run predict.py
```

## Notes

- The model outputs a binary segmentation mask, not a single flood/no-flood label.
- `result.png` compares the input image, ground truth mask, and predicted mask.
