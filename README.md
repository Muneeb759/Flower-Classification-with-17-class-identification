# Flower Species Classification with CNN and Transfer Learning

This project classifies 17 flower species using TensorFlow/Keras. It includes:

- A convolutional neural network (CNN) trained from scratch.
- A transfer learning model using Xception pretrained on ImageNet.
- Training/validation metric plots.
- Saved best model checkpoints.

## Project Highlights

- Multi-class image classification (17 classes).
- Data augmentation for better generalization.
- Efficient dataset loading with `image_dataset_from_directory`.
- Validation-based model checkpointing and early stopping.

## Classes

The project uses the following classes:

`bluebell`, `buttercup`, `colts_foot`, `cowslip`, `crocus`, `daffodil`, `daisy`, `dandelion`, `fritillary`, `iris`, `lily_valley`, `pansy`, `snowdrop`, `sunflower`, `tigerlily`, `tulip`, `windflower`

## Repository Structure

```text
.
├── FlowerDataset.ipynb
├── convnet_from_scratch.keras
├── transfer_learning_flower_model.keras
├── FlowerDataset/
│   ├── train/
│   └── validation/
└── flowers/
    ├── train/
    └── validation/
```

## Requirements

- Python 3.9+
- TensorFlow 2.x
- Matplotlib

Install dependencies:

```bash
pip install tensorflow matplotlib
```

## How to Run

1. Open `FlowerDataset.ipynb`.
2. Run cells in order:
   - Prepare dataset folders.
   - Build and train CNN from scratch.
   - Plot training/validation curves.
   - Build and train transfer learning model (Xception).
   - Evaluate on test split and plot metrics.

## Models Saved

- `convnet_from_scratch.keras`: best checkpoint for scratch CNN.
- `transfer_learning_flower_model.keras`: best checkpoint for transfer learning model.

## Notes on Data Splits

- Training data is loaded from `FlowerDataset/train`.
- Validation and test are created by splitting `FlowerDataset/validation` using `validation_split`.

## Potential Improvements

- Add fine-tuning stage by unfreezing top Xception layers.
- Add confusion matrix and per-class precision/recall.
- Move notebook code into modular Python scripts.
- Add reproducible training config file.

## License

Choose a license before publishing (MIT is a common default for ML experiments).
