# Satellite Change Detection System

An end-to-end deep learning pipeline for satellite imagery damage assessment using the xView2/xBD dataset.

## Features
- **Localization**: Building footprint extraction using UNet.
- **Damage Classification**: Dual-image (pre/post) Siamese architecture for damage levels.
- **Inference**: High-resolution image processing with sliding window approach.
- **Optimization**: ONNX runtime support for faster inference.

## Setup
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Prepare your data in the `data/` directory.

## Usage
Run the main orchestrator:
```bash
python main.py --mode complete
```

For specific steps:
- `train_localiser.py`: Train localization model.
- `train_damage.py`: Train damage classification model.
- `inference.py`: Run inference on new data.
