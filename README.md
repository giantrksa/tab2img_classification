# Tabular to Image Classification (Clean Architecture)

This repository contains a modular Python pipeline for converting tabular data into 2D images and training an image classifier (e.g., Xception) on the generated images.

## Structure

- `data/`: Contains preprocessors for Pandas DataFrames, samplers (SMOTE, CTGAN, imblearn distributions), and the pyDeepInsight script for tab2img conversions.
- `model/`: Wraps custom PyTorch Datasets and DataLoader strategies. Builds `timm` models with customized dense layers, and specifies the decoupled `Trainer` loop.
- `utils/`: Reusable plotting blocks via Matplotlib/Seaborn for training loss limits, testing matrices, and classification readouts.
- `config.py`: Hardcoded parameter bounds like sampling thresholds (`CTGAN_EPOCHS`), sizes, learning rates, epochs, paths.
- `main.py`: Interactive CLI to route instructions across classes.

## Getting Started

1. Ensure Python dependencies are installed (`torch`, `torchvision`, `timm`, `ctgan`, `imblearn`, `pyDeepInsight`, `pandas`, `sklearn`, `matplotlib`, `seaborn`, `cv2`).
2. Tweak your hyperparameters in `config.py`.
3. Run the complete pipeline via CLI:
   ```bash
   python main.py --step all --sampling-strategy over
   ```

You can target isolated segments using `--step preprocess`, `--step sample`, `--step tab2img`, or `--step train`.
