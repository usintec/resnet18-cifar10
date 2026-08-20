# ResNet-18 on CIFAR-10

This project trains and evaluates a ResNet-18 model on the CIFAR-10 dataset.

## Project structure

- `models/` contains the model implementation
- `train.py` trains the model
- `evaluate.py` evaluates a saved checkpoint
- `outputs/` stores checkpoints, plots, and predictions

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

## Training

```bash
python train.py --data-dir ./data --epochs 20
```

## Evaluation

```bash
python evaluate.py --checkpoint ./outputs/checkpoints/resnet18_epoch_20.pt --data-dir ./data
```

## Notes

- CIFAR-10 will be downloaded automatically if it is missing.
- Checkpoints are saved under `outputs/checkpoints/`.
- Model outputs and plots can be added under `outputs/plots/` and `outputs/predictions/`.
