## 3  `README.md`

# Custom Layer + Training Recipe

This repo demonstrates:
- A custom PyTorch layer: `LearnedAffine` (layers.py)
- A sanity check (shape + parameter count) (sanity_check.py)
- A clean training loop on FashionMNIST (train.py) using:
  - CrossEntropyLoss
  - AdamW
  - StepLR
  - eval() + no_grad() evaluation

## Files
- `layers.py` — custom `LearnedAffine` layer
- `model.py` — `SmallNet` using the custom layer
- `sanity_check.py` — quick test for shape + parameter count
- `train.py` — trains FashionMNIST for 3 epochs and prints metrics
- `metrics.md` — brief notes + results
- `repro.md` — exact commands + seed

## Run

Activate your environment:
```bash
source .venv/bin/activate
Sanity check:
python sanity_check.py
Train (3 epochs):
python train.py --epochs 3 --seed 123

