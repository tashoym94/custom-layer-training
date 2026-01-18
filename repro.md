## Reproducibility

Seed used: **123**

The training script sets seeds with:
- `torch.manual_seed(seed)`
- `torch.cuda.manual_seed_all(seed)`
- `random.seed(seed)`
- `numpy.random.seed(seed)`

### Environment setup (macOS)

Create venv (Python 3.12) and activate:
```bash
python3.12 -m venv .venv
source .venv/bin/activate

Install dependencies:
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "numpy<2"

Run sanity check
python sanity_check.py

Train for 3 epochs
python train.py --epochs 3 --seed 123 --batch-size 128 --lr 3e-4 --weight-decay 1e-2
