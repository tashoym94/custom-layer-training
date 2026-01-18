import torch
from layers import LearnedAffine


def main():
    torch.manual_seed(0)

    layer = LearnedAffine(num_features=32)
    x = torch.randn(4, 32)
    y = layer(x)

    assert y.shape == x.shape, "Output shape mismatch"

    param_count = sum(p.numel() for p in layer.parameters())
    assert param_count == 64, f"Expected 64 params, got {param_count}"

    print("Sanity checks passed ✅")


if __name__ == "__main__":
    main()
