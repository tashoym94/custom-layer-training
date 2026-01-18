## Metrics / Notes (FashionMNIST, 3 epochs)

I trained a small MLP on FashionMNIST for 3 epochs using CrossEntropyLoss, AdamW, and a StepLR scheduler. The model includes a custom LearnedAffine layer (y = x * scale + bias), which applies a learnable per-feature scaling and shifting step after the first hidden ReLU. This adds a small number of parameters (2 × hidden_dim) while giving the network flexibility to adjust activation magnitudes.

Results improved each epoch. Training loss decreased from **0.5856** (epoch 1) to **0.4130** (epoch 2) and **0.3765** (epoch 3). Validation loss decreased from **0.4634** to **0.4222** to **0.4057**. Validation accuracy increased from **0.8320** to **0.8492** to **0.8541**. StepLR reduced the learning rate each epoch (0.000270 → 0.000243 → 0.000219), which helped keep training stable as the model converged.

What worked: AdamW with weight decay produced smooth training and avoided instability. Evaluation correctly uses `model.eval()` and `torch.no_grad()`, so metrics reflect inference behavior.

What I’d change next: I would log metrics to a CSV/JSONL file and run an ablation comparing performance with and without LearnedAffine. I’d also try OneCycleLR to see if similar accuracy can be reached faster.
