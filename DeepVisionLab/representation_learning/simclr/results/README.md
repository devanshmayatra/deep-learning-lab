# SimCLR on CIFAR-100 results

[Download results.json](results.json) · [Notebook](../simclr_cifar100.ipynb)

## CIFAR-100 pretraining and evaluation

The notebook splits CIFAR-100 into 45,000 training and 5,000 validation images with seed 42. The official test set contains 10,000 images. Each training image supplies two independently augmented views. The pipeline uses a 32 × 32 random resized crop (scale 0.3–1.0), horizontal flip, color jitter with probability 0.8, grayscale with probability 0.2, and tensor conversion. Probe images use tensor conversion and feature standardization from training-set statistics.

## Models and results

The encoder is a scratch ResNet-18 with a CIFAR stem and 512 features. A 512 → 512 → 128 projector feeds the contrastive loss at temperature 0.2. Pretraining runs for 10 epochs with AdamW. A 512 → 100 linear probe trains on frozen features for up to 20 epochs and is selected on validation. The random baseline uses the same encoder architecture. Contrastive loss fell from 3.0588 to 1.4677.

| Frozen encoder | Validation accuracy | Test accuracy | Selected probe epoch |
| --- | --- | --- | --- |
| SimCLR | 38.98% | 39.66% | 20 |
| Random initialization | 22.28% | 21.84% | 19 |
