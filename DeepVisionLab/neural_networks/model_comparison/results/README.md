# Model comparison results

[Download results.json](results.json)

## CIFAR-10 validation accuracy

| Model | Validation accuracy | Pretrained |
|---|---:|---|
| Two-block CNN + horizontal flips | 66.50% | false |
| Deeper residual CNN + crops + AdamW | 78.42% | false |
| ResNet-18 frozen backbone | 86.58% | true |
| ResNet-18 last stage fine-tuned | 91.36% | true |

These experiments use different architectures, training budgets, and preprocessing. The selected fine-tuned transfer model achieved 91.05% test accuracy. [Comparison notebook](../classification_results.ipynb) · [Original classification artifact](classification_progress.json)
