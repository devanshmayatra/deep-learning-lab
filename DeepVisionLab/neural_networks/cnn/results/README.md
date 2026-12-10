# CNN results

[Download results.json](results.json)

| CIFAR-10 experiment | Validation accuracy | Test accuracy |
|---|---:|---:|
| Augmented two-block CNN | 66.50% | 66.24% |
| MiniNN AdamW with crops and flips | 70.44% | |
| Native PyTorch AdamW with crops and flips | 72.72% | |
| Deeper CNN with a flatten classifier | 78.42% | |

The table records earlier experiments with different architectures and training settings. Empty cells indicate that a test score is absent from the summary. [CNN baseline](../cnn_baseline.ipynb) · [PyTorch comparison](../pytorch_baseline.ipynb) · [Classification progress](../../model_comparison/results/classification_progress.json)
