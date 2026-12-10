# Transfer learning results

[Download results.json](results.json)

## CIFAR-10 ResNet-18 fine-tuning

| Epoch | Training loss | Validation loss | Validation accuracy |
|---|---:|---:|---:|
| 1 | 0.3273 | 0.3051 | 89.10% |
| 2 | 0.2293 | 0.2978 | 89.66% |
| 3 | 0.1712 | 0.2697 | 90.46% |
| 4 | 0.1259 | 0.2576 | 91.36% |
| 5 | 0.0909 | 0.2646 | 91.10% |

Epoch 4 was selected on validation. The saved test result was 91.05% accuracy and 0.2755 cross-entropy. [Transfer learning notebook](../transfer_learning.ipynb) · [Original training history](resnet18_finetuning_history.json) · [Prediction examples](resnet18_prediction_examples.json)
