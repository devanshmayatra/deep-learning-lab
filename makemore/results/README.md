# Makemore results

[Download results.json](results.json)

| Experiment | Training loss | Validation loss |
|---|---:|---:|
| [Three-character MLP](../makemore_2.ipynb) | 2.1512 | 2.1844 |
| [Initialization and normalization study](../makemore_3.ipynb) | 2.0657 | 2.1058 |
| [Manual backpropagation](../makemore_4.ipynb) | 2.0702 | 2.1111 |

The values are from saved notebook outputs. The [bigram exercise](../makemore_1.ipynb) records 228,146 examples. The manual backpropagation notebook also compares its intermediate and parameter gradients with autograd.
