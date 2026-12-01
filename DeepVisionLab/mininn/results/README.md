# MiniNN verification results

[Download results.json](results.json)

The [CNN verification notebook](../../cnn/mininn_test.ipynb), [Inception component notebook](../../inception/inception_c.ipynb), and [ResNet notebook](../../resnet/residualnet.ipynb) contain the saved component comparisons. They cover forward outputs, gradients, BatchNorm statistics, optimizer updates, and checkpoint state restoration.

The [instance segmentation notebook](../../segmentation/instance_segmentation.ipynb) also records nonzero gradients in the backbone and mask head and traces mask quality through proposal generation and mask placement.
