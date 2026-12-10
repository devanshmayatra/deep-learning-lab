# MiniNN verification results

[Download results.json](results.json)

The [CNN verification notebook](../../neural_networks/cnn/mininn_test.ipynb), [Inception component notebook](../../neural_networks/inception/inception_c.ipynb), and [ResNet notebook](../../neural_networks/resnet/residualnet.ipynb) contain the saved component comparisons. They cover forward outputs, gradients, BatchNorm statistics, optimizer updates, and checkpoint state restoration.

The [instance segmentation notebook](../../neural_networks/segmentation/instance_segmentation.ipynb) also records nonzero gradients in the backbone and mask head and traces mask quality through proposal generation and mask placement.
