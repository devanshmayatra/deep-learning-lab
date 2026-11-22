# Deep Learning Lab

Neural networks and computer vision, from scalar backpropagation to training and evaluating Inception and ResNet models.

The repository includes **MiniNN**, an educational library built with PyTorch tensor operations and autograd. I implement components, compare them with native PyTorch, and investigate how architecture and training choices affect results.

## Highlights

- Built custom convolution, pooling, normalization, activation, dropout, Inception, and residual components.
- Implemented Adam and AdamW, model/optimizer checkpoints, and learning-rate scheduling.
- Checked outputs, gradients, BatchNorm statistics, and optimizer updates against native PyTorch.
- Achieved **73.64% CIFAR-100 test accuracy** with a CIFAR-adapted ResNet-34 trained from scratch.
- Evaluated calibration, class-level errors, inference latency, throughput, and GPU allocation.
- Earlier CIFAR-10 experiments achieved **78.42% validation accuracy** with a custom CNN and **91.05% test accuracy** with an ImageNet-pretrained ResNet-18.

Results across datasets and pretraining settings are separate experiments, not directly comparable scores.

## Repository

| Location | Contents |
|---|---|
| [basics](basics/) | Fundamentals by topic |
| [micrograd](micrograd/) | Computation graphs, chain rule, and backpropagation |
| [makemore](makemore/) | Character-level modeling, embeddings, and manual backpropagation |
| [MLP](DeepVisionLab/mlp/) | Fully connected image classifiers |
| [CNN](DeepVisionLab/cnn/) | Convolutional baselines and component checks |
| [Inception](DeepVisionLab/inception/) | Inception implementations and experiments |
| [ResNet](DeepVisionLab/resnet/) | Residual networks, figures, and TensorBoard runs |
| [Transfer learning](DeepVisionLab/transfer_learning/) | ImageNet-pretrained ResNet fine-tuning |
| [Object detection](DeepVisionLab/object_detection/) | Synthetic localization and Pascal VOC detection |
| [Model comparison](DeepVisionLab/model_comparison/) | Cross-model reports and figures |
| [MiniNN](DeepVisionLab/mininn/) | Reusable components |

Shared datasets live under the ignored root `data/` folder. Makemore uses `data/names.txt`, and vision classification notebooks use `data/cifar/` for CIFAR-10 and CIFAR-100. Pascal VOC lives in the ignored `DeepVisionLab/object_detection/data/` folder.

## CIFAR-100 Results

Both architecture families were trained from scratch using 45,000 training images, a fixed 5,000-image validation split with seed `42`, and the separate 10,000-image test set. Validation guided configuration and checkpoint selection.

| Selected configuration | Parameters | Validation accuracy | Test accuracy | Test NLL |
|---|---:|---:|---:|---:|
| Inception + BatchNorm + AdamW | 822,660 | 68.98% | 68.08% | **1.1754** |
| ResNet-34 + SiLU + AdamW + label smoothing | 21,336,804 | **73.70%** | **73.64%** | 1.1781 |

These compare complete configurations with different capacities and training settings. Higher accuracy does not necessarily imply lower NLL.

![Final test accuracy](DeepVisionLab/model_comparison/figures/inception_resnet_final_test_accuracy.png)

### Selected ResNet-34 Configuration

- CIFAR stem: 3×3 convolution, stride 1, padding 1; no initial max pooling.
- Residual stages: `[3, 4, 6, 3]` blocks at widths `[64, 128, 256, 512]`.
- BatchNorm and SiLU, with projection shortcuts at stage transitions.
- Global average pooling followed by a 100-class linear classifier.
- AdamW: initial learning rate `0.001`, weight decay `0.001`.
- Cosine learning-rate decay to `0.00001` over 40 epochs.
- Batch size `32`; label smoothing `0.1`.
- Training augmentation: `RandomCrop(32, padding=4)` and horizontal flipping.
- Deterministic evaluation using `ToTensor()`.
- Selected checkpoint: **epoch 36**.

Experiments explored ResNet-18/34, Adam/AdamW, augmentation, ReLU/SiLU, learning-rate schedules, weight decay, and label smoothing. The best recorded ResNet-18 configuration reached **72.18% validation accuracy**.

![Training curves](DeepVisionLab/resnet/figures/resnet34_label_smoothing_training_curves.png)

Training loss uses smoothed targets; validation loss uses ordinary cross-entropy. Their difference is not a direct train–validation loss gap.

### Calibration and Error Analysis

Selected ResNet-34 **validation** results:

| Metric | Value |
|---|---:|
| Accuracy | 73.70% |
| NLL | 1.1995 |
| Mean confidence | 64.90% |
| ECE, 15 equal-width bins | 8.81% |
| Multiclass Brier score | 0.3814 |
| Mean confidence on incorrect predictions | 39.60% |

The Brier score sums squared errors across classes, then averages across examples.

The reliability diagram showed underconfidence in most bins, alongside individual incorrect predictions above 95% confidence. Analysis included per-class precision and recall, confusion counts, and visual inspection of confident mistakes.

Recurring confusions included seal → otter, mouse → hamster, and bowl → plate. Visual similarities suggest hypotheses rather than proving which features the model used.

Temperature scaling has not been applied. These calibration metrics describe validation data; test calibration has not been measured.

### Inference Performance

Selected ResNet-34 on an **NVIDIA GeForce RTX 5070 Ti Laptop GPU**, using FP32, evaluation mode, and disabled gradient recording:

| Batch size | Mean batch latency | Median | P95 | Throughput |
|---|---:|---:|---:|---:|
| 1 | 6.026 ms | 5.935 ms | 6.915 ms | 166.0 images/s |
| 32 | 40.915 ms | 37.857 ms | 56.953 ms | 782.1 images/s |

Timing used 20 warm-up passes, 100 measured passes, and CUDA synchronization. Inputs were already on the GPU; data loading and transfers are excluded.

At batch size 32, peak PyTorch allocation was **2,590.78 MiB**, with **162.00 MiB** above the warmed baseline. Other live tensors contribute to these measurements; they are not isolated model-memory requirements.

![Accuracy versus throughput](DeepVisionLab/model_comparison/figures/inception_resnet_accuracy_vs_throughput.png)

Inception and ResNet benchmarks were collected in separate sessions. This is a descriptive comparison rather than a controlled performance study.

## MiniNN

| Module | Responsibilities |
|---|---|
| `layers.py` | Linear, convolution, activations, BatchNorm, pooling, flattening, and dropout |
| `containers.py` | Sequential containers, Inception branches, and residual blocks |
| `optim.py` | Adam and AdamW |
| `training.py` | Training and sample-weighted evaluation |
| `checkpoint.py` | Model and optional optimizer save/load |

**Implementation scope:** PyTorch supplies tensors, CPU/GPU execution, and automatic differentiation. MiniNN implements layer computations, composition, and optimizer updates. It is not an independent tensor engine or a drop-in replacement for `torch.nn`.

Convolution progressed from explicit sliding windows to `unfold` plus matrix multiplication. Max pooling supports padding with negative infinity.

Current residual blocks apply an activation after addition and use convolution + BatchNorm projections when shapes change. Earlier simplified residual CNN experiments used different blocks.

### Verification

Targeted checks cover:

- Custom/native forward outputs and input/parameter gradients.
- Inception branch shapes and channel concatenation.
- Residual identity and projection paths.
- BatchNorm running statistics and evaluation behavior.
- Pooling, nested train/eval propagation, and state restoration.
- Full ResNet forward and backward comparisons.
- AdamW updates, learning-rate changes, and optimizer-state restoration.

These checks support correctness on the tested cases; they are not a comprehensive automated test suite.

## Earlier CIFAR-10 Work

| Experiment | Validation accuracy | Test accuracy |
|---|---:|---:|
| Augmented two-block CNN, selected epoch 47 | 66.50% | 66.24% |
| MiniNN AdamW with crops and flips | 70.44% | — |
| Native PyTorch AdamW with crops and flips | 72.72% | — |
| Deeper custom-designed CNN, flatten classifier | 78.42% | — |
| ImageNet-pretrained ResNet-18, classifier only | 86.58% | — |
| ImageNet-pretrained ResNet-18, final stage fine-tuned | 91.36% | 91.05% |

The selected transfer model achieved test cross-entropy **0.2755**. It used pretrained-weight transforms with 224×224 inputs and a different pretraining budget.

Detailed earlier experiments remain in the notebooks.

## Fundamentals and Papers

Practical exercises cover embedding/one-hot equivalence, shape reasoning, manual gradients, stable log-sum-exp and softmax in Python/Rust, PReLU gradients, initialization, and convolution arithmetic.

| Paper / topic | Current study status |
|---|---|
| Adam | Reading and focused review complete; optimizer implemented |
| Calibration | Reading and focused review complete; evaluation implemented; temperature scaling pending |
| Accurate computation of log-sum-exp and softmax | Reading/review and finite-input Python/Rust practicals complete |
| Delving Deep into Rectifiers | Reading/review complete; guided PReLU gradients checked against autograd |
| Xavier initialization | Reading/review and guided initialization comparison complete |
| Convolution arithmetic | Assigned early sections and forward practical complete; later sections deferred |
| Going Deeper with Convolutions | Reading, custom implementation, verification, training, and evaluation complete |
| Deep Residual Learning for Image Recognition | Reading, custom blocks, ResNet-18/34 training, verification, and final evaluation complete |

Completion refers to the studied scope, not full reproduction of each paper’s experiments.

## Running the Work

Dependencies include Python, PyTorch, torchvision, NumPy, Matplotlib, Jupyter, and TensorBoard.

Install a PyTorch build appropriate for your CPU/CUDA environment. A fully pinned environment is not yet provided.

From the repository root:

```bash
PYTHONPATH="$PWD/DeepVisionLab" jupyter lab
```

Use each notebook's own folder as its kernel working directory. Before saving checkpoints in a fresh checkout, create the checkpoint folders you need. For example, from the repository root:

```bash
mkdir -p DeepVisionLab/{cnn,inception,transfer_learning,object_detection}/checkpoints
mkdir -p DeepVisionLab/resnet/checkpoints/{resnet18,resnet34}
```

Start with `mlp_baseline.ipynb` and `cnn_baseline.ipynb`. Subsequent work includes:

- `mini_nn.ipynb`
- `mininn_test.ipynb`
- `pytorch_baseline.ipynb`
- `transfer_learning.ipynb`
- `mini_inception.ipynb`
- `residualnet.ipynb`

Run cells in order. For Makemore, use its notebook folder as the kernel working directory. Create fresh models after architecture changes, and attach each optimizer to the model being trained.

To inspect the ResNet runs from the repository root:

```bash
tensorboard --logdir DeepVisionLab/resnet/runs
```

### Checkpoints

Recreate the matching architecture and optimizer before loading their states.

```python
mini.save_checkpoint(
    "training_checkpoint.pt",
    model,
    optimizer=optimizer,
    epoch=10,
)

saved_epoch = mini.load_checkpoint(
    "training_checkpoint.pt",
    model,
    optimizer=optimizer,
    device=device,
)
```

Exact replay additionally requires RNG, scheduler, and data-pipeline state. Restoring the best checkpoint is distinct from resuming the last training epoch.

Dataset directories, caches, and `.pt`/`.pth` checkpoints should be excluded from Git. Retain result summaries and exported figures. TensorBoard event files contain logged histories, not model checkpoints.

## Limitations and Next Steps

- Most comparisons are single runs; complete randomness control and multi-seed estimates remain future work.
- Validation was reused across tuning decisions.
- Some early staged runs have epoch-label caveats documented in their result summaries.
- Models are CIFAR adaptations, not exact original-paper reproductions.
- Custom `unfold` convolution trades simplicity for memory and speed; native kernels are more efficient in the measured workloads.
- Next: a focused RNN/LSTM/GRU module, followed by segmentation.
- MRI classification remains a separate possible project requiring a dataset and split audit.
- Engineering follow-up: consolidate automated tests, pin dependencies, and improve exact training resumption.

## Acknowledgments

The foundational work follows Andrej Karpathy’s *Neural Networks: Zero to Hero* and Michigan Online’s *Deep Learning for Computer Vision*.

Architecture and evaluation study draws on the Inception, ResNet, Adam, initialization, and calibration papers listed above.

PyTorch and Torchvision provide the underlying computation, datasets, native references, and pretrained models.