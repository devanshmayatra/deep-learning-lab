# Deep Learning Lab

A notebook-based study of neural networks, from scalar backpropagation and character-level RNNs, LSTMs, and transformers to image classification, object detection, tracking, and segmentation.

The repository includes **MiniNN**, an educational library built with PyTorch tensor operations and autograd. I implement components, compare them with native PyTorch, and investigate how architecture and training choices affect results.

My foundations follow Karpathy’s course and Michigan Online. The FPN Faster R-CNN, Mask R-CNN transfer, ViT ablations, BraTS, and EuroSAT are my own extensions.

Separate project repositories: [BraTS 3D brain tumor segmentation](https://github.com/devanshmayatra/brain-tumor-segmentation-3d) and [EuroSAT ViT](https://github.com/devanshmayatra/eurostat-vit).

[Highlights](#highlights) · [Repository and Results](#repository-and-results) · [Datasets](#datasets) · [CIFAR-100](#cifar-100-results) · [Detection](#object-detection) · [Tracking](#object-tracking) · [Segmentation](#segmentation) · [Transformers](#sequence-models-and-vision-transformers) · [Representation Learning](#representation-learning) · [Toy VQA](#toy-vqa-from-start-to-finish) · [Install](#install-the-libraries) · [Run the Notebooks](#run-the-notebooks)

## Highlights

- **29.11% VOC07 mAP50** on the Pascal VOC 2007 test set with an 18-block ResNet-FPN Faster R-CNN trained from scratch in MiniNN.
- **73.64% CIFAR-100 test accuracy** with a ResNet-34 trained from scratch. Validation ECE was **8.81%**, and mean batch-1 inference latency was **6.026 ms** on an NVIDIA RTX 5070 Ti Laptop GPU.
- **70.28% Penn–Fudan test mask AP50** after transferring the VOC detector backbone into MiniNN Mask R-CNN, up from **57.38%** with scratch initialization on the same split.
- Built convolution, pooling, normalization, activation, dropout, Inception and residual blocks, plus Adam and AdamW, model and optimizer checkpoints, and learning-rate scheduling.
- Checked forward outputs, gradients, BatchNorm statistics, attention, and optimizer updates against PyTorch.
- On CIFAR-10, the custom CNN reached **78.42% validation accuracy**, and the ImageNet-pretrained ResNet-18 reached **91.05% test accuracy**.

## Repository and Results

The four source folders in `DeepVisionLab/` are `mininn/`, `minitransformers/`, `neural_networks/`, and `transformers/`. Neural network experiments are grouped by topic. Transformer experiments are grouped under classifier, detection, and segmentation.

Each results folder contains a README and a machine-readable `results.json`. The JSON includes named sections, numeric table rows, and individual observations. Percentage values use a 0–100 scale, and missing table values are `null`. Existing experiment artifacts remain available alongside the exports.

| Location | Contents | Results |
|---|---|---|
| [Fundamentals](basics/) | Convolution, embeddings, gradients, initialization, and numerical stability | [Exercise results](basics/results/) |
| [Micrograd](micrograd/) | Computation graphs and scalar backpropagation | [Results](micrograd/results/) |
| [Makemore](makemore/) | Character-level language models and manual backpropagation | [Results](makemore/results/) |
| [Recurrent networks](DeepVisionLab/neural_networks/rnn/) | RNN and LSTM mechanics, delayed recall, and name modeling | [Name modeling notebook](DeepVisionLab/neural_networks/rnn/rnn.ipynb) |
| [Transformers](DeepVisionLab/transformers/) | Self-attention, character modeling, and Vision Transformers | [CIFAR-10](DeepVisionLab/transformers/classifier/vit_from_scratch.ipynb) · [CIFAR-100](DeepVisionLab/transformers/classifier/vit.ipynb) |
| [Representation learning](DeepVisionLab/representation_learning/) | SimCLR probes, image–text retrieval, and toy VQA | [Results index](DeepVisionLab/representation_learning/) |
| [MLP](DeepVisionLab/neural_networks/mlp/) | Fully connected image classifiers | [Results](DeepVisionLab/neural_networks/mlp/results/) |
| [CNN](DeepVisionLab/neural_networks/cnn/) | CIFAR-10 convolutional baselines and component checks | [Results](DeepVisionLab/neural_networks/cnn/results/) |
| [Inception](DeepVisionLab/neural_networks/inception/) | Inception implementations and experiments | [Experiment results](DeepVisionLab/neural_networks/inception/results/) |
| [ResNet](DeepVisionLab/neural_networks/resnet/) | Residual networks, metrics, and TensorBoard runs | [Experiment results](DeepVisionLab/neural_networks/resnet/results/) |
| [Transfer learning](DeepVisionLab/neural_networks/transfer_learning/) | ImageNet-pretrained ResNet fine-tuning | [Results and prediction examples](DeepVisionLab/neural_networks/transfer_learning/results/) |
| [Object detection](DeepVisionLab/neural_networks/object_detection/) | Synthetic localization, Pascal VOC Faster R-CNN, and wheat detection | [Results and run peaks](DeepVisionLab/neural_networks/object_detection/results/) |
| [Object tracking](DeepVisionLab/neural_networks/object_tracking/) | IoU association, constant-velocity tracking, and full-clip replay | [Results](DeepVisionLab/neural_networks/object_tracking/results/) |
| [Segmentation](DeepVisionLab/neural_networks/segmentation/) | Synthetic masks, VOC semantic segmentation, and Penn–Fudan Mask R-CNN | [Results and run peaks](DeepVisionLab/neural_networks/segmentation/results/) |
| [Model comparison](DeepVisionLab/neural_networks/model_comparison/) | Cross-model reports and figures | [Classification progress](DeepVisionLab/neural_networks/model_comparison/results/) |
| [MiniNN](DeepVisionLab/mininn/) | Reusable neural network and detection components | [Verification results](DeepVisionLab/mininn/results/) |
| [MiniTransformers](DeepVisionLab/minitransformers/) | Self-attention, transformer blocks, and a Vision Transformer | [Attention notebook](DeepVisionLab/transformers/classifier/attention_from_scratch.ipynb) |

## Datasets

| Dataset | Local path | Setup |
|---|---|---|
| Names | `data/names.txt` | Supply the names file for Makemore, recurrent name modeling, and character-transformer experiments. |
| CIFAR-10 and CIFAR-100 | `data/cifar/` | The training notebooks use torchvision to download the datasets as needed. |
| Pascal VOC 2012 and 2007 | `data/voc/` | Shared by object detection, Mini-DETR, and segmentation. torchvision downloads VOC 2012 train/validation and VOC 2007 test as needed. An existing extraction should have `VOCdevkit/VOC2012/` and `VOCdevkit/VOC2007/` under this directory. |
| Global Wheat Detection | `DeepVisionLab/neural_networks/object_detection/data/global-wheat-detection/` | Extract the competition files here, including `train.csv`, `sample_submission.csv`, `train/`, and `test/`. |
| Penn–Fudan pedestrians | `data/penn_fudan/PennFudanPed/` | Shared by neural network and transformer segmentation. The Penn–Fudan instance segmentation notebook downloads and extracts it as needed. |
| Object tracking clips | `DeepVisionLab/neural_networks/object_tracking/data/` | Place the four local clips and the clip 4 manual annotations here. |

Git ignores these dataset paths and the local model weights. Keep downloaded data and image annotations in the corresponding data directory.

## CIFAR-100 Results

Both architecture families were trained from scratch using 45,000 training images, a fixed 5,000-image validation split with seed `42`, and the separate 10,000-image test set. Validation guided configuration and checkpoint selection.

| Selected configuration | Parameters | Validation accuracy | Test accuracy | Test NLL |
|---|---:|---:|---:|---:|
| Inception + BatchNorm + AdamW | 822,660 | 68.98% | 68.08% | **1.1754** |
| ResNet-34 + SiLU + AdamW + label smoothing | 21,336,804 | **73.70%** | **73.64%** | 1.1781 |

These compare complete configurations with different capacities and training settings. Higher accuracy does not necessarily imply lower NLL.

![Final test accuracy](DeepVisionLab/neural_networks/model_comparison/figures/inception_resnet_final_test_accuracy.png)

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

![Training curves](DeepVisionLab/neural_networks/resnet/figures/resnet34_label_smoothing_training_curves.png)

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

![Accuracy versus throughput](DeepVisionLab/neural_networks/model_comparison/figures/inception_resnet_accuracy_vs_throughput.png)

Inception and ResNet benchmarks were collected in separate sessions. This is a descriptive comparison rather than a controlled performance study.

## Object Detection

The notebooks progress from [bounding-box conversions and IoU](DeepVisionLab/neural_networks/object_detection/localization_baseline.ipynb) through [single-object localization](DeepVisionLab/neural_networks/object_detection/single_object_localization.ipynb) and [synthetic multi-object detection](DeepVisionLab/neural_networks/object_detection/multi_object_detection.ipynb) to [Pascal VOC 2012](DeepVisionLab/neural_networks/object_detection/real_images_two_class_baseline.ipynb). The VOC notebook starts with cats and dogs, then expands to all 20 classes.

| Experiment | Split | Recorded result |
|---|---|---:|
| Synthetic single-object localization | Validation | Mean IoU **0.7296** |
| Synthetic multi-object detection, strided convolutional head | Held-out synthetic test | **62.68% F1** |
| VOC cats and dogs, 128 × 128 input, score cutoff 0.28 | Held-out half of VOC validation | **12.29% F1** |
| VOC 20 classes, 4 × 4 grid, 128 × 128 input | Tuning half of VOC validation | **4.46% mAP50** |
| VOC 20 classes, 8 × 8 grid, 128 × 128 input | Tuning half of VOC validation | **3.88% mAP50** |

The VOC experiments use 5,717 official training images and split the official validation set with seed 42 into 2,911 tuning images and 2,912 held-out images. The 20-class rows report the best validation checkpoints. mAP50 averages per-class average precision at an IoU threshold of 0.50.

The 20-class notebook compares box coverage, score ranking, and the effect of non-maximum suppression. [Synthetic validation predictions](DeepVisionLab/neural_networks/object_detection/figures/multi_object_validation_predictions.png.png) illustrate the grid detector on generated examples.

### Faster R-CNN on Pascal VOC

The [two-stage implementation notebook](DeepVisionLab/neural_networks/object_detection/rcnn.ipynb) develops region proposals and RoI classification and refinement. The [Faster R-CNN experiments notebook](DeepVisionLab/neural_networks/object_detection/voc20_torchvision_fasterrcnn.ipynb) trains MiniNN detectors from scratch and evaluates a COCO-pretrained torchvision reference fine-tuned on VOC.

| Detector | VOC 2007 test mAP50, 11-point | VOC 2007 test mAP50, all-points |
|---|---:|---:|
| MiniNN 12-block ResNet, flip + crop | 19.1889% | 15.8916% |
| MiniNN 18-block ResNet with two-level FPN, flip + crop | **29.1054%** | **26.9565%** |
| torchvision ResNet-50 FPN v2, COCO fine-tuning with flip + crop | 70.1774% | 72.0993% |

The 18-block model trained for 60 epochs at 256 × 256 with AdamW and cosine decay. Its epoch-57 checkpoint reached **29.7695%** 11-point mAP50 on the VOC 2012 tuning split before evaluation on 4,952 VOC 2007 test images. The notebook checks test images for overlap with VOC 2012 using image IDs and decoded-pixel hashes. The two mAP50 columns use the same IoU threshold of 0.50 and different precision-recall interpolation rules.

### Global Wheat Detection

The [wheat notebook](DeepVisionLab/neural_networks/object_detection/kaggle_global_wheat_detection.ipynb) loads bounding boxes from the competition CSV, fine-tunes a torchvision detector, and writes a local submission CSV.

## Object Tracking

The tracker replays four local clips containing **2,452 frames**. It feeds the same Faster R-CNN detections to last-box greedy matching, constant-velocity greedy matching, and constant-velocity global assignment. On ten manually annotated frames, all three methods kept both cat IDs stable. The full clips report ID creation and recovery counts. [Tracking results](DeepVisionLab/neural_networks/object_tracking/results/)

## Segmentation

- **Pascal VOC 2012 semantic segmentation.** The CIFAR-100-initialized MiniNN ResNet-34 with a skip connection and weighted cross-entropy peaked at **25.24% validation mIoU**.
- **Penn–Fudan instance segmentation.** On the same 25-image test split, MiniNN mask AP50 was **57.38%** from scratch and **70.28%** with a VOC detector backbone. COCO-pretrained torchvision Mask R-CNN reached **89.35%** mask AP50.

The [segmentation results](DeepVisionLab/neural_networks/segmentation/results/) include box AP, mask AP75, and the validation peaks used for model selection.

## MiniNN

| Module | Responsibilities |
|---|---|
| `layers.py` | Linear, convolution, activations, BatchNorm, pooling, flattening, and dropout |
| `containers.py` | Sequential containers, Inception branches, and residual blocks |
| `optim.py` | Adam and AdamW |
| `training.py` | Training and sample-weighted evaluation |
| `checkpoint.py` | Model and optional optimizer save/load |
| `detection.py` | Region proposal and RoI heads, Faster R-CNN, and feature pyramid support |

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

I compared MiniTransformers self-attention with PyTorch’s `torch.nn.functional.scaled_dot_product_attention` on the same seeded random query, key, and value tensors. The maximum absolute error was **4.441 × 10⁻¹⁶** in float64 both with and without causal masking. [Executed attention check](DeepVisionLab/transformers/classifier/attention_from_scratch.ipynb)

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

## Sequence Models and Vision Transformers

The [recurrent name-modeling notebook](DeepVisionLab/neural_networks/rnn/rnn.ipynb) uses a seed-42 split of 26,544 training and 2,950 validation names after deduplication. Recorded validation NLL was **2.4607** for the bigram baseline, **2.1793** for the RNN, and **2.1208** for the LSTM. The recurrent models ran for five epochs. The [recurrent mechanics notebook](DeepVisionLab/neural_networks/rnn/rnn_from_scratch.ipynb) covers delayed recall.

The [attention notebook](DeepVisionLab/transformers/classifier/attention_from_scratch.ipynb) builds self-attention and a character transformer. The [ViT notebook](DeepVisionLab/transformers/classifier/vit_from_scratch.ipynb) uses MiniTransformers to compare CIFAR-10 classifiers with 8 × 8 patches.

| CIFAR-10 ViT | Selected epoch | Validation accuracy | Test accuracy |
|---|---:|---:|---:|
| Two blocks, baseline | 25 | 55.26% | 54.19% |
| Four blocks with augmentation | 24 | 59.32% | **58.89%** |

The four-block augmented checkpoint gained **4.70 percentage points** on the 10,000-image test set. Model depth and augmentation both differ between these runs.

### CIFAR-100 Vision Transformers

These from-scratch runs use 4 × 4 patches, width 192, six transformer blocks, and a 150-epoch budget. They hold out 5,000 training images for validation and select checkpoints before evaluating on the 10,000-image test set. The two-stage variant pools the 8 × 8 patch grid to 4 × 4 after the first three blocks. [CIFAR-100 ViT notebook](DeepVisionLab/transformers/classifier/vit.ipynb)

| Model | Selected epoch | Validation accuracy | Test accuracy | Test loss |
|---|---:|---:|---:|---:|
| Flat ViT | 135 | 50.08% | 49.26% | 2.4185 |
| Flat ViT + Mixup | 130 | 52.96% | 52.43% | 2.1168 |
| Two-stage ViT + Mixup | 146 | 53.44% | **52.65%** | 2.1160 |

### Related project: EuroSAT ViT

The EuroSAT project uses this lab's MiniTransformers ViT and MiniNN training loop for 10-class satellite image classification. The scratch model reached **90.89% test accuracy**, and the ImageNet-21k-pretrained ViT-B/16 reached **98.37%** after fine-tuning on the same 2,700-image test split. The project provides its own data setup, split, training notebooks, and evaluation. [EuroSAT ViT repository](https://github.com/devanshmayatra/eurostat-vit)

## Representation Learning

[Representation-learning notebooks and exports](DeepVisionLab/representation_learning/)

- **SimCLR.** Two independently augmented views per CIFAR-100 image train a ResNet-18 encoder. A frozen linear probe reached **39.66% test accuracy**, compared with **21.84%** for random features. [SimCLR results](DeepVisionLab/representation_learning/simclr/results/)
- **Toy CLIP.** A CNN and mean-pooled text embeddings learn image–caption retrieval on synthetic shapes. Random translations and global average pooling raised retrieval on held-out shifts from **43.8% to 100%**. [Toy CLIP results](DeepVisionLab/representation_learning/clip/results/)

### Toy VQA from Start to Finish

[Run the notebook](DeepVisionLab/representation_learning/vqa/toy_vqa.ipynb) · [Results and JSON](DeepVisionLab/representation_learning/vqa/results/)

#### 1. Color, shape, and captioning

Start with four synthetic 32 × 32 RGB scenes containing red or blue squares and circles. A CNN with global average pooling makes one image token, followed by question tokens in a width-32 causal transformer with four heads. Train on answers and end tokens, then generate autoregressively. Test translations of ±6 pixels horizontally and vertically. The first model got **32/32** answers plus EOS. The joint VQA and captioning model got **32/32** answers plus EOS and **16/16** exact captions plus EOS.

#### 2. Position and counting

Replace the global token with a 2 × 2 grid of CNN tokens for left/right questions. Train on 24 examples with vertical offsets −3, 0, and +3, and test on 16 examples at −6 and +6. The model got **16/16** sides plus EOS. For counting, generate non-overlapping red squares with random sides of 4–10 pixels and random positions, using 1,024 training and 256 test examples. A 4 × 4 grid alone did not improve accuracy. Add 128 equal-area one-vs-two pairs with random translations, 90° rotations, gaps, and quadrant placement. The augmented 4 × 4 run reached **91.8%** and passed all four equal-area probe pairs. This run also trained longer.

| Counting model | Test count accuracy | Equal-area probe pairs correct |
| --- | --- | --- |
| 2 × 2 grid | 80.1% | 0 |
| 4 × 4 grid | 78.1% | 1 |
| 4 × 4 grid + matched pairs | 91.8% | 4 |

#### 3. Color-specific counts and spatial relations

Generate non-overlapping red and blue squares at random positions and sizes, and ask both color-count questions per scene. The 4 × 4 model got **306/320** answers plus EOS, **116/128** unequal-count pairs correct, and **109/128** correct both before and after swapping colors. For spatial relations, hold out horizontal position pairs, randomize vertical positions and swap color order. Oversampling same-half training layouts improved held-out answers from **193/240 to 217/240** and fully correct same-half layouts from **0/18 to 16/18**.

#### 4. Two-turn dialogue

Generate square/circle scenes with varied colors, object order, and vertical positions on the held-out layout split. The first turn asks for a color and the second asks where that object is. Both models answered the first turn correctly on 544/544 examples. The one-layer model got **272/544** full dialogues and **0/136** paired same-color follow-ups. The two-layer causal model got **544/544** full dialogues and **136/136** paired follow-ups.

#### 5. Compositional counting and sweep tests

Ask how many red squares lie on either side of a blue circle in five-object scenes with distractors. Hold out horizontal layouts and vary render positions. The original 4 × 4 model scored **69.9%** on the 512 general count questions. Adding controlled sweeps to training, with the reference circle crossing three square positions, raised that score to **75.8%**. On the separate held-out sweep set, the original and sweep-trained models produced **201/512** and **300/512** exact answers plus EOS, respectively. The latter completed **4/64** sweeps. Flag supervision supplies one yes/no target per square. Coordinate channels, finer pooling, and transformer object tokens did not solve the crossing test.

| Sweep model | Exact count + EOS (of 512) | Correct crossings (of 192) | Complete sweeps (of 64) |
| --- | --- | --- | --- |
| Original compositional model | 201 | 12 | 0 |
| Original + sweep training | 300 | 51 | 4 |
| Direct sweep model | 177 | 0 | 0 |
| Flag supervision | 281 | 55 | 5 |
| Flags + coordinate channels | 269 | 29 | 1 |
| Flags + 8 × 8 grid | 167 | 8 | 0 |
| Object-token transformer | 244 | 0 | 0 |
| Binary-color object-token transformer | 264 | 4 | 0 |

#### 6. Detect objects, compare coordinates, and count

First train a small MLP on ground-truth object tokens. It predicts a side flag from square x, circle x, and the question direction. Sum the flags to obtain the answer. Then train a two-convolution strip detector to predict the class and horizontal center from 4 × 32 RGB strips. At evaluation, feed predicted classes and centers into the same comparator. The detector got **100%** strip classification, **0.070 px** center MAE on occupied strips, and exactly one blue circle in **256/256** scenes. The final pipeline assumes the synthetic generator’s strip layout and evaluates only held-out synthetic sweeps.

| Comparator input | Correct counts (of 512) | Correct crossings (of 192) | Complete sweeps (of 64) |
| --- | --- | --- | --- |
| Ground-truth object coordinates | 512 | 192 | 64 |
| Predicted classes and centers | 512 | 192 | 64 |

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

## Install the Libraries

The local `deepvisionlab` package includes `mininn` and `minitransformers` and requires Python 3.10 or later. From the repository root:

```bash
python -m pip install -e "./DeepVisionLab[logging]"
```

The `logging` extra installs TensorBoard. `VisionTransformer` accepts a square `image_size` that defaults to 32. The patch size must divide it evenly. The EuroSAT scratch notebook uses 64 × 64 inputs. [Package configuration](DeepVisionLab/pyproject.toml)

## Run the Notebooks

Use an environment with Python, PyTorch, torchvision, NumPy, Matplotlib, JupyterLab, and TensorBoard. Several training notebooks select `cuda` directly and expect a CUDA-capable PyTorch installation. Some foundational notebooks also use Graphviz, and the Rust log-sum-exp exercise uses a Rust notebook kernel. The wheat notebook uses pandas. Object tracking uses SciPy and OpenCV. The Faster R-CNN notebook imports Weights & Biases, and the 60-epoch training cell is configured to log metrics online as well as to local TensorBoard logs.

From the repository root in Bash or WSL:

```bash
export PYTHONPATH="$PWD/DeepVisionLab${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p data/cifar
mkdir -p DeepVisionLab/neural_networks/{cnn,inception,transfer_learning}/checkpoints
mkdir -p DeepVisionLab/neural_networks/resnet/checkpoints/{resnet18,resnet34}
mkdir -p DeepVisionLab/neural_networks/object_detection/checkpoints/{voc_cat_dog,voc20}
jupyter lab
```

Open a notebook from the JupyterLab file browser and run it with its containing folder as the kernel working directory. Run cells in order to build the datasets and models before evaluation. Checkpoint-dependent cells need the matching local weights, which are produced by the corresponding training cells.

- Classification: start with the [MLP baseline](DeepVisionLab/neural_networks/mlp/mlp_baseline.ipynb) and [CNN baseline](DeepVisionLab/neural_networks/cnn/cnn_baseline.ipynb), then explore [Inception](DeepVisionLab/neural_networks/inception/mini_inception.ipynb), [ResNet](DeepVisionLab/neural_networks/resnet/residualnet.ipynb), or [transfer learning](DeepVisionLab/neural_networks/transfer_learning/transfer_learning.ipynb).
- Detection: start with the [localization baseline](DeepVisionLab/neural_networks/object_detection/localization_baseline.ipynb), then follow the progression above.

The CIFAR-10 ViT notebook opens the shared training set with downloads disabled. Populate the shared CIFAR directory with an earlier classification notebook first. The CIFAR-100 ViT notebook uses the shared `data/cifar/` directory and downloads CIFAR-100 there as needed.

Inspect the training histories from the repository root:

```bash
tensorboard --logdir_spec=resnet:DeepVisionLab/neural_networks/resnet/runs,detection:DeepVisionLab/neural_networks/object_detection/runs,segmentation:DeepVisionLab/neural_networks/segmentation/runs,vit:DeepVisionLab/transformers/classifier/runs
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

Retain compact result summaries and exported figures with their experiments. TensorBoard event files record training histories.

## Limitations and Next Steps

- Most comparisons are single runs; complete randomness control and multi-seed estimates remain future work.
- Validation was reused across tuning decisions.
- Some early staged runs have epoch-label caveats documented in their result summaries.
- Models are CIFAR adaptations, not exact original-paper reproductions.
- Custom `unfold` convolution trades simplicity for memory and speed; native kernels are more efficient in the measured workloads.
- The grid detector comparisons use the VOC 2012 tuning split. The Faster R-CNN table uses the VOC 2007 test split. The torchvision reference uses COCO pretraining.
- Engineering follow-up: consolidate automated tests, pin dependencies, and improve exact training resumption.

## Acknowledgments

The foundational work follows Andrej Karpathy’s *Neural Networks: Zero to Hero* and Michigan Online’s *Deep Learning for Computer Vision*.

Architecture and evaluation study draws on the Inception, ResNet, Adam, initialization, and calibration papers listed above.

PyTorch and Torchvision provide the underlying computation, datasets, native references, and pretrained models.
