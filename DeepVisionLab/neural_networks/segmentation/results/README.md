# Segmentation results

[Download results.json](results.json)

## Pascal VOC 2012 semantic segmentation

The table reports the peak logged validation mean IoU for the 21-class task, which includes background. Void pixels are ignored. [VOC semantic segmentation notebook](../semantic_segmentation_real.ipynb)

| ResNet-34 initialization and decoder | Best validation mIoU | Logged epoch |
|---|---:|---:|
| Random initialization | 13.17% | 13 |
| CIFAR-100 initialization | 20.87% | 14 |
| CIFAR-100 initialization + skip connection | 23.01% | 14 |
| CIFAR-100 initialization + skip connection + weighted cross-entropy | 25.24% | 15 |

The foreground probes evaluate classification on known foreground pixels. Both metrics below use the epoch with the highest logged macro foreground recall for each run.

| Feature extractor | Validation foreground accuracy | Validation macro foreground recall | Logged epoch |
|---|---:|---:|---:|
| ResNet-18, random | 14.69% | 9.41% | 2 |
| ResNet-18, ImageNet | 71.90% | 68.72% | 3 |
| MiniNN ResNet-34, random | 6.43% | 7.89% | 4 |
| MiniNN ResNet-34, CIFAR-100 | 36.15% | 25.83% | 5 |

## Penn–Fudan pedestrian instance segmentation

The notebook uses the same seed-42 split of 120 train, 25 validation, and 25 test images for the models below. AP50 and AP75 denote average precision at IoU thresholds of 0.50 and 0.75. The test numbers come from the notebook's saved checkpoint evaluations. [Penn–Fudan experiment notebook](../penn_fudan_instance_segmentation.ipynb)

| Model | Test box AP50 | Test box AP75 | Test mask AP50 | Test mask AP75 |
|---|---:|---:|---:|---:|
| MiniNN Mask R-CNN, scratch | 63.42% | 13.61% | 57.38% | 7.02% |
| MiniNN Mask R-CNN, VOC detector backbone transfer | 78.64% | 44.86% | 70.28% | 7.78% |
| torchvision Mask R-CNN ResNet-50 FPN, COCO-pretrained | 89.35% | 81.57% | 89.35% | 79.80% |

MiniNN validation runs below include configurations without a recorded test row.

| MiniNN run | Best validation mask AP75 | Logged epoch |
|---|---:|---:|
| penn_fudan_mininn_maskrcnn_r12_256_bs2_ep80 | 5.56% | 15 |
| penn_fudan_mininn_maskrcnn_r18_adamw_cosine_256_bs2_ep80 | 12.12% | 44 |
| penn_fudan_mininn_maskrcnn_r18_adamw_cosine_256_bs2_hflip_ep80 | 9.40% | 62 |
| penn_fudan_mininn_maskrcnn_r18_spatial_head_adamw_cosine_256_bs2_ep80 | 9.83% | 63 |
| penn_fudan_mininn_r18_voc_ep60_backbone_adamw_cosine_ep80 | 23.23% | 33 |

## Synthetic segmentation

The [semantic rectangle notebook](../semantic_segmentation.ipynb) examines pixel IoU, skip connections, and distractor sensitivity. The [synthetic Mask R-CNN notebook](../instance_segmentation.ipynb) reports **48.72% mask AP75** on its synthetic test set with mask-box scale 1.2. These are results on generated rectangles.
