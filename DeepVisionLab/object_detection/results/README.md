# Object detection results

[Download results.json](results.json)

## Saved evaluations

| Experiment | Evaluation split | Metric | Mean IoU | F1 | Score cutoff |
|---|---|---|---:|---:|---:|
| Synthetic single-object localization | Validation | Mean IoU | 0.7296 | | |
| Synthetic multi-object detector, strided convolutional head | Held-out synthetic test | F1 | | 62.68% | |
| VOC cats and dogs, 128 × 128 | Held-out half of VOC 2012 validation | F1 | | 12.29% | 0.28 |

[Single-object localization](../single_object_localization.ipynb) · [Synthetic multi-object detection](../multi_object_detection.ipynb) · [VOC grid detectors](../real_images_two_class_baseline.ipynb)

| Faster R-CNN model | VOC 2007 test mAP50, 11-point | VOC 2007 test mAP50, all-points |
|---|---:|---:|
| MiniNN 12-block ResNet, flip + crop | 19.1889% | 15.8916% |
| MiniNN 18-block ResNet-FPN, flip + crop, epoch 57 of 60 | 29.1054% | 26.9565% |
| torchvision ResNet-50 FPN v2, COCO-pretrained and fine-tuned with flip + crop | 70.1774% | 72.0993% |

The Faster R-CNN scores use the notebook's 4,952-image VOC 2007 test evaluation. The [wheat notebook](../kaggle_global_wheat_detection.ipynb) records local submission generation. [Faster R-CNN experiments](../voc20_torchvision_fasterrcnn.ipynb)

## Local training logs

The table shows the highest scalar recorded for each run under `runs/`. Logged steps follow the writer's step counter, which can repeat across restarted event files. Proposal recall measures region proposals and uses a separate metric from detector mAP50.

| TensorBoard run | Validation metric | Peak | Logged step |
|---|---|---:|---:|
| resnet_12block_adam_cosine_detector | mAP50 | 16.41% | 29 |
| resnet_12block_adamw_detector | mAP50 | 16.99% | 25 |
| resnet_12block_detector | mAP50 | 16.28% | 26 |
| voc20_grid8_128px_adam_bs32_ep10 | mAP50 | 3.88% | 5 |
| voc20_grid_128px_adam_bs32_ep10 | mAP50 | 4.46% | 7 |
| voc20_mini_frcnn_joint_scratch_20261124_062541 | mAP50 | 13.10% | 25 |
| voc20_mini_frcnn_resnet_12block_fpn_adamw_cosine_256 | mAP50 | 18.35% | 26 |
| voc20_mini_frcnn_resnet_12block_fpn_adamw_cosine_256_hardneg_roi_ft5 | mAP50 | 18.52% | 4 |
| voc20_mini_frcnn_resnet_12block_fpn_adamw_cosine_256_hflip | mAP50 | 18.25% | 26 |
| voc20_mini_frcnn_resnet_12block_fpn_adamw_cosine_256_hflip_crop | mAP50 | 19.11% | 29 |
| voc20_mini_frcnn_resnet_12block_fpn_adamw_cosine_256_random_roi_ft5 | mAP50 | 19.07% | 4 |
| voc20_mini_frcnn_resnet_12block_stride4_adamw_cosine_256 | mAP50 | 16.72% | 28 |
| voc20_mini_frcnn_resnet_18block_fpn_adamw_cosine_256_hflip_crop | mAP50 | 20.60% | 28 |
| voc20_mini_frcnn_resnet_18block_fpn_adamw_cosine_256_hflip_crop_ep60 | mAP50 | 29.77% | 57 |
| voc20_mini_frcnn_resnet_6block_stride4 | mAP50 | 16.12% | 28 |
| voc20_rpn_128px_9anchors_adam_ep10 | Proposal recall at 100, IoU 0.50 | 56.41% | 8 |
| voc20_tv_frcnn_r50fpn_v2_coco_hflip_crop | mAP50 | 66.50% | 4 |
