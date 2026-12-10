# Object tracking results

[Download results.json](results.json) · [Executed notebook](../object_tracking_from_scratch.ipynb)

## Full-clip replay

Processed all 2,452 frames across four clips on CUDA. The detector was torchvision Faster R-CNN ResNet-50 FPN with COCO_V1 weights. Frames were resized to a maximum long edge of 1333 pixels before detection. Each method used the same boxes, an IoU threshold of 0.50, and up to one missed frame. The clips have no full identity annotations. IDs created and recoveries describe tracker behavior and cannot establish tracking accuracy.

| Clip | Class filter | Score cutoff | Frames | Detections | Frames without detections |
|---|---|---|---|---|---|
| clip.mp4 | All | 0.5 | 977 | 1918 | 22 |
| clip_2.mp4 | All | 0.5 | 1062 | 1853 | 15 |
| clip_3.mp4 | cat | 0.75 | 258 | 272 | 0 |
| clip_4.mp4 | cat | 0.5 | 155 | 132 | 38 |

| Clip | Association | IDs created | Recoveries after a miss |
|---|---|---|---|
| clip.mp4 | Last box + greedy | 112 | 15 |
| clip.mp4 | Motion + greedy | 113 | 15 |
| clip.mp4 | Motion + global | 115 | 15 |
| clip_2.mp4 | Last box + greedy | 291 | 89 |
| clip_2.mp4 | Motion + greedy | 304 | 86 |
| clip_2.mp4 | Motion + global | 301 | 86 |
| clip_3.mp4 | Last box + greedy | 6 | 1 |
| clip_3.mp4 | Motion + greedy | 9 | 1 |
| clip_3.mp4 | Motion + global | 9 | 1 |
| clip_4.mp4 | Last box + greedy | 17 | 1 |
| clip_4.mp4 | Motion + greedy | 17 | 1 |
| clip_4.mp4 | Motion + global | 17 | 1 |

## Manual association check

This replay feeds the same two hand-labeled boxes from frames 20–29 of clip 4 to each tracker. It measures association over those ten frames independently of detector misses. The synthetic checks passed for assignment, crossing, short-gap recovery, expiry, and class gating.

| Association | Dark cat ID changes | White-and-black cat ID changes |
|---|---|---|
| Last box + greedy | 0 | 0 |
| Motion + greedy | 0 | 0 |
| Motion + global | 0 | 0 |
