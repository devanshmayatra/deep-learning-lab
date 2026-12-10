# Object tracking

[Open the notebook](object_tracking_from_scratch.ipynb) · [View results](results/)

The tracker associates Faster R-CNN detections across frames. It compares greedy last-box IoU, greedy constant-velocity IoU, and global constant-velocity IoU with class gating and one-frame recovery.

Run the notebook from this directory in an environment with PyTorch, torchvision, SciPy, OpenCV, and Jupyter. It uses CUDA when available. The first run needs the torchvision Faster R-CNN ResNet-50 FPN weights in the local cache or network access to download them.

Place the following inputs under the ignored data directory.

- `clip.mp4`, `clip_2.mp4`, `clip_3.mp4`, and `clip_4.mp4`
- `clip_4_boxes.json` with the identity names in `identities` and two XYXY boxes per frame in `boxes_by_frame`, keyed by the one-based frame numbers 20–29

The notebook processes every frame and writes the aggregate run to `data/tracking_run.json`. The [results folder](results/) contains the shareable summary and JSON export.
