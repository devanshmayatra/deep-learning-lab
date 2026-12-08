import math

import torch
import torch.nn.functional as F

from .containers import Sequential
from .layers import Conv2D, Linear, ReLU
from torchvision.ops import roi_align


class RPNHead(Sequential):
    """Predict objectness logits and four offsets per anchor."""

    def __init__(
        self, in_channels, num_anchors, *, hidden_channels=None,
        device="cpu", generator=None
    ):
        if hidden_channels is None:
            hidden_channels = in_channels

        self.num_anchors = num_anchors
        self.shared = Sequential([
            Conv2D(
                in_channels, hidden_channels, 3, padding=1,
                device=device, generator=generator,
            ),
            ReLU(),
        ])
        self.objectness = Conv2D(
            hidden_channels, num_anchors, 1, device=device, generator=generator
        )
        self.box_regression = Conv2D(
            hidden_channels, 4 * num_anchors, 1,
            device=device, generator=generator,
        )
        super().__init__([self.shared, self.objectness, self.box_regression])

    def __call__(self, features):
        shared = self.shared(features)
        batch, _, height, width = shared.shape
        num_boxes = height * width * self.num_anchors

        # Flatten in row, column, anchor order. Each anchor owns four channels.
        logits = self.objectness(shared).permute(0, 2, 3, 1)
        deltas = self.box_regression(shared).permute(0, 2, 3, 1)
        return logits.reshape(batch, num_boxes), deltas.reshape(batch, num_boxes, 4)

class RoIHead(Sequential):
    """Classify pooled RoIs and predict class-agnostic box offsets."""

    def __init__(
        self, in_channels, num_classes, *, pooled_size=(7, 7),
        hidden_features=128, device="cpu", generator=None
    ):
        height, width = pooled_size
        self.shared = Sequential([
            Linear(
                in_channels * height * width, hidden_features,
                device=device, generator=generator,
            ),
            ReLU(),
        ])
        self.classifier = Linear(
            hidden_features, num_classes + 1, device=device, generator=generator
        )
        self.box_regression = Linear(
            hidden_features, 4, device=device, generator=generator
        )
        super().__init__([self.shared, self.classifier, self.box_regression])

    def __call__(self, pooled_features):
        shared = self.shared(pooled_features.flatten(1))
        return self.classifier(shared), self.box_regression(shared)


def _box_geometry(boxes):
    sizes = boxes[:, 2:] - boxes[:, :2]
    return boxes[:, :2] + 0.5 * sizes, sizes


def _encode_boxes(reference, target):
    center, size = _box_geometry(reference)
    target_center, target_size = _box_geometry(target)
    return torch.cat(((target_center - center) / size, (target_size / size).log()), dim=1)


def _decode_boxes(reference, offsets):
    center, size = _box_geometry(reference)
    center = center + offsets[:, :2] * size
    half_size = 0.5 * size * offsets[:, 2:].clamp(max=math.log(1000 / 16)).exp()
    return torch.cat((center - half_size, center + half_size), dim=1)


def _sample(labels, count, max_positive, *, negative_scores=None, hard_fraction=0.0):
    positive = (labels > 0).nonzero(as_tuple=True)[0]
    negative = (labels == 0).nonzero(as_tuple=True)[0]
    positive = positive[torch.randperm(len(positive), device=labels.device)[:max_positive]]
    negative_count = min(count - len(positive), len(negative))
    hard_count = int(negative_count * hard_fraction)
    if negative_scores is not None and hard_count:
        hardest = negative_scores.topk(hard_count).indices
        remaining = torch.ones(len(negative), dtype=torch.bool, device=labels.device)
        remaining[hardest] = False
        random_pool = negative[remaining]
        random_order = torch.randperm(len(random_pool), device=labels.device)
        random_negatives = random_pool[random_order[:negative_count - hard_count]]
        return torch.cat((positive, negative[hardest], random_negatives))

    random_order = torch.randperm(len(negative), device=labels.device)
    return torch.cat((positive, negative[random_order[:negative_count]]))

def build_mask_targets(boxes, matched_indices, gt_masks, output_size=(28, 28)):
    if len(boxes) == 0:
        return boxes.new_empty((0, *output_size), dtype=torch.float32)

    boxes = boxes.float()
    gt_masks = gt_masks.to(boxes.device)
    matched_indices = matched_indices.to(device=boxes.device, dtype=torch.long)
    matched_masks = gt_masks[matched_indices].float().unsqueeze(1)

    batch_indices = torch.arange(len(boxes), device=boxes.device, dtype=boxes.dtype)
    rois = torch.cat([batch_indices[:, None], boxes], dim=1)

    return roi_align(
        matched_masks,
        rois,
        output_size=output_size,
        spatial_scale=1.0,
        sampling_ratio=2,
        aligned=True,
    )[:, 0]


def _match(
    candidates, boxes, labels, *,
    low, high, force_match=False, return_matched_indices=False,
):
    from torchvision.ops import box_iou

    if len(boxes) == 0 or len(candidates) == 0:
        assigned = labels.new_zeros(len(candidates))
        encoded = candidates.new_zeros(candidates.shape)
        matched = labels.new_full((len(candidates),), -1)
    else:
        iou = box_iou(candidates, boxes)
        best_iou, matched = iou.max(dim=1)

        assigned = labels[matched].clone()
        assigned[best_iou < high] = -1
        assigned[best_iou < low] = 0

        if force_match:
            best_per_target = iou.max(dim=0).values
            rows = (iou == best_per_target).any(dim=1)
            assigned[rows] = labels[matched[rows]]

        encoded = _encode_boxes(candidates, boxes[matched])

    if return_matched_indices:
        return assigned, encoded, matched

    return assigned, encoded


class FasterRCNN(Sequential):
    """Single-feature-map detector for NCHW batches of equal-size images.

    Targets use pixel xyxy boxes and foreground labels starting at 1.
    Returns a loss dict in training mode and a detection dict per image in eval mode.
    Anchor sizes are side lengths in pixels and ratios are height / width.
    roi_hard_negative_fraction controls how many background RoIs are sampled by score.
    """

    def __init__(
        self, backbone, rpn_head, roi_head, *, stride=4, pooled_size=(7, 7),
        anchor_sizes=(16, 32, 64), anchor_ratios=(0.5, 1.0, 2.0),
        proposals_per_image=300, detections_per_image=100,
        score_threshold=0.01, use_roi_box_regression=True, roi_hard_negative_fraction=0.0,
    ):
        super().__init__([backbone, rpn_head, roi_head])
        self.backbone, self.rpn_head, self.roi_head = self.layers
        self.stride = stride
        self.pooled_size = pooled_size
        self.anchor_shapes = [
            (size / math.sqrt(ratio), size * math.sqrt(ratio))
            for size in anchor_sizes for ratio in anchor_ratios
        ]
        if len(self.anchor_shapes) != rpn_head.num_anchors:
            raise ValueError("Anchor shapes must match the RPN output channels.")
        self.proposals_per_image = proposals_per_image
        self.detections_per_image = detections_per_image
        self.score_threshold = score_threshold
        self.use_roi_box_regression = use_roi_box_regression
        if not 0.0 <= roi_hard_negative_fraction <= 1.0:
            raise ValueError("roi_hard_negative_fraction must be between 0 and 1.")
        self.roi_hard_negative_fraction = roi_hard_negative_fraction
        self.training = True

    def train(self):
        super().train()
        self.training = True

    def eval(self):
        super().eval()
        self.training = False

    def _anchors(self, features):
        return self._anchors_for_level(features, self.stride, self.anchor_shapes)

    @staticmethod
    def _anchors_for_level(features, stride, anchor_shapes):
        height, width = features.shape[-2:]
        y = (torch.arange(height, device=features.device, dtype=features.dtype) + 0.5)
        x = (torch.arange(width, device=features.device, dtype=features.dtype) + 0.5)
        yy, xx = torch.meshgrid(y * stride, x * stride, indexing="ij")
        centers = torch.stack((xx, yy), dim=-1).reshape(-1, 1, 2)
        half_size = features.new_tensor(anchor_shapes) / 2
        return torch.cat((centers - half_size, centers + half_size), dim=-1).reshape(-1, 4)

    @torch.no_grad()
    def _proposals(self, anchors, logits, deltas, image_size):
        from torchvision.ops import clip_boxes_to_image, nms, remove_small_boxes

        indices = logits.topk(min(2000, len(logits))).indices
        scores = logits[indices].sigmoid()
        boxes = clip_boxes_to_image(_decode_boxes(anchors[indices], deltas[indices]), image_size)
        valid = remove_small_boxes(boxes, 1e-3)
        keep = nms(boxes[valid], scores[valid], 0.7)[:self.proposals_per_image]
        return boxes[valid[keep]]

    def _pool(self, features, proposals):
        from torchvision.ops import roi_align

        return roi_align(
            features, proposals, self.pooled_size, spatial_scale=1 / self.stride,
            sampling_ratio=2, aligned=True,
        )

    def __call__(self, images, targets=None):
        if self.training and (targets is None or len(targets) != len(images)):
            raise ValueError("Training requires one target dictionary per image.")

        features = self.backbone(images)
        features, anchors, logits, deltas = self._rpn_predictions(features)
        image_size = images.shape[-2:]
        proposals = [
            self._proposals(anchors, scores, offsets, image_size)
            for scores, offsets in zip(logits, deltas)
        ]

        if self.training:
            return self._training_losses(features, anchors, logits, deltas, proposals, targets)

        classes, offsets = self.roi_head(self._pool(features, proposals))
        sizes = [len(boxes) for boxes in proposals]

        detections = [
            self._detections(boxes, scores, box_offsets, image_size)
            for boxes, scores, box_offsets in zip(
                proposals, classes.split(sizes), offsets.split(sizes)
            )
        ]

        from torchvision.ops import clip_boxes_to_image

        scale = getattr(self, "mask_box_scale", 1.0)
        final_boxes = []
        for detection in detections:
            boxes = detection["boxes"]
            center = (boxes[:, :2] + boxes[:, 2:]) * 0.5
            half_size = (boxes[:, 2:] - boxes[:, :2]) * (0.5 * scale)
            expanded = torch.cat((center - half_size, center + half_size), dim=1)
            final_boxes.append(clip_boxes_to_image(expanded, image_size))
        counts = [len(boxes) for boxes in final_boxes]
        height, width = image_size

        if sum(counts) == 0:
            for detection in detections:
                detection["masks"] = detection["boxes"].new_zeros(
                    (0, height, width), dtype=torch.bool
                )
            return detections

        mask_features = self._pool(features, final_boxes)
        mask_logits = self.mask_head(mask_features)  # [total_detections, 1, h, w]

        for detection, boxes, image_logits in zip(detections, final_boxes, mask_logits.split(counts)):
            masks = boxes.new_zeros((len(boxes), height, width), dtype=torch.bool)

            for i, (box, logits) in enumerate(zip(boxes, image_logits)):
                x1 = max(0, int(box[0].floor().item()))
                y1 = max(0, int(box[1].floor().item()))
                x2 = min(width, int(box[2].ceil().item()))
                y2 = min(height, int(box[3].ceil().item()))

                if x2 <= x1 or y2 <= y1:
                    continue

                resized = F.interpolate(
                    logits.unsqueeze(0),
                    size=(y2 - y1, x2 - x1),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                masks[i, y1:y2, x1:x2] = resized > 0

            detection["masks"] = masks

        return detections

    def _rpn_predictions(self, features):
        anchors = self._anchors(features)
        logits, deltas = self.rpn_head(features)
        return features, anchors, logits, deltas

    def _sample_rois(self, features, candidates, assigned):
        negative_scores = None
        if self.roi_hard_negative_fraction:
            negative_boxes = candidates[assigned == 0]
            max_positive = min(32, int((assigned > 0).sum()))
            if len(negative_boxes) > 128 - max_positive:
                with torch.no_grad():
                    logits, _ = self.roi_head(self._pool(features, [negative_boxes]))
                    negative_scores = logits.softmax(dim=1)[:, 1:].amax(dim=1)

        return _sample(
            assigned, 128, 32, negative_scores=negative_scores,
            hard_fraction=self.roi_hard_negative_fraction,
        )

    def _training_losses(self, features, anchors, logits, deltas, proposals, targets):
        objectness_loss = logits.sum() * 0
        rpn_box_loss = deltas.sum() * 0
        sampled_boxes, roi_labels, roi_targets = [], [], []
        mask_boxes, mask_gt_indices = [], []

        for image_index, (scores, offsets, candidates, target) in enumerate(
            zip(logits, deltas, proposals, targets)
        ):
            boxes = target["boxes"].to(anchors)
            labels = target["labels"].to(device=anchors.device, dtype=torch.long)
            anchor_labels, anchor_targets = _match(
                anchors, boxes, torch.ones_like(labels), low=0.30, high=0.70, force_match=True
            )
            selected = _sample(anchor_labels, 256, 128)
            positive = selected[anchor_labels[selected] > 0]
            if selected.numel():
                objectness_loss = objectness_loss + F.binary_cross_entropy_with_logits(
                    scores[selected], anchor_labels[selected].to(scores)
                )
            if positive.numel():
                rpn_box_loss = rpn_box_loss + F.smooth_l1_loss(
                    offsets[positive], anchor_targets[positive]
                )
                
            candidates = torch.cat((candidates, boxes), dim=0)
            assigned, encoded, matched_gt_idx = _match(
                candidates, boxes, labels,
                low=0.50, high=0.50,
                return_matched_indices=True,
            )

            assigned, encoded, matched_gt_idx = _match(
            candidates, boxes, labels, low=0.50, high=0.50,
                return_matched_indices=True,
            )

            selected = self._sample_rois(
                features[image_index:image_index + 1], candidates, assigned
            )
            sampled_boxes.append(candidates[selected])
            roi_labels.append(assigned[selected])
            roi_targets.append(encoded[selected])

            positive_selected = selected[assigned[selected] > 0]
            mask_boxes.append(candidates[positive_selected])
            mask_gt_indices.append(matched_gt_idx[positive_selected])
            
        mask_loss = features.sum() * 0.0

        if any(len(boxes) for boxes in mask_boxes):
            mask_features = self._pool(features, mask_boxes)
            mask_logits = self.mask_head(mask_features)[:, 0]  # [P, pooled_h, pooled_w]

            mask_targets = torch.cat([
                build_mask_targets(
                    boxes, gt_indices, target["masks"],
                    output_size=mask_logits.shape[-2:],
                )
                for boxes, gt_indices, target in zip(mask_boxes, mask_gt_indices, targets)
            ], dim=0).to(mask_logits)

            assert mask_logits.shape == mask_targets.shape
            mask_loss = F.binary_cross_entropy_with_logits(mask_logits, mask_targets)

        classes, offsets = self.roi_head(self._pool(features, sampled_boxes))
        labels = torch.cat(roi_labels)
        positive = labels > 0
        return {
            "loss_mask": mask_loss,
            "loss_objectness": objectness_loss / len(targets),
            "loss_rpn_box_reg": rpn_box_loss / len(targets),
            "loss_classifier": F.cross_entropy(classes, labels) if labels.numel() else classes.sum(),
            "loss_box_reg": (
                F.smooth_l1_loss(offsets[positive], torch.cat(roi_targets)[positive])
                if positive.any() else offsets[positive].sum()
            ),
        }

    def _detections(self, proposals, logits, offsets, image_size):
        from torchvision.ops import batched_nms, clip_boxes_to_image, remove_small_boxes

        boxes = _decode_boxes(proposals, offsets) if self.use_roi_box_regression else proposals
        boxes = clip_boxes_to_image(boxes, image_size)
        valid = remove_small_boxes(boxes, 1e-3)
        probabilities = logits[valid].softmax(dim=1)[:, 1:]
        rows, columns = (probabilities > self.score_threshold).nonzero(as_tuple=True)
        boxes, scores, labels = boxes[valid[rows]], probabilities[rows, columns], columns + 1
        keep = batched_nms(boxes, scores, labels, 0.5)[:self.detections_per_image]
        return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}


class TwoLevelFPN(Sequential):
    """Build stride-4 and stride-8 features from a stride-4 backbone."""

    def __init__(self, backbone, channels, *, device="cpu", generator=None):
        fine_projection = Conv2D(
            channels, channels, 1, device=device, generator=generator
        )
        coarse_projection = Conv2D(
            channels, channels, 3, stride=2, padding=1,
            device=device, generator=generator,
        )
        super().__init__([backbone, fine_projection, coarse_projection])
        self.backbone, self.fine_projection, self.coarse_projection = self.layers

    def __call__(self, images):
        features = self.backbone(images)
        coarse = self.coarse_projection(features)
        fine = self.fine_projection(features)
        fine = fine + F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")
        return fine, coarse


class FPNFasterRCNN(FasterRCNN):
    """Use both pyramid levels for proposals and the fine level for RoI Align."""

    def __init__(
        self, backbone, rpn_head, roi_head, *,
        fine_anchor_sizes=(16, 32, 64), coarse_anchor_sizes=(32, 64, 128),
        anchor_ratios=(0.5, 1.0, 2.0), **kwargs,
    ):
        super().__init__(
            backbone, rpn_head, roi_head, stride=4, anchor_sizes=fine_anchor_sizes,
            anchor_ratios=anchor_ratios, **kwargs,
        )
        self.coarse_anchor_shapes = [
            (size / math.sqrt(ratio), size * math.sqrt(ratio))
            for size in coarse_anchor_sizes for ratio in anchor_ratios
        ]
        if len(self.coarse_anchor_shapes) != rpn_head.num_anchors:
            raise ValueError("Coarse anchor shapes must match the shared RPN output channels.")

    def _rpn_predictions(self, features):
        fine, coarse = features
        fine_anchors = self._anchors(fine)
        coarse_anchors = self._anchors_for_level(coarse, 8, self.coarse_anchor_shapes)
        fine_logits, fine_deltas = self.rpn_head(fine)
        coarse_logits, coarse_deltas = self.rpn_head(coarse)
        return (
            fine,
            torch.cat((fine_anchors, coarse_anchors), dim=0),
            torch.cat((fine_logits, coarse_logits), dim=1),
            torch.cat((fine_deltas, coarse_deltas), dim=1),
        )
