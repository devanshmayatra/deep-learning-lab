results = {
  "schema_version": "1.0",
  "title": "All reported ResNet experiment results",
  "provenance": "User-reported results and retained conversation summaries. Missing values are null. Raw notebooks/checkpoints were not re-audited for this export.",
  "scope": "Includes ResNet-18 and ResNet-34 retained runs, deferred gated experiment, and discarded diagnostics. This is an experiment summary, not a complete per-epoch archive.",
  "dataset": {
    "name": "CIFAR-100",
    "classes": 100,
    "train_examples": 45000,
    "validation_examples": 5000,
    "test_examples": 10000,
    "split_seed": 42,
    "evaluation_transform": "ToTensor",
    "crop_flip_transforms": [
      "RandomCrop(32, padding=4)",
      "RandomHorizontalFlip(p=0.5)",
      "ToTensor"
    ]
  },
  "architectures": {
    "resnet18": {
      "blocks_per_stage": [
        2,
        2,
        2,
        2
      ],
      "stage_channels": [
        64,
        128,
        256,
        512
      ],
      "trainable_parameters": 11224932
    },
    "resnet34": {
      "blocks_per_stage": [
        3,
        4,
        6,
        3
      ],
      "stage_channels": [
        64,
        128,
        256,
        512
      ],
      "trainable_parameters": null
    },
    "shared": "CIFAR 3x3 stride-1 padded stem, no initial max pool, projection shortcuts for transitions, global average pooling, 100-class classifier."
  },
  "experiments": [
    {
      "id": "resnet18_relu_adam_noaug",
      "depth": 18,
      "activation": "ReLU",
      "optimizer": "Adam",
      "augmentation": "none",
      "selected_epoch_label": 13,
      "validation_accuracy_pct": 60.38,
      "validation_nll": 1.6881,
      "training_accuracy_pct": 99.85,
      "test_accuracy_pct": null,
      "status": "retained",
      "epoch_label_note": "Stage 1 restored epoch 6. Ten additional epochs were labeled 11–20; selected label 13 corresponds to effective trajectory epoch 9."
    },
    {
      "id": "resnet18_relu_adam_flip",
      "depth": 18,
      "activation": "ReLU",
      "optimizer": "Adam",
      "augmentation": "horizontal_flip",
      "selected_epoch_label": 14,
      "validation_accuracy_pct": 65.2,
      "validation_nll": 1.4535,
      "training_accuracy_pct": 99.16,
      "test_accuracy_pct": null,
      "status": "retained",
      "epoch_label_note": "Stage 1 restored epoch 9. Stage 2 labels started at 11; selected label 14 corresponds to effective trajectory epoch 13."
    },
    {
      "id": "resnet18_relu_adam_crop_flip",
      "depth": 18,
      "activation": "ReLU",
      "optimizer": "Adam",
      "augmentation": "crop_and_horizontal_flip",
      "selected_epoch_label": 20,
      "validation_accuracy_pct": 69.58,
      "validation_nll": 1.1843,
      "training_accuracy_pct": 91.76,
      "test_accuracy_pct": null,
      "status": "retained"
    },
    {
      "id": "resnet18_relu_adamw_noaug",
      "depth": 18,
      "activation": "ReLU",
      "optimizer": "AdamW",
      "augmentation": "none",
      "selected_epoch_label": 11,
      "validation_accuracy_pct": 59.78,
      "validation_nll": 1.5778,
      "training_accuracy_pct": 98.23,
      "test_accuracy_pct": null,
      "status": "retained",
      "weight_decay": 0.0001,
      "epoch_label_note": "Stage 1 restored epoch 6. Stage 2 labels started at 11; selected label 11 corresponds to effective trajectory epoch 7."
    },
    {
      "id": "resnet18_relu_adamw_flip",
      "depth": 18,
      "activation": "ReLU",
      "optimizer": "AdamW",
      "augmentation": "horizontal_flip",
      "selected_epoch_label": 16,
      "validation_accuracy_pct": 64.66,
      "validation_nll": 1.5783,
      "training_accuracy_pct": 99.69,
      "test_accuracy_pct": null,
      "status": "retained",
      "weight_decay": 0.0001,
      "epoch_label_note": "Stage 1 restored epoch 9. Stage 2 labels started at 11; selected label 16 corresponds to effective trajectory epoch 15."
    },
    {
      "id": "resnet18_relu_adamw_crop_flip",
      "depth": 18,
      "activation": "ReLU",
      "optimizer": "AdamW",
      "augmentation": "crop_and_horizontal_flip",
      "selected_epoch_label": 17,
      "validation_accuracy_pct": 69.22,
      "validation_nll": 1.1542,
      "training_accuracy_pct": 88.63,
      "test_accuracy_pct": null,
      "status": "retained",
      "weight_decay": 0.0001,
      "epoch_label_note": "Stage 1 restored epoch 9; additional epochs were labeled 10–19.",
      "checkpoint": "best_resnet18_flip_crop_adamw_ep19.pt"
    },
    {
      "id": "resnet18_silu_adam_crop_flip",
      "depth": 18,
      "activation": "SiLU",
      "optimizer": "Adam",
      "augmentation": "crop_and_horizontal_flip",
      "selected_epoch_label": 18,
      "validation_accuracy_pct": 69.54,
      "validation_nll": 1.1997,
      "training_accuracy_pct": 90.02,
      "test_accuracy_pct": null,
      "status": "retained",
      "scheduler": "manual_learning_rate_change",
      "epochs_logged": 20
    },
    {
      "id": "resnet18_silu_adamw_plateau",
      "depth": 18,
      "activation": "SiLU",
      "optimizer": "AdamW",
      "augmentation": "crop_and_horizontal_flip",
      "selected_epoch_label": 20,
      "validation_accuracy_pct": 72.18,
      "validation_nll": 1.1494,
      "training_accuracy_pct": null,
      "test_accuracy_pct": null,
      "status": "retained",
      "weight_decay": 0.0001,
      "scheduler": "validation_loss_plateau",
      "epochs_logged": 20,
      "training_loss_at_selected_epoch": 0.2205,
      "selected_epoch_learning_rate": 0.00001
    },
    {
      "id": "resnet18_swiglu_gn_adamw_plateau",
      "depth": 18,
      "activation": "SiLU_with_ConvSwiGLU",
      "optimizer": "AdamW",
      "augmentation": "crop_and_horizontal_flip",
      "selected_epoch_label": 19,
      "validation_accuracy_pct": 66.64,
      "validation_nll": 1.3071,
      "training_accuracy_pct": null,
      "test_accuracy_pct": null,
      "status": "archived_deferred",
      "trainable_parameters": 12625252,
      "epochs_logged": 20,
      "training_loss_at_selected_epoch": 0.3825,
      "normalization_note": "GroupNorm added around the convolutional gate; BatchNorm elsewhere.",
      "reason": "User deferred SwiGLU and GroupNorm."
    },
    {
      "id": "resnet34_silu_adamw_plateau_bs64",
      "depth": 34,
      "activation": "SiLU",
      "optimizer": "AdamW",
      "augmentation": "crop_and_horizontal_flip",
      "selected_epoch_label": 22,
      "validation_accuracy_pct": 70.54,
      "validation_nll": 1.2577,
      "training_accuracy_pct": null,
      "test_accuracy_pct": null,
      "status": "discarded_from_main_comparison",
      "reason": "User discarded this run and restarted with batch size 32.",
      "batch_size": 64,
      "epochs_logged": 25,
      "weight_decay": 0.0001
    },
    {
      "id": "resnet34_silu_adamw_plateau_bs32",
      "depth": 34,
      "activation": "SiLU",
      "optimizer": "AdamW",
      "augmentation": "crop_and_horizontal_flip",
      "selected_epoch_label": 23,
      "validation_accuracy_pct": 70.94,
      "validation_nll": 1.2111,
      "training_accuracy_pct": null,
      "test_accuracy_pct": null,
      "status": "retained",
      "batch_size": 32,
      "epochs_logged": 31,
      "weight_decay": 0.0001,
      "lr_patience": 3,
      "lr_factor": 0.1,
      "min_lr": 0.000001,
      "training_loss_at_selected_epoch": 0.2204,
      "tied_best_epoch_labels": [
        23,
        27
      ],
      "tie_note": "Epoch 27 also reached 70.94%; strict greater-than selection retains epoch 23."
    },
    {
      "id": "resnet34_silu_adamw_slow_decay_bs32",
      "depth": 34,
      "activation": "SiLU",
      "optimizer": "AdamW",
      "augmentation": "crop_and_horizontal_flip",
      "selected_epoch_label": 34,
      "validation_accuracy_pct": 70.94,
      "validation_nll": 1.7647,
      "training_accuracy_pct": null,
      "test_accuracy_pct": null,
      "status": "retained",
      "batch_size": 32,
      "epochs_logged": 34,
      "planned_epochs": 40,
      "stopped_early_by_user": true,
      "weight_decay": 0.0001,
      "lr_patience": 5,
      "lr_factor": 0.5,
      "min_lr": 0.00001,
      "training_loss_at_selected_epoch": 0.0231
    },
    {
      "id": "resnet34_silu_adamw_cosine_wd1e4",
      "depth": 34,
      "activation": "SiLU",
      "optimizer": "AdamW",
      "augmentation": "crop_and_horizontal_flip",
      "selected_epoch_label": 34,
      "validation_accuracy_pct": 70.84,
      "validation_nll": 1.7407,
      "training_accuracy_pct": null,
      "test_accuracy_pct": null,
      "status": "retained",
      "batch_size": 32,
      "epochs_logged": 40,
      "weight_decay": 0.0001,
      "scheduler": "cosine",
      "initial_lr": 0.001,
      "min_lr": 0.00001,
      "training_loss_at_selected_epoch": 0.0301
    },
    {
      "id": "resnet34_silu_adamw_cosine_wd1e3",
      "depth": 34,
      "activation": "SiLU",
      "optimizer": "AdamW",
      "augmentation": "crop_and_horizontal_flip",
      "selected_epoch_label": 40,
      "validation_accuracy_pct": 71.64,
      "validation_nll": 1.7192,
      "training_accuracy_pct": null,
      "test_accuracy_pct": null,
      "status": "retained",
      "batch_size": 32,
      "epochs_logged": 40,
      "weight_decay": 0.001,
      "scheduler": "cosine",
      "initial_lr": 0.001,
      "min_lr": 0.00001,
      "training_loss_at_selected_epoch": 0.0148
    },
    {
      "id": "resnet34_silu_adamw_cosine_wd1e3_ls01",
      "depth": 34,
      "activation": "SiLU",
      "optimizer": "AdamW",
      "augmentation": "crop_and_horizontal_flip",
      "selected_epoch_label": 36,
      "validation_accuracy_pct": 73.7,
      "validation_nll": 1.1995,
      "training_accuracy_pct": null,
      "test_accuracy_pct": 73.64,
      "status": "retained",
      "batch_size": 32,
      "epochs_logged": 40,
      "weight_decay": 0.001,
      "scheduler": "cosine",
      "initial_lr": 0.001,
      "min_lr": 0.00001,
      "label_smoothing": 0.1,
      "training_loss_at_selected_epoch": 0.8493,
      "training_loss_definition": "Cross-entropy with label smoothing 0.1; not directly comparable with unsmoothed training loss.",
      "checkpoint": "best_resnet34_silu_cosine_wd1e3_ls01_bs32_40ep.pt",
      "test_nll": 1.1781,
      "validation_correct": 3685,
      "validation_incorrect": 1315,
      "test_correct": 7364,
      "test_incorrect": 2636,
      "validation_calibration": {
        "mean_confidence_pct": 64.9,
        "ece_pct": 8.81,
        "ece_bins": 15,
        "binning": "equal-width",
        "brier_score": 0.3814,
        "brier_convention": "Sum over classes then average over examples",
        "mean_confidence_on_incorrect_pct": 39.6,
        "observation": "Mostly underconfident"
      },
      "test_calibration": null
    }
  ],
  "failed_diagnostics": [
    {
      "id": "resnet18_swiglu_bn",
      "status": "failed_nonfinite_validation",
      "trainable_parameters": 12621412,
      "description": "Eval activations exploded through gates. Finite training outputs did not establish full validation stability. Additional BatchNorm alone did not resolve the reported failure."
    },
    {
      "id": "resnet34_cosine_nested_loop_error",
      "status": "invalid_scheduler_integration",
      "description": "Nested epoch loop repeatedly set LR to minimum and printed epoch 40; excluded from model comparisons."
    }
  ],
  "selected_experiment_id": "resnet34_silu_adamw_cosine_wd1e3_ls01",
  "final_model_benchmark": {
    "gpu": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
    "dtype": "torch.float32",
    "image_shape": [
      3,
      32,
      32
    ],
    "scope": "Forward only; inputs already on GPU; eval and no_grad",
    "warmup_iterations": 20,
    "timed_iterations": 100,
    "timing": "CPU wall timer with CUDA synchronization",
    "measurements": [
      {
        "batch_size": 1,
        "mean_batch_latency_ms": 6.026,
        "median_batch_latency_ms": 5.935,
        "p95_batch_latency_ms": 6.915,
        "throughput_images_per_second": 166
      },
      {
        "batch_size": 32,
        "mean_batch_latency_ms": 40.915,
        "median_batch_latency_ms": 37.857,
        "p95_batch_latency_ms": 56.953,
        "throughput_images_per_second": 782.1,
        "peak_allocated_gpu_memory_mib": 2590.78,
        "peak_increase_above_warmed_baseline_mib": 162
      }
    ],
    "memory_note": "All live device tensors are included; not verified as isolated model memory.",
    "earlier_batch1_probe": {
      "mean_batch_latency_ms": 7.858,
      "median_batch_latency_ms": 6.306,
      "p95_batch_latency_ms": 17.003,
      "throughput_images_per_second": 127.3
    }
  },
  "final_test_comparison": [
    {
      "model": "CIFAR-adapted Inception + BatchNorm + AdamW",
      "accuracy_pct": 68.08,
      "nll": 1.1754
    },
    {
      "model": "CIFAR-adapted ResNet-34 + SiLU + AdamW + label smoothing",
      "accuracy_pct": 73.64,
      "nll": 1.1781
    }
  ],
  "limitations": [
    "Single-run comparisons; not statistical significance estimates.",
    "Global augmentation and loader randomness were not all verified controlled.",
    "Some early staged runs resumed the best checkpoint with inaccurate epoch labels; notes preserve known provenance.",
    "Only the selected ResNet-34 has a reported final test evaluation.",
    "Calibration results are validation-only.",
    "No temperature scaling applied.",
    "No new formal paper assessment grades inferred."
  ]
}
