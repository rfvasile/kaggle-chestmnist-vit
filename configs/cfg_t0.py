"""t0: a ViT on the grayscale images, one logit per label."""

import os
from copy import deepcopy

from configs.default_config import cfg as basic_cfg

cfg = deepcopy(basic_cfg)

# Identity
cfg.name = os.path.basename(__file__).split(".")[0]
cfg.output_dir = f"output/{cfg.name}"

# Modules
cfg.dataset = "data.ds_t0"
cfg.model = "models.mdl_t0"
cfg.post_process_pipeline = "postprocess.pp_t0"
cfg.metric = "metrics.metric_b1"

# Images
cfg.img_size = 64  # native size: no resizing
cfg.pixel_mean = 0.4981  # over the train images, in [0, 1]
cfg.pixel_std = 0.2453

# Augmentation (training only)
cfg.augment = True
cfg.aug_degrees = 5.0
cfg.aug_translate = 0.05  # share of the image side
cfg.aug_scale = [0.95, 1.05]
cfg.aug_brightness = 0.1
cfg.aug_contrast = 0.1

# Model
cfg.hidden_dim = 256
cfg.dropout = 0.1
cfg.patch_size = 4  # must divide img_size
cfg.depth = 6
cfg.num_heads = 8  # must divide hidden
cfg.mlp_ratio = 4

# Training
cfg.epochs = 100
cfg.batch_size = 256
cfg.lr = 5e-4
cfg.weight_decay = 0.05
cfg.schedule = "cosine"
cfg.warmup = 5  # in epochs
cfg.clip_grad = 1.0
