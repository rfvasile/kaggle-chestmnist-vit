import math

import torch
from torch import nn
from torchvision.models import VisionTransformer

CFG_KEYS = {"hidden_dim", "patch_size", "num_heads", "depth", "dropout", "mlp_ratio"}


class Net(nn.Module):
    """torchvision's VisionTransformer with its own init, sized like the hand-written ViT of mdl_t0."""

    def __init__(self, dataset, cfg, mode="train"):
        super().__init__()
        C, H, W = dataset[0]["image"].shape
        assert H == W

        self.model = VisionTransformer(
            image_size=H,
            patch_size=cfg.patch_size,
            num_layers=cfg.depth,
            num_heads=cfg.num_heads,
            hidden_dim=cfg.hidden_dim,
            mlp_dim=cfg.mlp_ratio * cfg.hidden_dim,
            num_classes=len(cfg.labels),
            dropout=cfg.dropout,
        )

        # torchvision expects 3 input channels
        self.model.conv_proj = nn.Conv2d(
            in_channels=C,
            out_channels=cfg.hidden_dim,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
        )
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        """Keep torchvision's init; only redo it for conv_proj, replaced after the model was built."""
        # As torchvision's VisionTransformer.__init__, vision_transformer.py lines 245-250
        conv = self.model.conv_proj
        assert isinstance(conv, nn.Conv2d) and conv.bias is not None

        # LeCun init for conv_proj: std = sqrt(1 / fan_in), bias = 0
        fan_in = conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1]
        nn.init.trunc_normal_(conv.weight, std=math.sqrt(1 / fan_in))
        nn.init.zeros_(conv.bias)

    def forward(self, batch):
        logits = self.model(batch["image"])

        out = {"logits": logits}
        if "target" in batch:
            out["loss"] = self.loss_fn(logits, batch["target"])
        return out

    def optimizer_groups(self, cfg) -> list[dict]:
        """Weight decay on weight matrices only: not on biases, norms, class token or position embeddings."""
        no_decay_names = {"model.class_token", "model.encoder.pos_embedding"}
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if p.requires_grad:
                (no_decay if p.ndim < 2 or name in no_decay_names else decay).append(p)
        return [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


if __name__ == "__main__":
    from configs.cfg_t1 import cfg

    images = torch.rand((2, 1, cfg.img_size, cfg.img_size))
    net = Net([{"image": images[0]}], cfg)
    print(net({"image": images})["logits"].shape)
