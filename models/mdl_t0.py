# %%
import numpy as np
import torch
from torch import nn

CFG_KEYS = {
    "hidden",
    "patch_size",
    "num_channels",
    "img_width",
    "img_height",
    "num_heads",
    "depth",
    "dropout",
    "mlp_ratio",
}


class Net(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.patch_size = cfg.patch_size
        self.hidden = cfg.hidden
        self.num_channels = cfg.num_channels

        self.patch_dim = self.patch_size**2 * self.num_channels
        self.num_patches = int((cfg.img_width * cfg.img_height) / self.patch_size**2)

        self.patch_embed = nn.Linear(self.patch_dim, self.hidden)

        # randn has std 1, timm uses trunc_normal_(std=0.02)
        cls_token = torch.zeros(1, 1, self.hidden)
        pos_embeds = torch.zeros(1, self.num_patches + 1, self.hidden)

        nn.init.trunc_normal_(cls_token, std=0.02)
        nn.init.trunc_normal_(pos_embeds, std=0.02)

        self.cls = nn.Parameter(cls_token)
        self.pos_embeds = nn.Parameter(pos_embeds)

        self.encoder = nn.Sequential(
            *[
                EncoderBlock(cfg.dropout, hidden=self.hidden, num_heads=cfg.num_heads, mlp_ratio=cfg.mlp_ratio)
                for _ in range(cfg.depth)
            ]
        )
        self.norm = nn.LayerNorm(self.hidden)
        self.dropout = nn.Dropout(p=cfg.dropout)

        self.head = nn.Linear(self.hidden, len(cfg.labels))

    def generate_patches(self, batch: torch.Tensor):
        """Generate patches from the input batch. See https://arxiv.org/abs/2010.11929, section 3.1."""
        # Input image: (B, C, H, W)
        B, C, H, W = batch.shape
        P = self.patch_size
        assert H % P == 0 and W % P == 0, (H, W, P)
        H_grid = int(H / P)
        W_grid = int(W / P)

        N = int((H * W) / P**2)

        # Reshape yields: (B, C, H_grid, H_patch, W_grid, W_patch)
        patches = batch.reshape((B, C, H_grid, P, W_grid, P))
        patches = torch.permute(
            patches,
            (0, 2, 4, 1, 3, 5),  # (B, H_grid, W_grid, C, P, P)
        )
        patches = patches.reshape((B, N, self.patch_dim))  # (B, N, C*P*P)

        return patches

    def embed(self, batch):
        B, _, _, _ = batch.shape

        # Generated patches (batch, num_patches, num_elements_per_patch)
        patches: torch.Tensor = self.generate_patches(batch)
        assert patches.shape == (B, self.num_patches, self.patch_dim)

        embeddings = self.patch_embed(patches)
        assert embeddings.shape == (B, self.num_patches, self.hidden)

        # Add class token
        cls_tokens = self.cls.expand((B, 1, self.hidden))
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)
        assert embeddings.shape == (B, self.num_patches + 1, self.hidden)

        # Add positional embeddings
        out = embeddings + self.pos_embeds
        out = self.dropout(out)

        return out

    def forward(self, batch):
        B, C, H, W = batch.shape
        assert (B, C, H, W) == (B, self.num_channels, H, W), (B, C, H, W)

        out = self.embed(batch)
        assert out.shape == (B, self.num_patches + 1, self.hidden)

        # Pass through the encoder
        out = self.encoder(out)

        # Sequence representation token
        cls_out = self.norm(out[:, 0, :])

        # Apply classification head
        cls_out = self.head(cls_out)
        return cls_out


class EncoderBlock(nn.Module):
    def __init__(self, dropout, hidden, num_heads, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.attn = MHA(dim=hidden, num_heads=num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden)
        self.mlp = MLP(in_dim=hidden, hidden_dim=hidden * mlp_ratio, out_dim=hidden, dropout=dropout)

    def forward(self, x):
        # LayerNorm and MSA
        out_temp = self.norm1(x)
        out_msa = self.attn(out_temp)
        x = x + out_msa

        # LayerNorm and MLP
        out_temp = self.norm2(x)
        out_mlp = self.mlp(out_temp)
        x = x + out_mlp

        return x


class MHA(nn.Module):
    def __init__(self, dim, num_heads, dim_head=None, dropout=0.1):
        super().__init__()
        # Note: out_dim and in_dim are always equal in a ViT
        if dim_head is None:
            assert dim % num_heads == 0
            dim_head = dim // num_heads
        inner_dim = num_heads * dim_head

        self.W_k = torch.nn.Linear(dim, inner_dim)
        self.W_v = torch.nn.Linear(dim, inner_dim)
        self.W_q = torch.nn.Linear(dim, inner_dim)
        self.W_o = torch.nn.Linear(inner_dim, dim)

        self.num_heads = num_heads
        self.dim = dim
        self.inner_dim = inner_dim
        self.feats_per_head = dim_head
        self.dropout = nn.Dropout(p=dropout)

    def get_qkv(self, X):
        B, L, _ = X.shape
        assert X.shape == (B, L, self.dim)

        K = self.W_k(X)
        Q = self.W_q(X)
        V = self.W_v(X)
        assert K.shape == (B, L, self.inner_dim)

        return K, Q, V

    def self_attention(self, Q, K, V):
        B, _, L, _ = Q.shape

        scores = torch.divide((Q @ K.mT), np.sqrt(K.shape[-1]))
        assert scores.shape == (B, self.num_heads, L, L), (scores.shape, (B, self.num_heads, L, L))

        probs = torch.softmax(scores, dim=-1)

        out = probs @ V
        assert V.shape == (B, self.num_heads, L, self.feats_per_head)
        assert out.shape == (B, self.num_heads, L, self.feats_per_head)

        return out

    def split_head(self, K: torch.Tensor):
        (B, L, _) = K.shape
        assert K.shape == (B, L, self.inner_dim)

        out = K.view((B, L, self.num_heads, self.feats_per_head)).transpose(1, 2)

        assert out.shape == (B, self.num_heads, L, self.feats_per_head)
        return out

    def forward(self, batch):
        B, L, E = batch.shape
        assert (B, L, E) == (B, L, self.dim), (B, L, E, B, L, self.dim)
        K, Q, V = self.get_qkv(batch)

        # Split into multiple heads
        K = self.split_head(K)
        V = self.split_head(V)
        Q = self.split_head(Q)

        # Calculate attention scores
        attn_out = self.self_attention(Q, K, V)

        # Convert to expected output
        assert attn_out.shape == (B, self.num_heads, L, self.feats_per_head)
        attn_out = attn_out.swapaxes(1, 2)
        out = attn_out.reshape((B, L, self.inner_dim))

        # This final projection learns relationships between head ouputs
        out = self.W_o(out)
        out = self.dropout(out)
        return out


# Test code
# B, L, E = 2, 4, 32
# batch = torch.arange(B * L * E, dtype=torch.float)
# batch = batch.reshape((B, L, E))
# net = MSA(dim=E, num_heads=8)
# net.forward(batch)


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, batch):
        out = self.fc1(batch)
        out = self.gelu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.dropout(out)
        return out


# %%


if __name__ == "__main__":
    from types import SimpleNamespace

    from configs.cfg_t0 import cfg

    img = torch.arange(2 * 3 * 64 * 64, dtype=torch.float).reshape((2, 3, 64, 64))
    ViT_model = Net(
        SimpleNamespace(
            patch_size=8,
            num_channels=3,
            hidden=cfg.hidden,
            img_width=64,
            img_height=64,
            num_heads=2,
            labels=cfg.labels,
            depth=3,
            dropout=0.1,
        )
    )
    patches = ViT_model.forward(img)
    print(patches[0])
