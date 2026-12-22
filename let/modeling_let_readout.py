# The generator below (DiTwDDTHead / DiTwDDTHeadIG and its layers) is vendored from RAEv2
# (github.com/nanovisionx/RAEv2, src/stage2/models/{DDT,model_utils}.py), copyright the RAEv2 authors, licensed under
# CC BY-NC 4.0 (see LICENSE_RAEv2). Changes: timm's PatchEmbed and einops' rearrange are replaced by equivalent torch
# code, the condition embedder keeps only the label / text branches. The diffusers wrapper is by the LeT authors.
"""Text-to-image readout of LeT: RAEv2's stage-2 ``DiTwDDTHeadIG`` conditioned on the frozen LeT backbone.

The backbone reads ``[<bos>, caption, <boi>, noisy latent]`` and predicts the clean patch embeddings at the noisy
positions; only those predictions (``context`` [B, 256, 1024]) condition the generator. The generator is a DiT encoder
over [image tokens; time tokens; condition tokens] with joint attention, followed by a wide DDT head on the image tokens;
both its outputs (full, and the base output after ``base_model_depth`` encoder blocks) predict the clean latent x_0.

Weights are kept in float32 whatever ``torch_dtype`` the pipeline is loaded with (as in RAEv2's stage 2); run it under
bf16 autocast.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin


# ---------------------------------------------------------------------------
# RAEv2 stage-2 layers (model_utils.py)
# ---------------------------------------------------------------------------


def rotate_half(x):
    x = x.unflatten(-1, (-1, 2))                  # '... (d r) -> ... d r', r = 2
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return x.flatten(-2)                          # '... d r -> ... (d r)'


class RoPE(nn.Module):
    def __init__(self, dim, vis_len, cond_len=0, theta=10000.,):
        super().__init__()
        # 2D RoPE for vision
        d, T = dim // 2, int(vis_len ** 0.5)
        vis_freqs = 1.0 / (theta ** (torch.arange(0, d, 2).float() / d))  # [D//4]
        vis_base_angles = torch.outer(torch.arange(T).float(), vis_freqs)  # [T, D//4]
        vis_angles = torch.cat([
            vis_base_angles[:, None].expand(-1, T, -1),
            vis_base_angles[None, :].expand(T, -1, -1)
        ], dim=-1).reshape(vis_len, d)  # [T, T, D//2] -> [L', D//2]
        # no PE for conds
        cond_angles = torch.zeros(cond_len, dim // 2)  # [cond_len, D//2]
        angles = torch.cat([vis_angles, cond_angles], dim=0).repeat_interleave(2, dim=-1)  # [L, D]
        self.register_buffer("freqs_cos", angles.cos())
        self.register_buffer("freqs_sin", angles.sin())

    def forward(self, t):
        return t * self.freqs_cos + rotate_half(t) * self.freqs_sin


class SwiGLUFFN(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features

        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(in_features, hidden_features)
        self.w3 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight


class NormAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads, self.dim, self.head_dim = num_heads, dim, dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, rope, attn_mask=None):
        B, N, _ = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = rope(q), rope(k)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.permute(0, 2, 1, 3).reshape(B, N, self.dim)
        return self.proj(out)


class GaussianFourierEmbedding(nn.Module):
    def __init__(self, hidden_size, n_tokens=4, embedding_size=256, scale=1.0):
        super().__init__()
        self.W = nn.Parameter(torch.normal(0, scale, (embedding_size,)), requires_grad=False)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_size * 2, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.learnable_tokens = nn.Parameter(torch.normal(0, 1 / hidden_size**0.5, (n_tokens, hidden_size)))

    def forward(self, t, return_base_embed=False):
        t = t[:, None] * self.W[None, :] * 2 * torch.pi
        t_embed = torch.cat([torch.sin(t), torch.cos(t)], dim=-1)
        t_embed = self.mlp(t_embed)
        if return_base_embed:
            t_embed = t_embed.unsqueeze(1)
            return t_embed, self.learnable_tokens + t_embed
        else:
            return self.learnable_tokens + t_embed.unsqueeze(1)


class ConditionEmbedder(nn.Module):
    def __init__(self, hidden_size, num_classes=1000, context_dim=768, condition_type="label", n_tokens=8):
        super().__init__()
        self.condition_type = condition_type
        self.hidden_size = hidden_size

        if condition_type == "label":
            self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
            self.learnable_tokens = nn.Parameter(torch.normal(0, 1 / hidden_size**0.5, (n_tokens, hidden_size)))
        elif condition_type == "text":
            self.norm = RMSNorm(context_dim)
            self.proj = nn.Linear(context_dim, hidden_size)
        else:
            raise ValueError(f"Unknown condition_type: {condition_type}")

    def forward(self, y) -> torch.Tensor:
        if self.condition_type == "label":
            return self.learnable_tokens + self.embedding_table(y).unsqueeze(1)
        else:
            return self.proj(self.norm(y))


class PatchEmbed(nn.Module):
    """timm's ``PatchEmbed`` as used by RAEv2 (Conv2d with kernel = stride = patch, flatten to [B, N, C], no norm)."""

    def __init__(self, img_size, patch_size, in_chans, embed_dim):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)
        self.norm = nn.Identity()

    def forward(self, x):
        return self.norm(self.proj(x).flatten(2).transpose(1, 2))


# ---------------------------------------------------------------------------
# RAEv2 stage-2 generator (DDT.py)
# ---------------------------------------------------------------------------


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class DDTEncoderBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.attn = NormAttention(hidden_size, num_heads)
        self.mlp = SwiGLUFFN(hidden_size, int(2/3 * hidden_size * mlp_ratio))

    def forward(self, x, rope, attn_mask=None):
        x = x + self.attn(self.norm1(x), rope=rope, attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class DDTDecoderBlock(DDTEncoderBlock):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__(hidden_size, num_heads, mlp_ratio)
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6*hidden_size)
        )

    def forward(self, x, c, rope, attn_mask=None):
        modulation = self.adaln_modulation(c)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=-1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=rope, attn_mask=attn_mask)
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class DDTFinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size)
        )

    def forward(self, x, c):
        if len(c.shape) < len(x.shape):
            c = c.unsqueeze(1)
        shift, scale = self.adaln_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm(x), shift, scale)
        x = self.linear(x)
        return x


class DiTwDDTHead(nn.Module):
    def __init__(
        self,
        input_size=16,
        in_channels=768,
        patch_size=[1, 1],
        hidden_size=[1152, 2048],
        depth=[28, 2],
        num_heads=[16, 16],
        mlp_ratio=4.0,
        num_classes=1000,
        condition_type="label",
        context_dim=768,
        num_t_tokens=4,
        num_c_tokens=8,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.enc_hidden_size, dec_hidden_size = hidden_size
        self.num_enc_blocks, self.num_dec_blocks = depth
        self.s_patch_size, self.x_patch_size = patch_size
        enc_num_heads, dec_num_heads = num_heads

        self.s_embedder = PatchEmbed(input_size, self.s_patch_size, in_channels, self.enc_hidden_size)
        self.x_embedder = PatchEmbed(input_size, self.x_patch_size, in_channels, dec_hidden_size)
        self.s_projector = nn.Linear(self.enc_hidden_size, dec_hidden_size) if self.enc_hidden_size != dec_hidden_size else nn.Identity()

        self.num_cond_tokens = num_t_tokens + num_c_tokens
        self.t_embedder = GaussianFourierEmbedding(self.enc_hidden_size, num_t_tokens)
        self.ctx_embedder = ConditionEmbedder(self.enc_hidden_size, num_classes, context_dim, condition_type, num_c_tokens)

        self.blocks = []
        for _ in range(self.num_enc_blocks):
            self.blocks.append(DDTEncoderBlock(self.enc_hidden_size, enc_num_heads, mlp_ratio))
        for _ in range(self.num_dec_blocks):
            self.blocks.append(DDTDecoderBlock(dec_hidden_size, dec_num_heads, mlp_ratio))
        self.blocks = nn.ModuleList(self.blocks)

        self.final_layer = DDTFinalLayer(dec_hidden_size, self.x_patch_size, in_channels)
        self.enc_rope = RoPE(self.enc_hidden_size // enc_num_heads, self.s_embedder.num_patches, self.num_cond_tokens)
        self.dec_rope = RoPE(dec_hidden_size // dec_num_heads, self.x_embedder.num_patches)

    def unpatchify(self, x, p):
        """[N, T, patch_size**2 * C] -> [N, C, H, W]"""
        h, c = int(x.shape[1] ** 0.5), self.in_channels
        x = x.reshape(x.shape[0], h, h, p, p, c).permute(0, 5, 1, 3, 2, 4).reshape(x.shape[0], c, h*p, h*p)
        return x

    def _build_sequence(self, x, t, context):
        """Returns sequence concatenated with all condition tokens, and the base timestep embedding (no learnable tokens)"""
        seq = []
        seq.append(self.s_embedder(x))
        t_emb_base, t_emb = self.t_embedder(t, return_base_embed=True)
        seq.append(t_emb)
        seq.append(self.ctx_embedder(context))
        seq = torch.cat(seq, dim=1)
        return seq, t_emb_base

    def _build_attn_mask(self, seq):
        # Create multiplicative mask template, converted to an additive mask
        attn_mask = torch.ones((seq.shape[0], seq.shape[1]), device=seq.device)
        attn_mask = (1.0 - attn_mask[:, None, None, :]) * torch.finfo(seq.dtype).min
        return attn_mask


class DiTwDDTHeadIG(DiTwDDTHead):
    def __init__(self, base_model_depth=8, **kwargs):
        super().__init__(**kwargs)
        self.base_model_depth = base_model_depth

        self.base_final_layer = DDTFinalLayer(self.enc_hidden_size, self.s_patch_size, self.in_channels)

    def forward(self, x, t, context):
        x_base = None
        seq, t_emb_base = self._build_sequence(x, t, context)
        attn_mask = self._build_attn_mask(seq)
        for i in range(self.num_enc_blocks):
            seq = self.blocks[i](seq, self.enc_rope, attn_mask)
            if (i + 1) == self.base_model_depth:
                x_base = seq[:, :self.s_embedder.num_patches, :]
        seq = self.s_projector(F.silu(t_emb_base + seq[:, :self.s_embedder.num_patches, :]))

        x = self.x_embedder(x)
        for i in range(self.num_dec_blocks):
            x = self.blocks[self.num_enc_blocks + i](x, seq, self.dec_rope)

        x = self.final_layer(x, seq)
        x = self.unpatchify(x, self.x_patch_size)

        x_base = F.silu(t_emb_base + x_base)
        x_base = self.base_final_layer(x_base, x_base)
        x_base = self.unpatchify(x_base, self.s_patch_size)
        return x, x_base


# ---------------------------------------------------------------------------
# diffusers wrapper
# ---------------------------------------------------------------------------


class LeTReadout(ModelMixin, ConfigMixin):
    """RAEv2's ``DiTwDDTHeadIG`` conditioned on ``num_c_tokens`` backbone predictions of width ``context_dim``, for
    RAEv2 DINOv3-L latents (1024 x 16 x 16): encoder 1440 wide x 28 blocks, DDT head 2048 wide x 2 blocks, 4 time
    tokens, base output after 8 blocks. ``time_shift`` is the training time shift ``s t / (1 + (s - 1) t)``."""

    @register_to_config
    def __init__(self, input_size: int = 16, in_channels: int = 1024, patch_size=(1, 1), hidden_size=(1440, 2048),
                 depth=(28, 2), num_heads=(20, 16), mlp_ratio: float = 4.0, base_model_depth: int = 8,
                 context_dim: int = 1024, num_t_tokens: int = 4, num_c_tokens: int = 256,
                 time_shift: float = 8.0) -> None:
        super().__init__()
        self.net = DiTwDDTHeadIG(
            base_model_depth=base_model_depth, input_size=input_size, in_channels=in_channels,
            patch_size=list(patch_size), hidden_size=list(hidden_size), depth=list(depth), num_heads=list(num_heads),
            mlp_ratio=mlp_ratio, condition_type="text", context_dim=context_dim, num_t_tokens=num_t_tokens,
            num_c_tokens=num_c_tokens,
        )

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        kwargs["torch_dtype"] = torch.float32       # float32 weights, as RAEv2's stage 2 (run under bf16 autocast)
        return super().from_pretrained(*args, **kwargs)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor):
        """(x_0 of the full model, x_0 of the base model), both [B, C, H, W], for x_t [B, C, H, W], t [B] and the
        condition tokens [B, num_c_tokens, context_dim]."""
        return self.net(x, t, context)
