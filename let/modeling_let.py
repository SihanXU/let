# Copyright 2026 The LeT authors and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""LeT, the Large Embedding Transformer (*An Exploration of Large Embedding Transformers*): a single transformer whose
inputs are embeddings of any modality and which is trained only to predict the next embedding, while tokens and pixels
are produced outside the model by readouts.

Self-contained remote code (``trust_remote_code=True``); needs only ``torch`` and ``transformers>=5.3``.

* :class:`LeTConfig` -- the configuration (``model_type="let"``).
* :class:`LeT` -- the backbone: a LLaMA-style causal transformer over one merged sequence of text-token embeddings
  and image-latent patch embeddings, each through a parameter-free RMS norm. Returns the predictions of the next
  embedding (``last_hidden_state``). This is the condition encoder of the text-to-image readout as well.
* :class:`LeTForCausalLM` -- backbone + mixture head (the training loss: the mixture likelihood) + text readout
  (``generate()``) + image encoder (``caption()`` / ``encode_images()``).

Text readout over the text vocabulary: ``tied`` = ``h . normalize(E)^T``; ``tied_c`` (default) = ``tied + c[k(v)]``, the
code log-prior of each token's nearest code. Both tables are float32 buffers derived from the trained parameters
(``compute_text_readout``).

Image encoder: the RAEv2 representation encoder (frozen DINOv3 ViT-L/16; the patch tokens of layers 11, 13, ..., 23,
each through a LayerNorm without affine parameters, averaged, plus the mean patch token of layer 23, then normalised
with RAEv2's per-position statistics). 256 x 256 images become 1024 x 16 x 16 latents, embedded one token per position.
"""

import inspect
import io
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.configuration_utils import PreTrainedConfig
from transformers.generation import GenerationMixin
from transformers.integrations import use_kernel_forward_from_hub, use_kernel_func_from_hub, use_kernelized_func
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, RopeParameters, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import ModelOutput, TransformersKwargs, can_return_tuple, logging
from transformers.utils.generic import maybe_autocast, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs


logger = logging.get_logger(__name__)

RAEV2_LAYERS = (11, 13, 15, 17, 19, 21, 23)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LeTConfig(PreTrainedConfig):
    r"""
    Configuration of [`LeT`] / [`LeTForCausalLM`]. The backbone fields are those of LLaMA; the rest:

    Args:
        image_num_channels (`int`, *optional*): channels of the image latents (1024 for RAEv2 DINOv3-L).
        image_patch_size (`int`, *optional*): latent patch size of the image embedding (1: one token per position).
        boi_token_id / eoi_token_id (`int`, *optional*): begin / end of image markers (rows of the embedding table
            after the text vocabulary).
        image_embed_use_mlp / image_embed_bottleneck_ratio: image embedding layout (linear patch embedding when False).
        num_codes / kappa / loss_chunk_size / gate_stopgrad: the mixture head (K codes, concentration, rows per
            chunk of the [N, K] loss, stop-gradient of the codes in the mixture weights).
        embed_output_norm (`bool`): parameter-free RMS norm at the output of every encoder (text and image).
        num_text_tokens (`int`): size of the text vocabulary (the readout's output size; 32000 for Llama-2).
        text_readout (`str`): ``"tied_c"`` (default) or ``"tied"``.
        image_encoder (`dict`, *optional*): `DINOv3ViTConfig` fields of the image encoder; None: text-only model.
        image_encoder_layers (`list[int]`): encoder blocks whose patch tokens make the latent.
        image_size (`int`): image side the encoder runs at (images are resized and centre cropped to it).
        caption_noise (`float`): noise level of the noisy image block in the captioning layout.
        diffusion_noise_shift (`float`): time shift of the noisy image blocks in training (informational).
    """

    model_type = "let"
    keys_to_ignore_at_inference = ["past_key_values"]
    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }

    def __init__(
        self,
        vocab_size: int | None = 32002,
        hidden_size: int | None = 1024,
        intermediate_size: int | None = 2816,
        num_hidden_layers: int | None = 24,
        num_attention_heads: int | None = 16,
        num_key_value_heads: int | None = None,
        hidden_act: str | None = "silu",
        max_position_embeddings: int | None = 4096,
        initializer_range: float | None = 0.02,
        rms_norm_eps: int | None = 1e-6,
        use_cache: bool | None = True,
        pad_token_id: int | None = None,
        bos_token_id: int | None = 1,
        eos_token_id: int | None = 2,
        pretraining_tp: int | None = 1,
        tie_word_embeddings: bool | None = False,
        rope_parameters: RopeParameters | dict[str, RopeParameters] | None = None,
        attention_bias: bool | None = False,
        attention_dropout: float | None = 0.0,
        mlp_bias: bool | None = False,
        head_dim: int | None = None,
        image_num_channels: int | None = None,
        image_patch_size: int | None = None,
        image_token_id: int | None = None,
        boi_token_id: int | None = None,
        eoi_token_id: int | None = None,
        image_embed_use_mlp: bool = False,
        image_embed_bottleneck_ratio: int = 4,
        num_codes: int | None = None,
        kappa: float | None = None,
        loss_chunk_size: int = 1024,
        gate_stopgrad: bool = True,
        embed_output_norm: bool = False,
        num_text_tokens: int = 32000,
        text_readout: str = "tied_c",
        image_encoder: dict | None = None,
        image_encoder_layers: list[int] | tuple[int, ...] = RAEV2_LAYERS,
        image_size: int = 256,
        caption_noise: float = 0.95,
        diffusion_noise_shift: float | None = None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.pretraining_tp = pretraining_tp
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.mlp_bias = mlp_bias
        self.head_dim = head_dim if head_dim is not None else self.hidden_size // self.num_attention_heads
        self.rope_parameters = rope_parameters
        self.tie_word_embeddings = tie_word_embeddings
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.image_num_channels = image_num_channels
        self.image_patch_size = image_patch_size
        self.image_token_id = image_token_id
        self.boi_token_id = boi_token_id
        self.eoi_token_id = eoi_token_id
        self.image_embed_use_mlp = image_embed_use_mlp
        self.image_embed_bottleneck_ratio = image_embed_bottleneck_ratio
        self.num_codes = num_codes
        self.kappa = kappa
        self.loss_chunk_size = loss_chunk_size
        self.gate_stopgrad = gate_stopgrad
        self.embed_output_norm = embed_output_norm
        if text_readout not in ("tied", "tied_c"):
            raise ValueError(f"text_readout must be 'tied' or 'tied_c', got {text_readout!r}")
        self.num_text_tokens = num_text_tokens
        self.text_readout = text_readout
        self.image_encoder = image_encoder
        self.image_encoder_layers = list(image_encoder_layers)
        self.image_size = image_size
        self.caption_noise = caption_noise
        self.diffusion_noise_shift = diffusion_noise_shift
        super().__init__(**kwargs)


def _normalize_position_ids(
    position_ids: torch.LongTensor | None,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.LongTensor | None:
    if position_ids is None:
        return None

    if position_ids.dim() == 1:
        position_ids = position_ids.unsqueeze(0)
    elif position_ids.dim() >= 2:
        position_ids = position_ids.reshape(position_ids.shape[0], -1)

    if position_ids.dim() != 2:
        raise ValueError("position_ids must be normalizable to shape [batch_size, seq_len]")

    if position_ids.shape[1] != seq_len:
        raise ValueError("position_ids length does not match sequence length")

    if position_ids.shape[0] == 1 and batch_size > 1:
        position_ids = position_ids.expand(batch_size, -1)

    if position_ids.shape[0] != batch_size:
        raise ValueError("position_ids batch size does not match embeddings batch size")

    return position_ids.to(device=device, dtype=torch.long)


def _normalize_cache_position(
    cache_position: torch.LongTensor | None,
    seq_len: int,
    device: torch.device,
) -> torch.LongTensor | None:
    if cache_position is None:
        return None

    if cache_position.dim() == 2:
        if cache_position.shape[0] != 1:
            raise ValueError("cache_position must have shape [seq_len] or [1, seq_len]")
        cache_position = cache_position.squeeze(0)

    if cache_position.dim() != 1:
        raise ValueError("cache_position must have shape [seq_len] or [1, seq_len]")

    if cache_position.shape[0] != seq_len:
        raise ValueError("cache_position length does not match sequence length")

    return cache_position.to(device=device, dtype=torch.long)


def merge_embeddings_by_position(
    embeddings_and_positions: list[tuple[torch.Tensor, torch.LongTensor]],
) -> tuple[torch.Tensor, torch.LongTensor]:
    if len(embeddings_and_positions) == 0:
        raise ValueError("No embeddings to merge")
    if len(embeddings_and_positions) == 1:
        # One source: nothing to interleave. Keep its order (left-padded batches repeat the pad positions); contiguous,
        # like the gathered output below (image patch embeddings come out of the conv transposed).
        embeds, pos_ids = embeddings_and_positions[0]
        return embeds.contiguous(), pos_ids

    embeddings = [item[0] for item in embeddings_and_positions]
    position_ids = [item[1] for item in embeddings_and_positions]

    batch_size = embeddings[0].shape[0]
    hidden_size = embeddings[0].shape[-1]

    for embeds, pos_ids in zip(embeddings, position_ids):
        if embeds.dim() != 3:
            raise ValueError("Each embeddings tensor must have shape [batch_size, seq_len, hidden_size]")
        if pos_ids.dim() != 2:
            raise ValueError("Each position_ids tensor must have shape [batch_size, seq_len]")
        if embeds.shape[0] != batch_size:
            raise ValueError("Embedding source batch sizes do not match")
        if embeds.shape[-1] != hidden_size:
            raise ValueError("Embedding source hidden sizes do not match")
        if pos_ids.shape[0] != batch_size:
            raise ValueError("Position id batch sizes do not match")
        if pos_ids.shape[1] != embeds.shape[1]:
            raise ValueError("Position id lengths do not match embedding lengths")

    merged_embeds = torch.cat(embeddings, dim=1)
    merged_pos_ids = torch.cat(position_ids, dim=1)

    sorted_pos_ids, sort_idx = torch.sort(merged_pos_ids, dim=1)

    if sorted_pos_ids.shape[1] > 1:
        has_duplicates = (sorted_pos_ids[:, 1:] == sorted_pos_ids[:, :-1]).any()
        if has_duplicates:
            raise ValueError("Duplicate position ids found across embedding sources")

    gather_idx = sort_idx.unsqueeze(-1).expand(-1, -1, hidden_size)
    merged_embeds = torch.gather(merged_embeds, dim=1, index=gather_idx)

    return merged_embeds, sorted_pos_ids


_CREATE_CAUSAL_MASK_PARAMS = set(inspect.signature(create_causal_mask).parameters)


def _build_causal_float_mask(
    batch_size: int,
    cache_position: torch.Tensor,
    kv_length: int,
    padding_bool: torch.Tensor | None,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """
    Eager-style additive mask ``[B, 1, q_len, kv_length]`` (0 = attend, finfo.min = masked): query ``i`` sits at
    absolute position ``cache_position[i]`` and may attend to kv index ``j`` iff ``j <= cache_position[i]`` and
    ``padding_bool[b, j]``.
    """
    kv_idx = torch.arange(kv_length, device=device)
    allowed = kv_idx[None, :] <= cache_position.to(device)[:, None]  # [q, kv]
    allowed = allowed[None, None].expand(batch_size, 1, -1, -1)
    if padding_bool is not None:
        allowed = allowed & padding_bool.to(device)[:, None, None, :]
    zero = torch.zeros((), dtype=dtype, device=device)
    neg = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.where(allowed, zero, neg)


def merge_causal_attention_with_flex(
    causal_float: torch.Tensor,
    flex: torch.Tensor,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Combine a standard eager-style causal mask (0 = attend, finfo.min = mask) with a flex ``attention_mask`` slice.

    ``flex`` may be:
    - Boolean ``[L, L]`` or ``[B, 1, L, L]``: OR with causal allow (True forces an edge even if causal masked it).
    - Float ``[L, L]`` or ``[B, 1, L, L]``: added to ``causal_float`` (broadcast to batch/heads).

    ``dtype`` controls the output float dtype (defaults to ``causal_float``'s
    dtype if already float, else ``float32``). Pass ``dtype=query.dtype`` when
    the result will feed SDPA — torch's SDPA requires the bias dtype to match
    the query dtype.
    """
    if flex.dim() == 2:
        flex = flex.unsqueeze(0).unsqueeze(0).expand(causal_float.shape[0], 1, flex.shape[0], flex.shape[1])
    elif flex.dim() == 4:
        if flex.shape[0] == 1 and causal_float.shape[0] != 1:
            flex = flex.expand(causal_float.shape[0], -1, -1, -1)
    else:
        raise ValueError(
            "flex attention_mask must be [L, L] or [B, 1, L, L]; "
            f"got shape {tuple(flex.shape)} vs causal {tuple(causal_float.shape)}"
        )

    flex = flex.to(device=causal_float.device)
    if flex.shape != causal_float.shape:
        raise ValueError(
            f"flex attention_mask broadcast shape {tuple(flex.shape)} != causal {tuple(causal_float.shape)}"
        )

    target_dtype = dtype if dtype is not None else (
        causal_float.dtype if causal_float.dtype.is_floating_point else torch.float32
    )

    if causal_float.dtype == torch.bool:
        # SDPA / FA backends return a bool mask (True = attend); promote to the
        # query dtype so SDPA accepts it as a bias.
        causal_float = torch.where(
            causal_float,
            torch.zeros((), device=causal_float.device, dtype=target_dtype),
            torch.full((), torch.finfo(target_dtype).min, device=causal_float.device, dtype=target_dtype),
        )
    elif causal_float.dtype != target_dtype:
        causal_float = causal_float.to(target_dtype)

    if flex.dtype == torch.bool:
        causal_ok = causal_float == 0
        out_ok = causal_ok | flex
        return torch.where(out_ok, torch.zeros_like(causal_float), torch.full_like(causal_float, torch.finfo(causal_float.dtype).min))

    flex_f = flex.to(dtype=causal_float.dtype)
    return causal_float + flex_f


@use_kernel_forward_from_hub("RMSNorm")
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class LlamaRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: LeTConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(
        config: LeTConfig | None = None,
        device: Optional["torch.device"] = None,
        seq_len: int | None = None,
    ) -> tuple["torch.Tensor", float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
            device (`torch.device`):
                The device to use for initialization of the inverse frequencies.
            seq_len (`int`, *optional*):
                The current sequence length. Unused for this type of RoPE.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

        attention_factor = 1.0  # Unused in this type of RoPE

        # Compute the inverse frequencies
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, attention_factor

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@use_kernel_func_from_hub("rotary_pos_emb")
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


@use_kernelized_func(apply_rotary_pos_emb)
class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LeTConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class LlamaDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LeTConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = LlamaAttention(config=config, layer_idx=layer_idx)

        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


# ---------------------------------------------------------------------------
# Image patch embedding
# ---------------------------------------------------------------------------


class LeTPatchEmbed(nn.Module):
    """Image patch embedding: a Conv2d with kernel = stride = ``patch_size`` (linear; the released checkpoints use
    patch size 1), or with ``use_mlp`` a Conv2d down-projection followed by LayerNorm, GELU and a Linear up-projection.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        patch_size: int,
        bottleneck_ratio: int = 4,
        use_mlp: bool = False,
    ) -> None:
        super().__init__()
        if use_mlp:
            # Bottleneck sized by the conv INPUT dim (in_channels * patch^2),
            # NOT hidden: e.g. 16ch * 4*4 = 256 -> 256//4 = 64 -> 768 hidden.
            # The conv is the down-projection; the Linear is the up-projection.
            input_dim = in_channels * patch_size * patch_size
            bottleneck = max(input_dim // bottleneck_ratio, 1)
            self.conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=bottleneck,
                kernel_size=patch_size,
                stride=patch_size,
                bias=False,
            )
            self.proj = nn.Sequential(
                nn.LayerNorm(bottleneck),
                nn.GELU(),
                nn.Linear(bottleneck, hidden_size),
            )
        else:
            self.conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=hidden_size,
                kernel_size=patch_size,
                stride=patch_size,
                bias=False,
            )
            self.proj = nn.Identity()

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """``[B, C, H, W]`` or ``[B, num_images, C, H, W]`` → ``[B, N, D]``."""
        if pixel_values.dim() == 5:
            B, num_images, C, H, W = pixel_values.shape
            pixel_values = pixel_values.reshape(B * num_images, C, H, W)
            was_5d = True
        elif pixel_values.dim() == 4:
            B, num_images, was_5d = pixel_values.shape[0], 1, False
        else:
            raise ValueError(
                "pixel_values must have shape [B, C, H, W] or [B, num_images, C, H, W]"
            )
        x = self.conv(pixel_values)            # [B*ni, hidden, H', W']
        x = x.flatten(2).transpose(1, 2)        # [B*ni, N, hidden]
        x = self.proj(x)                        # [B*ni, N, hidden]
        if was_5d:
            x = x.reshape(B, num_images * x.shape[1], x.shape[2])
        return x

class LeTPreTrainedModel(PreTrainedModel):
    config_class = LeTConfig
    config: LeTConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlamaDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": LlamaDecoderLayer,
        "attentions": LlamaAttention,
    }

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, MixtureHead):
            module.reset_parameters()


class LeT(LeTPreTrainedModel):
    """The LeT backbone (see the module docstring)."""

    # The heads and the image encoder of LeTForCausalLM checkpoints are not part of the backbone.
    _keys_to_ignore_on_load_unexpected = [r"^mixture_head\.", r"^text_readout\.", r"^image_encoder\."]

    def __init__(self, config: LeTConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        # Text-only configs (image_num_channels = None) have no image encoder.
        self.embed_patches = (
            LeTPatchEmbed(
                in_channels=config.image_num_channels,
                hidden_size=config.hidden_size,
                patch_size=config.image_patch_size,
                bottleneck_ratio=getattr(config, "image_embed_bottleneck_ratio", 4),
                use_mlp=getattr(config, "image_embed_use_mlp", False),
            )
            if config.image_num_channels is not None
            else None
        )
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    def embed_text(self, input_ids: torch.LongTensor) -> torch.FloatTensor:
        """Token embeddings, ending in the encoder output norm when ``config.embed_output_norm`` is set."""
        embeds = self.embed_tokens(input_ids)
        if getattr(self.config, "embed_output_norm", False):
            embeds = embed_output_norm(embeds)
        return embeds

    def _embed_pixel_values(self, pixel_values: torch.FloatTensor) -> torch.FloatTensor:
        """LeTPatchEmbed (Conv + flatten + bottleneck MLP), ending in the encoder output norm when
        ``config.embed_output_norm`` is set."""
        if self.embed_patches is None:
            raise ValueError("This model has no image encoder (config.image_num_channels is None).")
        embeds = self.embed_patches(pixel_values)
        if getattr(self.config, "embed_output_norm", False):
            embeds = embed_output_norm(embeds)
        return embeds

    def prepare_merged_inputs_embeds(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        pixel_position_ids: torch.LongTensor | None = None,
        embed_positions_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.LongTensor]:
        """
        Merge token / patch / extra embeddings by position (same logic as the start of ``forward``).

        Returns merged ``inputs_embeds`` and ``position_ids`` ready for the transformer stack. Callers can
        inspect or modify these tensors before ``forward`` when using ``inputs_embeds=...`` and
        ``embed_positions_ids=position_ids``.
        """
        num_sources = sum(x is not None for x in (input_ids, pixel_values, inputs_embeds))
        if num_sources == 0:
            raise ValueError("At least one of input_ids, pixel_values, or inputs_embeds must be provided")

        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        embedding_sources: list[tuple[torch.Tensor, torch.LongTensor]] = []

        if input_ids is not None:
            text_embeds = self.embed_text(input_ids)
            text_position_ids = _normalize_position_ids(
                position_ids,
                batch_size=text_embeds.shape[0],
                seq_len=text_embeds.shape[1],
                device=text_embeds.device,
            )
            if text_position_ids is None:
                if num_sources != 1:
                    raise ValueError("position_ids must be provided when mixing input_ids with other sources")
                source_cache_position = _normalize_cache_position(
                    cache_position,
                    seq_len=text_embeds.shape[1],
                    device=text_embeds.device,
                )
                if source_cache_position is None:
                    source_cache_position = (
                        torch.arange(text_embeds.shape[1], device=text_embeds.device, dtype=torch.long)
                        + past_seen_tokens
                    )
                text_position_ids = source_cache_position.unsqueeze(0).expand(text_embeds.shape[0], -1)

            embedding_sources.append((text_embeds, text_position_ids))

        if pixel_values is not None:
            pixel_embeds = self._embed_pixel_values(pixel_values)
            pixel_pos_ids = _normalize_position_ids(
                pixel_position_ids,
                batch_size=pixel_embeds.shape[0],
                seq_len=pixel_embeds.shape[1],
                device=pixel_embeds.device,
            )
            if pixel_pos_ids is None:
                if num_sources != 1:
                    raise ValueError("pixel_position_ids must be provided when mixing pixel_values with other sources")
                source_cache_position = _normalize_cache_position(
                    cache_position,
                    seq_len=pixel_embeds.shape[1],
                    device=pixel_embeds.device,
                )
                if source_cache_position is None:
                    source_cache_position = (
                        torch.arange(pixel_embeds.shape[1], device=pixel_embeds.device, dtype=torch.long)
                        + past_seen_tokens
                    )
                pixel_pos_ids = source_cache_position.unsqueeze(0).expand(pixel_embeds.shape[0], -1)

            embedding_sources.append((pixel_embeds, pixel_pos_ids))

        if inputs_embeds is not None:
            extra_pos_ids = _normalize_position_ids(
                embed_positions_ids,
                batch_size=inputs_embeds.shape[0],
                seq_len=inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
            if extra_pos_ids is None:
                if num_sources != 1:
                    raise ValueError("embed_positions_ids must be provided when mixing inputs_embeds with other sources")
                source_cache_position = _normalize_cache_position(
                    cache_position,
                    seq_len=inputs_embeds.shape[1],
                    device=inputs_embeds.device,
                )
                if source_cache_position is None:
                    source_cache_position = (
                        torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device, dtype=torch.long)
                        + past_seen_tokens
                    )
                extra_pos_ids = source_cache_position.unsqueeze(0).expand(inputs_embeds.shape[0], -1)

            embedding_sources.append((inputs_embeds, extra_pos_ids))

        return merge_embeddings_by_position(embedding_sources)

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        pixel_position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        embed_positions_ids: torch.LongTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        padding_attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        inputs_embeds, position_ids = self.prepare_merged_inputs_embeds(
            input_ids=input_ids,
            pixel_values=pixel_values,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            pixel_position_ids=pixel_position_ids,
            embed_positions_ids=embed_positions_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
        )

        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0

        cache_position = _normalize_cache_position(
            cache_position,
            seq_len=inputs_embeds.shape[1],
            device=inputs_embeds.device,
        )
        if cache_position is None:
            cache_position = (
                torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device, dtype=torch.long)
                + past_seen_tokens
            )

        seq_len = inputs_embeds.shape[1]
        batch_size = inputs_embeds.shape[0]
        device = inputs_embeds.device

        # Total KV length including any cached tokens. When no cache, kv_length == seq_len.
        kv_length = past_seen_tokens + seq_len

        flex_tensor: torch.Tensor | None = None
        padding_2d: torch.Tensor

        # transformers' `prepare_padding_mask` expects the 2D padding mask to cover the **full**
        # KV sequence, i.e. shape [batch, kv_length] = [batch, past_seen_tokens + seq_len]. If a
        # shorter [batch, seq_len] mask is passed it gets RIGHT-padded with zeros, which silently
        # marks the trailing `past_seen_tokens` KV positions as padding and drops them from
        # attention. We therefore always materialize `padding_2d` of length `kv_length`, prepending
        # all-1s for the cached positions when the caller passes a query-only mask.
        if attention_mask is None:
            padding_2d = torch.ones(batch_size, kv_length, device=device, dtype=torch.long)
        else:
            am = attention_mask.to(device=device)
            if am.dim() == 1:
                am = am.unsqueeze(0)
            if am.dim() == 2:
                if am.shape[0] == 1 and batch_size > 1 and am.shape[1] in (seq_len, kv_length):
                    am = am.expand(batch_size, -1)
                if am.shape[0] == batch_size and am.shape[1] == kv_length:
                    # Full padding mask covering cached + new tokens (transformers convention).
                    padding_2d = am
                elif am.shape[0] == batch_size and am.shape[1] == seq_len:
                    # Query-only padding mask: extend to kv_length by treating cached positions as
                    # valid. When past_seen_tokens == 0 this is a no-op (seq_len == kv_length).
                    if past_seen_tokens > 0:
                        padding_2d = torch.cat(
                            [
                                torch.ones(batch_size, past_seen_tokens, device=device, dtype=am.dtype),
                                am,
                            ],
                            dim=1,
                        )
                    else:
                        padding_2d = am
                elif am.shape[0] == am.shape[1] == seq_len:
                    if past_seen_tokens > 0:
                        raise ValueError(
                            "Square 2D flex attention_mask [seq, seq] is only supported for full-sequence "
                            "forward without key/value cache. Use 4D [batch, 1, q_len, past_len+q_len] "
                            "when a KV cache is present."
                        )
                    flex_tensor = am
                    padding_2d = torch.ones(batch_size, kv_length, device=device, dtype=torch.long)
                else:
                    raise ValueError(
                        "2D attention_mask must be [batch, kv_length] padding (transformers convention), "
                        "[batch, seq_len] query-only padding, or square [seq, seq] flex (no cache); "
                        f"got {tuple(am.shape)} for batch={batch_size}, seq_len={seq_len}, kv_length={kv_length}. "
                        "When batch==seq, square masks are treated as padding — use 4D [batch, 1, q, kv] for flex."
                    )
            elif am.dim() == 4:
                if am.shape[2] != seq_len or am.shape[3] != kv_length:
                    raise ValueError(
                        f"4D flex attention_mask must end with [q_len, kv_len]=[{seq_len}, {kv_length}], "
                        f"got {tuple(am.shape)}"
                    )
                if am.shape[1] != 1:
                    raise ValueError(
                        f"4D flex attention_mask must be [batch, 1, q_len, kv_len]; got {tuple(am.shape)}"
                    )
                if am.shape[0] == 1 and batch_size > 1:
                    am = am.expand(batch_size, 1, seq_len, kv_length)
                elif am.shape[0] != batch_size:
                    raise ValueError(
                        f"4D flex attention_mask batch {am.shape[0]} != inputs batch {batch_size}"
                    )
                flex_tensor = am
                padding_2d = torch.ones(batch_size, kv_length, device=device, dtype=torch.long)
            else:
                raise ValueError(
                    "attention_mask must be None, 2D [batch, seq] or [seq, seq], or 4D [batch, 1, q_len, kv_len]; "
                    f"got dim={am.dim()} shape={tuple(am.shape)}"
                )

        # Optional pad-only mask combined with a 4D bidir-add flex. Without this, ``flex_tensor`` could only ADD attention
        # via bool OR, so pad columns would silently leak in through the underlying
        # causal/eager mask.
        if padding_attention_mask is not None:
            pad_am = padding_attention_mask.to(device=device)
            if pad_am.dim() == 1:
                pad_am = pad_am.unsqueeze(0)
            if pad_am.dim() != 2:
                raise ValueError(
                    f"padding_attention_mask must be 1D/2D; got dim={pad_am.dim()} shape={tuple(pad_am.shape)}"
                )
            if pad_am.shape[0] == 1 and batch_size > 1:
                pad_am = pad_am.expand(batch_size, -1)
            if pad_am.shape != (batch_size, kv_length):
                raise ValueError(
                    f"padding_attention_mask shape {tuple(pad_am.shape)} != "
                    f"expected ({batch_size}, {kv_length})"
                )
            padding_2d = pad_am.to(dtype=padding_2d.dtype)

        if flex_tensor is not None:
            # This builds a rectangular [B, 1, q_len, kv_length] causal base mask using the
            # *offset* cache_position (queries start at past_seen_tokens). When kv_length > seq_len
            # this correctly allows queries to attend to cached tokens; the flex tensor then ORs in
            # the additional allowed edges (e.g. bidirectional within a new-token sub-block).
            padding_bool = padding_2d if padding_2d.dtype == torch.bool else padding_2d.bool()
            causal_float = _build_causal_float_mask(
                batch_size=batch_size,
                cache_position=cache_position,
                kv_length=kv_length,
                padding_bool=padding_bool,
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )
            causal_mask = merge_causal_attention_with_flex(
                causal_float, flex_tensor, dtype=inputs_embeds.dtype
            )
        else:
            mask_kwargs = dict(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=padding_2d,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
            # `cache_position` was dropped from create_causal_mask() in newer transformers releases.
            causal_mask = create_causal_mask(**{k: v for k, v in mask_kwargs.items() if k in _CREATE_CAUSAL_MASK_PARAMS})

        hidden_states = inputs_embeds
        all_hidden_states = (hidden_states,) if output_hidden_states else None

        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
        )


# ---------------------------------------------------------------------------
# Mixture head (the training loss; holds the code log-prior used by the text readout)
# ---------------------------------------------------------------------------


@dataclass
class LeTEmbeddingPredictionOutput(ModelOutput):
    """Output of [`LeTForCausalLM.embedding_prediction_loss`]: the mean loss and the per-position losses."""

    loss: torch.FloatTensor | None = None
    per_position_loss: torch.FloatTensor | None = None
    last_hidden_state: torch.FloatTensor | None = None


def embed_output_norm(x: torch.Tensor) -> torch.Tensor:
    """Parameter-free RMS norm at the output of every encoder: unit RMS exactly (mean square floored at 1e-12)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True).clamp_min(1e-12))).to(x.dtype)


class MixtureHead(nn.Module):
    """The mixture likelihood of the next embedding's direction: K unit codes ``mu_k`` shared by every modality, a
    weight ``q_k(h)`` per code, and a von Mises-Fisher component of concentration ``kappa`` around each code. For a
    position with backbone output ``h`` and next embedding ``e``:

        mu   = normalize(code_vectors @ code_mixer)          # [K, D] unit codes shared by every modality
        q    = softmax(code_bias + sg(mu) @ h)               # predicted distribution over codes
        fit  = kappa * (normalize(sg(e)) @ mu - 1)           # log emission of e under each code
        loss = -logsumexp(log q + fit)                       # = -log p(e | h) + const
    """

    def __init__(self, config) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        num_codes = getattr(config, "num_codes", None) or config.vocab_size
        kappa = getattr(config, "kappa", None)
        self.hidden_size = hidden_size
        self.num_codes = int(num_codes)
        self.kappa = float(kappa) if kappa is not None else 8.0 * math.sqrt(hidden_size)
        self.chunk_size = int(getattr(config, "loss_chunk_size", None) or 1024)
        self.gate_stopgrad = bool(getattr(config, "gate_stopgrad", True))
        self.init_std = float(config.initializer_range)
        self.code_vectors = nn.Parameter(torch.empty(self.num_codes, hidden_size))
        self.code_mixer = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.code_bias = nn.Parameter(torch.empty(self.num_codes))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        init.normal_(self.code_vectors, mean=0.0, std=self.init_std)
        init.normal_(self.code_mixer, mean=0.0, std=self.init_std)
        init.zeros_(self.code_bias)

    def codes(self) -> torch.Tensor:
        return F.normalize(self.code_vectors @ self.code_mixer, dim=-1)

    def _chunk_loss(self, h: torch.Tensor, e: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        gate_mu = mu.detach() if self.gate_stopgrad else mu
        logq = torch.log_softmax((h @ gate_mu.t()).float() + self.code_bias.float(), dim=-1)
        fit = self.kappa * ((e @ mu.t()).float() - 1.0)
        return -torch.logsumexp(logq + fit, dim=-1)

    def forward(self, hidden: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-position loss ``[N]`` (float32) for ``hidden`` and raw next embeddings ``target``, both ``[N, D]``."""
        if hidden.shape[0] == 0:
            return hidden.new_zeros(0, dtype=torch.float32)
        mu = self.codes()
        e = F.normalize(target.detach(), dim=-1)
        out = []
        for s in range(0, hidden.shape[0], self.chunk_size):
            hs, es = hidden[s:s + self.chunk_size], e[s:s + self.chunk_size]
            if torch.is_grad_enabled():
                out.append(checkpoint(self._chunk_loss, hs, es, mu, use_reentrant=False))
            else:
                out.append(self._chunk_loss(hs, es, mu))
        return torch.cat(out)

    @torch.no_grad()
    def nearest_codes(self, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For each target ``[N, D]``: index of its nearest code and that code's cosine (float32)."""
        with torch.autocast(device_type=target.device.type, enabled=False):
            mu = F.normalize(self.code_vectors.float() @ self.code_mixer.float(), dim=-1)
            e = F.normalize(target.float(), dim=-1)
            cos, idx = zip(*((e[s:s + self.chunk_size] @ mu.t()).max(-1) for s in range(0, e.shape[0], self.chunk_size)))
            return torch.cat(idx), torch.cat(cos)

    def extra_repr(self) -> str:
        return (f"num_codes={self.num_codes}, hidden_size={self.hidden_size}, kappa={self.kappa:.1f}, "
                f"gate_stopgrad={self.gate_stopgrad}")


# ---------------------------------------------------------------------------
# Image encoder (RAEv2 representation encoder) and image preprocessing
# ---------------------------------------------------------------------------


class LeTTextReadout(nn.Module):
    """Text readout tables over the text vocabulary, float32: unit embedding rows and the code log-prior."""

    def __init__(self, config) -> None:
        super().__init__()
        self.register_buffer("weight", torch.zeros(config.num_text_tokens, config.hidden_size), persistent=True)
        self.register_buffer("bias", torch.zeros(config.num_text_tokens), persistent=True)


class DINOv3RopeWithPeriods(nn.Module):
    """DINOv3's RoPE as in its reference code, ``angles = 2 pi coords / periods`` on patch centres in [-1, 1], with the
    ``periods`` of the released checkpoint (stored at bfloat16 precision; RAEv2, and so LeT's training latents, use
    these values). Replaces transformers' ``DINOv3ViTRopePositionEmbedding``, which recomputes the periods exactly."""

    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        d = config.hidden_size // config.num_attention_heads
        periods = config.rope_theta ** (2 * torch.arange(d // 4, dtype=torch.float32) / (d // 2))
        self.register_buffer("periods", periods, persistent=True)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = pixel_values.shape[-2] // self.patch_size, pixel_values.shape[-1] // self.patch_size
        device = pixel_values.device
        with torch.autocast(device.type, enabled=False):
            coords_h = torch.arange(0.5, h, device=device, dtype=torch.float32) / h
            coords_w = torch.arange(0.5, w, device=device, dtype=torch.float32) / w
            coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1).flatten(0, 1)
            coords = 2.0 * coords - 1.0
            angles = 2 * math.pi * coords[:, :, None] / self.periods.float()[None, None, :]
            angles = angles.flatten(1, 2).tile(2)
            cos, sin = torch.cos(angles), torch.sin(angles)
        return cos.to(pixel_values.dtype), sin.to(pixel_values.dtype)


class LeTImageEncoder(nn.Module):
    """RAEv2 encoder: pixels in [-1, 1] ``[B, 3, H, W]`` -> normalised latents ``[B, C, h, w]`` (float32)."""

    def __init__(self, config) -> None:
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        enc = DINOv3ViTConfig(**config.image_encoder)
        self.dinov3 = DINOv3ViTModel(enc)
        self.dinov3.rope_embeddings = DINOv3RopeWithPeriods(enc)
        self.layers = list(config.image_encoder_layers)
        self.num_prefix_tokens = 1 + enc.num_register_tokens
        self.image_size = config.image_size
        self.latent_size = config.image_size // enc.patch_size
        shape = (1, enc.hidden_size, self.latent_size, self.latent_size)
        self.register_buffer("latent_mean", torch.zeros(shape), persistent=True)
        self.register_buffer("latent_var", torch.ones(shape), persistent=True)
        self.eps = 1e-5
        self.ln_eps = enc.layer_norm_eps

    @torch.no_grad()
    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        with torch.autocast(pixels.device.type, enabled=False):
            x = (pixels.float() + 1.0) / 2.0
            if x.shape[-2:] != (self.image_size, self.image_size):
                x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bicubic", align_corners=False)
            mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
            x = (x - mean) / std
            hidden = self.dinov3(pixel_values=x.to(self.latent_mean.dtype), output_hidden_states=True).hidden_states
            feats = [F.layer_norm(hidden[i + 1][:, self.num_prefix_tokens:].float(), (hidden[0].shape[-1],),
                                  eps=self.ln_eps) for i in self.layers]
            z = torch.stack(feats, 0).mean(0) + feats[-1].mean(1, keepdim=True)   # [B, N, C]
            b, n, c = z.shape
            z = z.transpose(1, 2).reshape(b, c, self.latent_size, self.latent_size)
            return (z - self.latent_mean.float()) / torch.sqrt(self.latent_var.float() + self.eps)


def load_image(image, size: int = 256) -> torch.Tensor:
    """A path, bytes, or PIL image -> uint8 ``[3, size, size]``: resize the short side (bicubic), centre crop."""
    from PIL import Image

    if isinstance(image, (str, bytes)):
        image = Image.open(io.BytesIO(image) if isinstance(image, bytes) else image)
        image.draft("RGB", (size, size))           # JPEG: decode at the smallest scale that still covers the size
    img = image.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
    left, top = (img.width - size) // 2, (img.height - size) // 2
    img = img.crop((left, top, left + size, top + size))
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)


def image_block_mask(total_len: int, starts: torch.Tensor, num_patches: int, n_blocks: int = 2) -> torch.Tensor:
    """[B, 1, L, L] bool: True inside each of the ``n_blocks`` consecutive image blocks of each sample (the first
    starts at ``starts``); OR-ed onto the causal mask, so attention is bidirectional within a block."""
    rel = torch.arange(total_len, device=starts.device).unsqueeze(0) - starts.unsqueeze(1)
    block = torch.where((rel >= 0) & (rel < n_blocks * num_patches), rel // num_patches, torch.full_like(rel, -1))
    return ((block.unsqueeze(2) == block.unsqueeze(1)) & (block.unsqueeze(2) >= 0)).unsqueeze(1)


# ---------------------------------------------------------------------------
# Backbone + heads
# ---------------------------------------------------------------------------


def _register_legacy_key_mapping() -> None:
    """Checkpoints written before the rename store the mixture head as ``asc_head.*``; map them on load."""
    try:
        from transformers.conversion_mapping import register_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightRenaming
    except ImportError:
        return
    try:
        register_checkpoint_conversion_mapping(
            "let", [WeightRenaming(source_patterns=r"^asc_head\.", target_patterns="mixture_head.")])
    except ValueError:      # already registered (the module was imported twice)
        pass


_register_legacy_key_mapping()


class LeTForCausalLM(LeTPreTrainedModel, GenerationMixin):
    """LeT backbone with its mixture head, the text readout and the image encoder.

    * ``forward`` / ``generate``: text logits over the text vocabulary (``config.text_readout``).
    * ``caption(images, tokenizer)``: greedy captions in the image-first training layout.
    * ``encode_images(pixels)`` / ``embed_images(latents)``: image latents and their input embeddings.
    * ``embedding_prediction_loss(...)``: the training objective on a merged sequence.
    """

    # float32 under any dtype (fp16 / bf16): the readout tables and the frozen image encoder.
    _keep_in_fp32_modules_strict = ["text_readout", "image_encoder"]

    def __init__(self, config: LeTConfig):
        super().__init__(config)
        self.model = LeT(config)
        self.mixture_head = MixtureHead(config)
        self.text_readout = LeTTextReadout(config)
        self.image_encoder = LeTImageEncoder(config) if config.image_encoder is not None else None
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    @torch.no_grad()
    def compute_text_readout(self) -> None:
        """Fill the readout tables from the trained parameters (float32): ``normalize(E_v)`` and ``c[k(v)]``, the
        code log-prior of each token's nearest code, for the text tokens ``v < num_text_tokens``."""
        n = self.config.num_text_tokens
        e = self.model.embed_tokens.weight.float()
        nearest, _ = self.mixture_head.nearest_codes(e)
        self.text_readout.weight.copy_(F.normalize(e, dim=-1)[:n])
        self.text_readout.bias.copy_(self.mixture_head.code_bias.float()[nearest][:n])

    def text_logits(self, hidden_states: torch.Tensor, readout: str | None = None) -> torch.Tensor:
        """Float32 logits ``h . normalize(E)^T (+ c[k(v)] for tied_c)`` over the text vocabulary."""
        readout = readout or self.config.text_readout
        with torch.autocast(hidden_states.device.type, enabled=False):
            logits = hidden_states.float() @ self.text_readout.weight.float().t()
            if readout == "tied_c":
                logits = logits + self.text_readout.bias.float()
            elif readout != "tied":
                raise ValueError(f"readout must be 'tied' or 'tied_c', got {readout!r}")
        return logits

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.text_logits(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.num_text_tokens, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def embedding_prediction_loss(self, target_embeds: torch.Tensor, target_mask: torch.Tensor | None = None,
                            **model_kwargs) -> LeTEmbeddingPredictionOutput:
        """The training objective: run the backbone on ``model_kwargs`` (e.g. ``inputs_embeds``) and score every
        supervised position's next embedding ``target_embeds`` ``[B, T, D]`` with the mixture head."""
        hidden_states = self.model(**model_kwargs).last_hidden_state
        if target_mask is None:
            hidden, target = hidden_states.flatten(0, -2), target_embeds.flatten(0, -2)
        else:
            mask = target_mask.to(device=hidden_states.device, dtype=torch.bool)
            hidden, target = hidden_states[mask], target_embeds[mask]
        per_position = self.mixture_head(hidden, target)
        return LeTEmbeddingPredictionOutput(loss=per_position.mean(), per_position_loss=per_position,
                                          last_hidden_state=hidden_states)

    # ------------------------------------------------------------------ images

    def _require_image_encoder(self):
        if self.image_encoder is None:
            raise ValueError("This checkpoint has no image encoder (config.image_encoder is None).")

    @torch.no_grad()
    def encode_images(self, pixels: torch.Tensor) -> torch.Tensor:
        """uint8 ``[B, 3, H, W]`` (or float in [-1, 1]) -> RAEv2 latents ``[B, 1024, 16, 16]`` (float32)."""
        self._require_image_encoder()
        device = self.image_encoder.latent_mean.device
        x = pixels.to(device)
        x = x.float().div(127.5).sub(1.0) if x.dtype == torch.uint8 else x.float()
        return self.image_encoder(x)

    def embed_images(self, latents: torch.Tensor) -> torch.Tensor:
        """Image latents ``[B, C, h, w]`` -> input embeddings ``[B, N, D]`` (with the encoder output norm)."""
        return self.model._embed_pixel_values(latents.to(self.model.embed_tokens.weight.dtype))

    def preprocess_images(self, images) -> torch.Tensor:
        """Paths / bytes / PIL images (or a list of them), or uint8 ``[B, 3, S, S]`` -> uint8 ``[B, 3, S, S]``."""
        if isinstance(images, torch.Tensor):
            return images if images.dim() == 4 else images.unsqueeze(0)
        if not isinstance(images, (list, tuple)):
            images = [images]
        return torch.stack([load_image(im, self.config.image_size) for im in images])

    @torch.no_grad()
    def caption(
        self,
        images,
        tokenizer=None,
        max_new_tokens: int = 62,
        noise: float | None = None,
        noise_seeds: list[int] | None = None,
        generator: torch.Generator | None = None,
        readout: str | None = None,
    ):
        """Greedy captions. Each image goes in the image-first training layout
        ``[<bos>, <boi>, noisy x N, clean x N, <eoi>]`` (noisy block at ``noise``, default ``config.caption_noise``;
        attention bidirectional within each image block), then text is decoded greedily until ``</s>``.

        ``noise_seeds`` fixes the noise per image (a CPU generator seeded with each value); otherwise ``generator``
        (CPU) is used. Returns strings when ``tokenizer`` is given, else lists of token ids.
        """
        self._require_image_encoder()
        cfg = self.config
        noise = cfg.caption_noise if noise is None else noise
        base = self.model
        device = base.embed_tokens.weight.device
        dtype = base.embed_tokens.weight.dtype
        z = self.encode_images(self.preprocess_images(images)).to(device)
        b = z.shape[0]
        if noise_seeds is not None:
            eps = torch.stack([torch.randn(z.shape[1:], generator=torch.Generator().manual_seed(int(k)))
                               for k in noise_seeds])
        else:
            eps = torch.randn(z.shape, generator=generator)
        eps = eps.to(device=device, dtype=z.dtype)
        noisy = z if noise == 0 else (1 - noise) * z + noise * eps
        tok = lambda i: base.embed_text(torch.full((b, 1), i, device=device, dtype=torch.long))  # noqa: E731
        blocks = [base._embed_pixel_values(noisy.to(dtype)), base._embed_pixel_values(z.to(dtype))]
        seq = torch.cat([tok(cfg.bos_token_id), tok(cfg.boi_token_id), *blocks, tok(cfg.eoi_token_id)], dim=1)
        n_patches = blocks[0].shape[1]
        starts = torch.full((b,), 2, device=device, dtype=torch.long)
        out = torch.full((b, max_new_tokens), cfg.eos_token_id, dtype=torch.long, device=device)
        done = torch.zeros(b, dtype=torch.bool, device=device)
        for t in range(max_new_tokens):
            mask = image_block_mask(seq.shape[1], starts, n_patches, len(blocks))
            with torch.autocast(device.type, dtype=torch.bfloat16):
                h = base(inputs_embeds=seq, attention_mask=mask, use_cache=False).last_hidden_state[:, -1]
            nxt = self.text_logits(h, readout).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, cfg.eos_token_id), nxt)
            out[:, t] = nxt
            done |= nxt == cfg.eos_token_id
            if done.all():
                break
            seq = torch.cat([seq, base.embed_text(nxt[:, None])], dim=1)
        ids = []
        for row in out.tolist():
            ids.append(row[: row.index(cfg.eos_token_id)] if cfg.eos_token_id in row else row)
        if tokenizer is None:
            return ids
        return [tokenizer.decode(r, skip_special_tokens=True).strip() for r in ids]


__all__ = ["LeTConfig", "LeT", "LeTForCausalLM", "LeTPreTrainedModel", "MixtureHead", "image_block_mask", "load_image"]
