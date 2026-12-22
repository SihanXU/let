# Copyright 2026 The LeT authors. All rights reserved.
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
"""
LeT text-to-image: a frozen LeT backbone + a diffusion readout (RAEv2's DDT generator) + the RAEv2 decoder.

    The backbone reads [<bos>, caption, <boi>, noisy latent] (bidirectional within the latent) and predicts the clean
    patch embeddings at the noisy positions; the readout denoises the latent conditioned on those predictions only.
    Transport: x_t = (1 - t) x_0 + t eps, x_0-prediction; Euler on the shifted grid s t / (1 + (s - 1) t) of
    linspace(1, 0, steps + 1); classifier-free guidance on x_0 against the empty caption [<bos>].

Usage:
    pipe = DiffusionPipeline.from_pretrained("<repo>", trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda")
    images = pipe(["a red bus on a city street"], guidance_scale=3.0, num_inference_steps=250).images
"""

import PIL.Image
import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline, ImagePipelineOutput
from diffusers.utils import logging
from diffusers.utils.torch_utils import randn_tensor

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

T_EPS = 0.05


def shift_time(t: torch.Tensor, shift: float) -> torch.Tensor:
    """RAE's time shift ``s t / (1 + (s - 1) t)`` (identity for s = 1)."""
    return shift * t / (1 + (shift - 1) * t)


def velocity(noisy_latents: torch.Tensor, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Implied velocity ``(x_t - x_0) / max(t, 0.05)``."""
    return (noisy_latents.float() - x0.float()) / t.float().clamp_min(T_EPS).view(-1, *([1] * (x0.dim() - 1)))


def _internal_guidance(full: torch.Tensor, base: torch.Tensor, ig: float, t: float, interval) -> torch.Tensor:
    if ig > 1.0 and interval[0] <= t <= interval[1]:
        return base + ig * (full - base)
    return full


@torch.no_grad()
def encode_caption(backbone, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    """Caption forward (right-padded batch, masked pads) + ``<boi>`` at RoPE position ``L_i``.
    Returns (past_key_values, L [B])."""
    device = input_ids.device
    attention_mask = attention_mask.to(device=device, dtype=torch.long)
    lengths = attention_mask.sum(-1)
    out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    b = input_ids.shape[0]
    boi = torch.full((b, 1), int(backbone.config.boi_token_id), dtype=torch.long, device=device)
    am = torch.cat([attention_mask, torch.ones(b, 1, dtype=torch.long, device=device)], dim=1)
    kv = backbone(input_ids=boi, attention_mask=am, position_ids=lengths[:, None],
                  past_key_values=out.past_key_values, use_cache=True).past_key_values
    return kv, lengths


@torch.no_grad()
def readout_features(backbone, kv, lengths: torch.Tensor, attention_mask: torch.Tensor, noisy_latents: torch.Tensor):
    """The backbone's predictions ``[B, N, D]`` at the N noisy positions (RoPE positions ``L_i + 1 ... L_i + N``,
    bidirectional within the latent, caption pads masked). The N slots are cropped off the cache afterwards."""
    device = noisy_latents.device
    past_len = kv.get_seq_length()
    patch_size = backbone.config.image_patch_size
    b, _, h, w = noisy_latents.shape
    n = (h // patch_size) * (w // patch_size)
    pixel_position_ids = lengths.to(device)[:, None] + 1 + torch.arange(n, device=device)[None]
    kv_len = past_len + n
    mask_4d = torch.zeros(b, 1, n, kv_len, dtype=torch.bool, device=device)
    mask_4d[:, :, :, past_len:past_len + n] = True
    am = attention_mask.to(device=device, dtype=torch.long)
    padding = torch.cat([am, torch.ones(b, kv_len - am.shape[1], dtype=am.dtype, device=device)], dim=1)
    out = backbone(
        pixel_values=noisy_latents.to(device=device, dtype=backbone.dtype),
        attention_mask=mask_4d,
        padding_attention_mask=padding,
        pixel_position_ids=pixel_position_ids,
        past_key_values=kv,
        use_cache=True,
    )
    # Remove the N new slots (a negative count; newer transformers no longer accept a target length here).
    kv.crop(-(kv.get_seq_length() - past_len))
    return out.last_hidden_state


class LeTT2IPipeline(DiffusionPipeline):
    r"""
    Text-to-image pipeline of LeT (256 x 256).

    Args:
        tokenizer: the Llama-2 tokenizer of the backbone.
        embed_encoder (`LeT`): the frozen backbone (custom code in `embed_encoder/`).
        transformer (`LeTReadout`): the diffusion readout (custom code in `transformer/`; float32 weights).
        vae (`RAEv2Decoder`): the RAEv2 pixel decoder (custom code in `vae/`; float32 weights).
    """

    model_cpu_offload_seq = "embed_encoder->transformer->vae"

    def __init__(self, tokenizer, embed_encoder, transformer, vae):
        super().__init__()
        self.register_modules(tokenizer=tokenizer, embed_encoder=embed_encoder, transformer=transformer, vae=vae)

    # ------------------------------------------------------------------ backbone conditioning
    def encode_caption(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return encode_caption(self.embed_encoder, input_ids.to(self._execution_device), attention_mask)

    def readout_features(self, kv, lengths: torch.Tensor, attention_mask: torch.Tensor, noisy_latents: torch.Tensor):
        return readout_features(self.embed_encoder, kv, lengths, attention_mask, noisy_latents)

    def predict_x0(self, noisy_latents: torch.Tensor, t: torch.Tensor, context: torch.Tensor):
        """(full, base) predictions of x_0 in float32."""
        full, base = self.transformer(noisy_latents.float(), t.float(), context.float())
        return full.float(), base.float()

    def tokenize(self, prompts: list[str], max_sequence_length: int):
        tok = self.tokenizer
        side = tok.padding_side
        tok.padding_side = "right"      # encode_caption expects right-padded captions, as in training
        try:
            enc = tok(prompts, add_special_tokens=True, truncation=True, max_length=max_sequence_length - 1,
                      padding=True, return_tensors="pt")
        finally:
            tok.padding_side = side
        return enc["input_ids"], enc["attention_mask"]

    # ------------------------------------------------------------------ __call__
    @torch.no_grad()
    def __call__(
        self,
        prompt: str | list[str],
        guidance_scale: float = 3.0,
        num_inference_steps: int = 250,
        internal_guidance_scale: float = 1.0,
        guidance_interval: tuple[float, float] = (0.0, 1.0),
        internal_guidance_interval: tuple[float, float] = (0.0, 1.0),
        num_images_per_prompt: int = 1,
        time_shift: float | None = None,
        max_sequence_length: int = 64,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
        output_type: str = "pil",
        return_dict: bool = True,
    ):
        r"""
        Args:
            prompt (`str` or `list[str]`): the captions.
            guidance_scale (`float`, defaults to 3.0): classifier-free guidance on x_0 against the empty caption
                (<= 1 disables it).
            num_inference_steps (`int`, defaults to 250): Euler steps.
            internal_guidance_scale (`float`, defaults to 1.0): RAEv2's internal guidance (base + ig (full - base));
                <= 1 disables it.
            guidance_interval / internal_guidance_interval: time intervals (t in [0, 1], 1 = noise) of each guidance.
            num_images_per_prompt (`int`, defaults to 1).
            time_shift (`float`, *optional*): defaults to the readout's training shift (8).
            max_sequence_length (`int`, defaults to 64): caption tokens including <bos> (training's text slots).
            generator (`torch.Generator`, *optional*): for deterministic sampling.
            latents (`torch.Tensor`, *optional*): initial noise [B, 1024, 16, 16].
            output_type (`str`, defaults to "pil"): "pil", "np", "pt" or "latent".
            return_dict (`bool`, defaults to True): return [`ImagePipelineOutput`] instead of a tuple.
        """
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        prompts = [p for p in prompts for _ in range(num_images_per_prompt)]
        b = len(prompts)
        device = self._execution_device
        shift = float(self.transformer.config.time_shift if time_shift is None else time_shift)
        c, n = self.transformer.config.in_channels, self.transformer.config.input_size
        shape = (b, c, n, n)

        input_ids, attention_mask = self.tokenize(prompts, max_sequence_length)
        input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
        null_ids = torch.full((b, 1), self.tokenizer.bos_token_id, dtype=torch.long, device=device)
        null_mask = torch.ones_like(null_ids)

        if latents is None:
            x = randn_tensor(shape, generator=generator, device=device, dtype=torch.float32)
        else:
            x = latents.to(device=device, dtype=torch.float32)
        kv_c, len_c = self.encode_caption(input_ids, attention_mask)
        use_cfg = guidance_scale > 1.0
        if use_cfg:
            kv_u, len_u = self.encode_caption(null_ids, null_mask)
        grid = shift_time(torch.linspace(1.0, 0.0, num_inference_steps + 1), shift).tolist()
        autocast = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for t, t_next in zip(grid[:-1], grid[1:]):
                tt = torch.full((b,), t, device=device)
                with torch.autocast(**autocast):
                    ctx = self.readout_features(kv_c, len_c, attention_mask, x)
                    x0 = _internal_guidance(*self.predict_x0(x, tt, ctx), internal_guidance_scale, t,
                                            internal_guidance_interval)
                    if use_cfg and guidance_interval[0] <= t <= guidance_interval[1]:
                        ctx_u = self.readout_features(kv_u, len_u, null_mask, x)
                        x0_u = _internal_guidance(*self.predict_x0(x, tt, ctx_u), internal_guidance_scale, t,
                                                  internal_guidance_interval)
                        x0 = x0_u + guidance_scale * (x0 - x0_u)
                # The last step lands on x0.
                x = x0 if t_next == 0 else x - (t - t_next) * velocity(x, x0, tt)
                progress_bar.update()

        if output_type == "latent":
            image = x
        else:
            pixels = self.vae.decode(x)                                        # [-1, 1]
            image = ((pixels.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
            if output_type == "pt":
                image = image.cpu()
            else:
                image = image.permute(0, 2, 3, 1).cpu().numpy()
                if output_type == "pil":
                    image = [PIL.Image.fromarray(a) for a in image]
                elif output_type != "np":
                    raise ValueError(f"output_type must be 'pil', 'np', 'pt' or 'latent', got {output_type!r}")

        self.maybe_free_model_hooks()
        if not return_dict:
            return (image,)
        return ImagePipelineOutput(images=image)
