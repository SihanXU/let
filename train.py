"""Stage 1: train LeT to predict the next embedding, on text and image-caption pairs in every micro-batch.

    torchrun --nproc_per_node 8 train.py --config configs/let-0.37b.json --text_tokens data/text/train.bin \
        --data_spec configs/data.json --output_dir outputs/let-0.37b

Every micro-batch holds ``--text_batch`` text windows and ``--pair_batch`` image-caption pairs per GPU:

* text windows: position t predicts the embedding of token t + 1;
* image-caption pairs, caption-first (generation) or image-first (captioning):

      caption-first  [<bos>, caption, <boi>, noisy, <eoi>, <eos>]
      image-first    [<bos>, <boi>, noisy, clean, <eoi>, caption, <eos>]

  ``noisy`` is the image latent at a noise level a ~ U(0, 1) under the time shift s a / (1 + (s - 1) a); attention
  is bidirectional inside each image block; noisy patch j predicts the clean embedding of patch j. Text positions
  predict the next embedding, the last caption token predicts <boi>, <eoi> predicts the next token. Caption-first pairs
  leave the clean block out of the sequence (nothing after it reads it); image-first pairs keep it for the caption.

Every target is the stop-gradient output of the model's own encoders (token embedding table, image patch embedding,
each followed by a parameter-free RMS norm). The loss is the negative log-likelihood of the target's direction under
the mixture head, averaged over all supervised positions of the micro-batch. Images are encoded by the frozen RAEv2
encoder (DINOv3 ViT-L), copied from a released checkpoint (``--image_encoder_from``).

Parallelism: FSDP2 over the decoder layers (float32 parameters under bf16 autocast, gradients reduced in float32).
Checkpoints (``torch.distributed.checkpoint``) go to ``output_dir/step-*``; a run restarted with the same arguments
resumes from the latest one. The final model is written to ``output_dir/final`` in Hugging Face format.
"""

import argparse
import glob
import json
import math
import os
import time

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torch import nn
from torch.distributed.checkpoint.state_dict import (StateDictOptions, get_model_state_dict, get_state_dict,
                                                     set_state_dict)
from torch.distributed.fsdp import fully_shard
from transformers import LlamaTokenizer
from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

from data import MixedDataset, load_data_spec
from let import LeTConfig, LeTForCausalLM, image_block_mask
from let.modeling_let import merge_embeddings_by_position


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", required=True, help="Model config, e.g. configs/let-0.37b.json.")
    p.add_argument("--image_encoder_from", default="sihanxu/let-0.16b",
                   help="Released checkpoint whose frozen image encoder (and tokenizer) the model uses.")
    p.add_argument("--tokenizer", default=None, help="Defaults to --image_encoder_from (Llama-2's tokenizer).")
    p.add_argument("--text_tokens", required=True, help="uint16 token file from prepare_text.py.")
    p.add_argument("--data_spec", required=True, help="Image-caption data spec (data.py).")
    p.add_argument("--output_dir", required=True)
    # Per optimizer step: 256 windows of 4096 tokens (1M tokens) and 3584 image-caption pairs.
    p.add_argument("--text_batch", type=int, default=4, help="Text windows per micro-batch and GPU.")
    p.add_argument("--pair_batch", type=int, default=56, help="Image-caption pairs per micro-batch and GPU.")
    p.add_argument("--pairs_per_step", type=int, default=3584, help="Sets the gradient accumulation.")
    p.add_argument("--text_seq_len", type=int, default=4096)
    p.add_argument("--caption_tokens", type=int, default=64, help="Text slots of a pair, with <bos> and <eos>.")
    p.add_argument("--noise_shift", type=float, default=8.0, help="Time shift of the noise level (RAEv2 latents).")
    p.add_argument("--steps", type=int, default=250_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=1.5e-5)
    p.add_argument("--warmup_steps", type=int, default=4000)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.95))
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--compile", action="store_true", help="torch.compile the decoder layers and the loss chunks.")
    p.add_argument("--gradient_checkpointing", action="store_true", help="Needed at 7B on 141 GB GPUs.")
    p.add_argument("--save_every", type=int, default=10_000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


# --------------------------------------------------------------------------- sequences


def pair_sequence(let: LeTForCausalLM, ids, mask, latents, cap_first: bool, clean_block: bool, a, noise):
    """The training layout of image-caption pairs of one direction. ``ids`` / ``mask`` [B, T]: BOS + caption,
    right-padded; ``latents`` [B, C, h, w]; ``a`` [B] noise levels; ``noise`` like ``latents``. Returns the input
    embeddings, positions and attention mask of the forward, the target embeddings [B, L - 1, D] and the mask of
    supervised positions [B, L - 1]."""
    cfg, base = let.config, let.model
    b, t = ids.shape
    device = ids.device
    ids, mask = ids.clone(), mask.clone()
    lengths = mask.sum(1)                                     # <bos> + caption
    rows = torch.arange(b, device=device)
    ids[rows, lengths.clamp(max=t - 1)] = cfg.eos_token_id    # <eos> after the caption
    mask[rows, lengths.clamp(max=t - 1)] = 1
    n = latents.shape[-2] * latents.shape[-1] // cfg.image_patch_size ** 2
    n_img = 2 * n if clean_block else n
    total = t + 2 + n_img
    k = lengths if cap_first else torch.ones_like(lengths)    # index of <boi>

    text_idx = torch.arange(t, device=device)[None]
    text_pos = text_idx + (text_idx >= k[:, None]).long() * (2 + n_img)
    noisy_pos = k[:, None] + 1 + torch.arange(n, device=device)[None]
    eoi_pos = k[:, None] + 1 + n_img
    marker = lambda i: base.embed_text(torch.full((b, 1), i, device=device, dtype=torch.long))  # noqa: E731
    noisy = (1 - a.view(b, 1, 1, 1)) * latents + a.view(b, 1, 1, 1) * noise
    dtype = base.embed_tokens.weight.dtype
    noisy_emb = base._embed_pixel_values(noisy.to(dtype))
    with torch.set_grad_enabled(clean_block and torch.is_grad_enabled()):
        clean_emb = base._embed_pixel_values(latents.to(dtype))
    sources = [(base.embed_text(ids), text_pos), (marker(cfg.boi_token_id), k[:, None]), (noisy_emb, noisy_pos),
               (marker(cfg.eoi_token_id), eoi_pos)]
    if clean_block:
        sources.append((clean_emb, noisy_pos + n))
    seq, pos = merge_embeddings_by_position(sources)
    attn = image_block_mask(total, k + 1, n, 2 if clean_block else 1)

    # Kinds of position, in sequence order.
    idx = torch.arange(total, device=device)[None]
    is_noisy = (idx >= k[:, None] + 1) & (idx < k[:, None] + 1 + n)
    is_image = (idx >= k[:, None] + 1) & (idx < eoi_pos)
    is_boi, is_eoi = idx == k[:, None], idx == eoi_pos
    real = torch.ones(b, total, dtype=torch.bool, device=device)
    real.scatter_(1, text_pos, mask.bool())                   # padding slots are not text
    is_text = real & ~is_image & ~is_boi & ~is_eoi

    target = torch.full((b, total - 1), -1, dtype=torch.long, device=device)
    nxt = idx[:, 1:].expand(b, -1)
    step = (is_text[:, :-1] & (is_text | is_boi)[:, 1:]) | (is_eoi[:, :-1] & is_text[:, 1:])
    target[step] = nxt[step]
    q = is_noisy[:, :-1]
    if clean_block:                                           # noisy patch j -> clean patch j, n positions later
        target[q] = (idx[:, :-1] + n).expand(b, -1)[q]
        bank = seq
    else:                                                     # the clean block follows the sequence in the bank
        target[q] = (idx[:, :-1] - (k[:, None] + 1) + total).expand(b, -1)[q]
        bank = torch.cat([seq, clean_emb.to(seq.dtype)], dim=1)
    gathered = bank.detach().gather(1, target.clamp(min=0)[..., None].expand(-1, -1, bank.shape[-1]))
    valid = (target >= 0) & (gathered.float().abs().amax(-1) > 0)
    return seq[:, :-1], pos[:, :-1], attn[:, :, :-1, :-1], gathered, valid


class Objective(nn.Module):
    """One micro-batch's loss inside a single forward, so that FSDP gathers the root parameters (encoders, mixture
    head) once for all of it. The frozen image encoder is kept outside the sharded module."""

    def __init__(self, let: LeTForCausalLM, image_encoder: nn.Module, noise_shift: float, mixed_directions: bool):
        super().__init__()
        self.let = let
        self.__dict__["image_encoder"] = image_encoder        # not a submodule: replicated, not sharded
        self.noise_shift, self.mixed_directions = noise_shift, mixed_directions

    def _scores(self, seq, pos, attn, target, valid):
        h = self.let.model(inputs_embeds=seq, embed_positions_ids=pos, attention_mask=attn,
                           use_cache=False).last_hidden_state
        return self.let.mixture_head(h[valid], target[valid])

    def forward(self, batch):
        losses = []
        if "text_input_ids" in batch:
            emb = self.let.model.embed_text(batch["text_input_ids"])
            target = emb[:, 1:].detach()
            valid = target.float().abs().amax(-1) > 0
            h = self.let.model(inputs_embeds=emb[:, :-1], use_cache=False).last_hidden_state
            losses.append(self.let.mixture_head(h[valid], target[valid]))
        if "cap_input_ids" in batch:
            with torch.no_grad():
                latents = self.image_encoder(batch["pixel_values"].float().div(127.5).sub(1.0))
            cap_first = batch["cap_first"].clone()
            if self.mixed_directions and cap_first.numel() > 1 and (cap_first.all() or not cap_first.any()):
                cap_first[0] = ~cap_first[0]   # every GPU runs both forwards (FSDP gathers per forward)
            for direction in (True, False):
                sel = cap_first == direction
                if sel.any():
                    u = torch.rand(int(sel.sum()), device=latents.device)
                    a = self.noise_shift * u / (1 + (self.noise_shift - 1) * u)
                    lat = latents[sel]
                    losses.append(self._scores(*pair_sequence(
                        self.let, batch["cap_input_ids"][sel], batch["cap_attention_mask"][sel], lat,
                        cap_first=direction, clean_block=not direction, a=a, noise=torch.randn_like(lat))))
        return torch.cat(losses).mean()


def compile_parts(let: LeTForCausalLM) -> None:
    """``torch.compile`` the decoder layers (symbolic shapes: text windows and pairs differ) and the mixture head's
    per-chunk loss (its last chunk padded to the chunk size, the padding's losses dropped). Speed only."""
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    for layer in let.model.layers:
        layer.compile(dynamic=True)
    head = let.mixture_head
    compiled, size = torch.compile(head._chunk_loss, dynamic=False), head.chunk_size

    def chunk_loss(h, e, mu):
        n = h.shape[0]
        if n == size:
            return compiled(h, e, mu)
        return compiled(F.pad(h, (0, 0, 0, size - n)), F.pad(e, (0, 0, 0, size - n)), mu)[:n]

    head._chunk_loss = chunk_loss


# --------------------------------------------------------------------------- main


def build_model(args):
    """A fresh LeT of ``--config`` with the frozen image encoder of ``--image_encoder_from``."""
    src = LeTForCausalLM.from_pretrained(args.image_encoder_from)
    config = LeTConfig.from_json_file(args.config)
    for key in ("image_encoder", "image_encoder_layers", "image_size"):
        setattr(config, key, getattr(src.config, key))
    let = LeTForCausalLM(config)
    let.image_encoder.load_state_dict(src.image_encoder.state_dict())
    return let


def main():
    args = parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed + rank)
    accum = args.pairs_per_step // (args.pair_batch * world)
    if accum < 1 or accum * args.pair_batch * world != args.pairs_per_step:
        raise ValueError(f"{world} GPUs x {args.pair_batch} pairs do not divide {args.pairs_per_step} pairs per step")

    tokenizer = LlamaTokenizer.from_pretrained(args.tokenizer or args.image_encoder_from)
    let = build_model(args)
    image_encoder = let.image_encoder.to(device).eval().requires_grad_(False)
    let.image_encoder = None
    if rank == 0:
        n = sum(p.numel() for p in let.parameters())
        print(f"LeT: {n / 1e6:.1f}M trainable parameters, {accum} micro-batches per step", flush=True)
    if args.gradient_checkpointing:
        let.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.compile:
        compile_parts(let)
    spec = load_data_spec(args.data_spec)
    mixed = 0.0 < spec.get("caption_first_prob", 0.8) < 1.0
    objective = Objective(let, image_encoder, args.noise_shift, mixed).to(device)
    for layer in let.model.layers:
        fully_shard(layer)
    fully_shard(objective)

    # AdamW; no weight decay on biases and norms (the Hugging Face Trainer's grouping).
    no_decay = lambda name: any(s in name.lower() for s in ("bias", "norm"))  # noqa: E731
    params = [(n, p) for n, p in objective.named_parameters() if p.requires_grad]
    groups = [{"params": [p for n, p in params if not no_decay(n)], "weight_decay": args.weight_decay},
              {"params": [p for n, p in params if no_decay(n)], "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=tuple(args.betas), eps=1e-8)
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(optimizer, args.warmup_steps, args.steps,
                                                             min_lr=args.min_lr)

    step = 0
    ckpts = sorted(glob.glob(os.path.join(args.output_dir, "step-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    if ckpts:
        model_sd, optim_sd = get_state_dict(objective, optimizer)
        state = {"model": model_sd, "optim": optim_sd}
        dcp.load(state, checkpoint_id=ckpts[-1])
        set_state_dict(objective, optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"])
        with open(os.path.join(ckpts[-1], "progress.json")) as f:
            progress = json.load(f)
        step = progress["step"]
        scheduler.load_state_dict(progress["scheduler"])
        if rank == 0:
            print(f"resumed from {ckpts[-1]}", flush=True)

    dataset = MixedDataset(text_tokens=args.text_tokens, text_batch=args.text_batch, text_seq_len=args.text_seq_len,
                           spec=spec, pair_batch=args.pair_batch, tokenizer=tokenizer,
                           caption_tokens=args.caption_tokens, seed=args.seed, rank=rank, world_size=world,
                           start_microbatch=step * accum)
    loader = iter(torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=args.num_workers,
                                              persistent_workers=args.num_workers > 0))

    objective.train()
    t0, running = time.time(), 0.0
    while step < args.steps:
        for micro in range(accum):
            batch = {k: v.to(device, non_blocking=True) for k, v in next(loader).items()}
            objective.set_requires_gradient_sync(micro == accum - 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = objective(batch) / accum
            loss.backward()
            running += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(objective.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % args.log_every == 0:
            dist.all_reduce(running)
            grad_norm = grad_norm.full_tensor() if hasattr(grad_norm, "full_tensor") else grad_norm
            if rank == 0:
                print(json.dumps({"step": step, "loss": round(running.item() / world / args.log_every, 4),
                                  "grad_norm": round(grad_norm.item(), 3), "lr": scheduler.get_last_lr()[0],
                                  "s_per_step": round((time.time() - t0) / args.log_every, 3)}), flush=True)
            t0, running = time.time(), 0.0
        if step % args.save_every == 0 or step == args.steps:
            path = os.path.join(args.output_dir, f"step-{step}")
            model_sd, optim_sd = get_state_dict(objective, optimizer)
            dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id=path)
            if rank == 0:
                with open(os.path.join(path, "progress.json"), "w") as f:
                    json.dump({"step": step, "scheduler": scheduler.state_dict()}, f)

    # The final model in Hugging Face format, with the text readout tables filled from the trained parameters.
    full = get_model_state_dict(objective, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        let = build_model(args)
        missing, unexpected = let.load_state_dict({k.removeprefix("let."): v for k, v in full.items()}, strict=False)
        assert not unexpected and all(k.startswith("image_encoder.") for k in missing), (missing, unexpected)
        let.compute_text_readout()
        LeTConfig.register_for_auto_class()
        LeTForCausalLM.register_for_auto_class("AutoModelForCausalLM")
        let.save_pretrained(os.path.join(args.output_dir, "final"))
        tokenizer.save_pretrained(os.path.join(args.output_dir, "final"))
        print(f"saved {os.path.join(args.output_dir, 'final')}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
