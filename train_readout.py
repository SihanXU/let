"""Stage 2: train the text-to-image readout of a frozen LeT.

    torchrun --nproc_per_node 8 train_readout.py --backbone outputs/let-0.37b/final \
        --data_spec configs/data_readout.json --output_dir outputs/let-0.37b-t2i

The backbone reads ``[<bos>, caption, <boi>, noisy latent]`` (bidirectional within the latent) and predicts the
clean patch embeddings at the noisy positions; only those predictions condition the readout, RAEv2's DDT generator
(``let/modeling_let_readout.py``, sizes in ``configs/readout.json``). Transport (RAEv2): x_t = (1 - t) x_0 + t eps
with t ~ logit-normal(0, 1) under the time shift s t / (1 + (s - 1) t); both outputs of the readout predict x_0; the
loss is the squared error of the implied velocity (x_t - x_0) / max(t, 0.05) of the full output plus that of the
base output. 10% empty captions (``uncond_prob`` of the data spec) train the unconditional branch of guidance.

DDP, float32 readout under bf16 autocast, EMA 0.9999. Checkpoints go to ``output_dir/step-*``; a restart resumes from
the latest. The end of training writes a complete text-to-image pipeline (``LeTT2IPipeline``) to
``output_dir/final``, with the EMA readout and the RAEv2 decoder of ``--decoder_from``; load it with
``let.LeTT2IPipeline.from_pretrained``.
"""

import argparse
import copy
import glob
import json
import os
import time

import torch
import torch.distributed as dist
from diffusers.optimization import get_scheduler
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import LlamaTokenizer

from data import MixedDataset, load_data_spec
from let import LeTForCausalLM, LeTReadout, LeTT2IPipeline, RAEv2Decoder
from let.pipeline_let_t2i import encode_caption, readout_features, shift_time, velocity


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backbone", required=True, help="Stage-1 model (train.py's output_dir/final) or a released one.")
    p.add_argument("--data_spec", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--readout_config", default="configs/readout.json")
    p.add_argument("--decoder_from", default="sihanxu/let-0.16b-t2i", help="Released pipeline with the RAEv2 decoder.")
    p.add_argument("--batch_size", type=int, default=256, help="Global batch.")
    p.add_argument("--caption_tokens", type=int, default=64)
    p.add_argument("--time_shift", type=float, default=8.0)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--save_every", type=int, default=10_000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def readout_loss(readout, backbone, image_encoder, batch, time_shift: float) -> torch.Tensor:
    with torch.no_grad():
        x0 = image_encoder(batch["pixel_values"].float().div(127.5).sub(1.0))
        b = x0.shape[0]
        t = shift_time(torch.sigmoid(torch.randn(b, device=x0.device)), time_shift)
        xt = (1 - t.view(b, 1, 1, 1)) * x0 + t.view(b, 1, 1, 1) * torch.randn_like(x0)
        ids, mask = batch["cap_input_ids"], batch["cap_attention_mask"]
        kv, lengths = encode_caption(backbone, ids, mask)
        context = readout_features(backbone, kv, lengths, mask, xt)
    full, base = readout(xt.float(), t.float(), context.float())
    target = velocity(xt, x0, t)
    return ((velocity(xt, full.float(), t) - target).pow(2).mean()
            + (velocity(xt, base.float(), t) - target).pow(2).mean())


def main():
    args = parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed + rank)

    tokenizer = LlamaTokenizer.from_pretrained(args.backbone)
    let = LeTForCausalLM.from_pretrained(args.backbone)
    image_encoder = let.image_encoder.to(device).eval()
    backbone = let.model.to(device, dtype=torch.bfloat16).eval().requires_grad_(False)
    with open(args.readout_config) as f:
        cfg = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    cfg.update(context_dim=backbone.config.hidden_size, time_shift=args.time_shift)
    readout = LeTReadout(**cfg).to(device)
    ema = copy.deepcopy(readout).requires_grad_(False)
    model = DDP(readout, device_ids=[device.index])
    optimizer = torch.optim.AdamW(readout.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0, eps=1e-8)
    scheduler = get_scheduler("cosine", optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=args.steps)
    if rank == 0:
        print(f"LeTReadout: {sum(p.numel() for p in readout.parameters()) / 1e6:.1f}M parameters", flush=True)

    step = 0
    ckpts = sorted(glob.glob(os.path.join(args.output_dir, "step-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    if ckpts:
        state = torch.load(os.path.join(ckpts[-1], "state.pt"), map_location="cpu", weights_only=False)
        readout.load_state_dict(state["readout"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = state["step"]

    dataset = MixedDataset(text_tokens=None, text_batch=0, text_seq_len=1, spec=load_data_spec(args.data_spec),
                           pair_batch=args.batch_size // world, tokenizer=tokenizer,
                           caption_tokens=args.caption_tokens, seed=args.seed, rank=rank, world_size=world,
                           start_microbatch=step)
    loader = iter(torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=args.num_workers,
                                              persistent_workers=args.num_workers > 0))

    t0, running = time.time(), 0.0
    while step < args.steps:
        batch = {k: v.to(device, non_blocking=True) for k, v in next(loader).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = readout_loss(model, backbone, image_encoder, batch, args.time_shift)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(readout.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        decay = 0.0 if step == 1 else min(args.ema_decay, step / (step + 9))   # diffusers' EMAModel warm-up
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(readout.parameters()), 1 - decay)
        running += loss.detach()

        if step % args.log_every == 0:
            dist.all_reduce(running)
            if rank == 0:
                print(json.dumps({"step": step, "loss": round(running.item() / world / args.log_every, 4),
                                  "lr": scheduler.get_last_lr()[0],
                                  "s_per_step": round((time.time() - t0) / args.log_every, 3)}), flush=True)
            t0, running = time.time(), 0.0
        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            path = os.path.join(args.output_dir, f"step-{step}")
            os.makedirs(path, exist_ok=True)
            torch.save({"readout": readout.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "step": step}, os.path.join(path, "state.pt"))

    if rank == 0:
        let.model.to(torch.float32)
        pipe = LeTT2IPipeline(tokenizer=tokenizer, embed_encoder=let.model.cpu(), transformer=ema.cpu(),
                              vae=RAEv2Decoder.from_pretrained(args.decoder_from, subfolder="vae"))
        pipe.save_pretrained(os.path.join(args.output_dir, "final"))
        print(f"saved {os.path.join(args.output_dir, 'final')}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
