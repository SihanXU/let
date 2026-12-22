# LeT: Large Embedding Transformer

**[Blog post](https://sihanxu.me/large-embedding-transformer/)** · **[Models](https://huggingface.co/collections/SixAILab/large-embedding-transformers-6b2ae95f2b3ac8ddac2336af)**

A Large Embedding Transformer (LeT) is one Transformer that reads and writes text and images by predicting the next
embedding instead of the next token. Text tokens and image patches go in as embeddings, and the model is trained
only to predict the embedding that comes next. Tokens and pixels are produced outside the model, by readouts.

This repository holds the model code, the two training scripts and the configs of the released models.

## Models

| model | layers | width | heads | text and captioning | text-to-image |
|---|---|---|---|---|---|
| LeT-0.16B | 16 | 768 | 12 | [`sihanxu/let-0.16b`](https://huggingface.co/sihanxu/let-0.16b) | [`sihanxu/let-0.16b-t2i`](https://huggingface.co/sihanxu/let-0.16b-t2i) |
| LeT-0.37B | 24 | 1024 | 16 | [`sihanxu/let-0.37b`](https://huggingface.co/sihanxu/let-0.37b) | [`sihanxu/let-0.37b-t2i`](https://huggingface.co/sihanxu/let-0.37b-t2i) |
| LeT-0.76B | 24 | 1536 | 24 | [`sihanxu/let-0.76b`](https://huggingface.co/sihanxu/let-0.76b) | [`sihanxu/let-0.76b-t2i`](https://huggingface.co/sihanxu/let-0.76b-t2i) |
| LeT-1.4B | 24 | 2048 | 16 | [`sihanxu/let-1.4b`](https://huggingface.co/sihanxu/let-1.4b) | [`sihanxu/let-1.4b-t2i`](https://huggingface.co/sihanxu/let-1.4b-t2i) |
| LeT-7B | 32 | 4096 | 32 | [`sihanxu/let-7b`](https://huggingface.co/sihanxu/let-7b) | [`sihanxu/let-7b-t2i`](https://huggingface.co/sihanxu/let-7b-t2i) |

Each text repo holds the backbone, its loss head, the text readout and the frozen image encoder (RAEv2's DINOv3
ViT-L/16). Each `-t2i` repo holds the frozen backbone, the diffusion readout and the RAEv2 pixel decoder.

## Setup

```bash
git clone https://github.com/SihanXU/let && cd let
pip install -r requirements.txt
```

## Inference

Text and captioning:

```python
import torch
from transformers import LlamaTokenizer
from let import LeTForCausalLM

repo = "sihanxu/let-1.4b"
tokenizer = LlamaTokenizer.from_pretrained(repo)
model = LeTForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to("cuda")

inputs = tokenizer("The capital of France is", return_tensors="pt").to("cuda")
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=32)[0], skip_special_tokens=True))
print(model.caption(["cat.jpg"], tokenizer=tokenizer))      # paths, bytes or PIL images
```

Text-to-image:

```python
import torch
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("sihanxu/let-1.4b-t2i", trust_remote_code=True,
                                         torch_dtype=torch.bfloat16).to("cuda")
image = pipe("A red double-decker bus driving down a city street.", guidance_scale=3.0,
             num_inference_steps=250).images[0]
```

The models on the Hub carry this repository's code, so `AutoModelForCausalLM.from_pretrained(repo,
trust_remote_code=True)` works without it.

## Training

Training has two stages. Stage 1 trains the Transformer on text and image-caption pairs. Stage 2 freezes it and
trains the text-to-image readout on its predictions.

### Data

Text is a flat `uint16` file of Llama-2 tokens. The runs used SlimPajama
([`gmongaras/SlimPajama-627B_Reupload`](https://huggingface.co/datasets/gmongaras/SlimPajama-627B_Reupload)):

```bash
python prepare_text.py --files "data/slimpajama/train-*.parquet" --out data/text/train.bin \
    --num_tokens 262000000000 --workers 64
```

Image-caption pairs are read from parquet files or webdataset tars, as listed in [`configs/data.json`](configs/data.json):

| source | format | captions |
|---|---|---|
| [MONET](https://huggingface.co/datasets/jasperai/monet) | parquet, image column `thumbnail` | Florence-2 detailed captions and alt-text, half each |
| [LAION-COCO 13M](https://huggingface.co/datasets/KBlueLeaf/laion-coco-13m-tar) | parquet, images joined with their captions in `image` | BLIP `caption` |
| [BLIP3o short captions](https://huggingface.co/datasets/BLIP3o/BLIP3o-Pretrain-Short-Caption) | webdataset | `txt` |
| [COCO 2014](https://cocodataset.org) Karpathy train + restval | parquet, `image` and the five `captions` | one at random |

80% of pairs are caption-first (the image follows its caption: generation) and draw from every source; 20% are
image-first (the caption follows the image: captioning) and draw only from the short-caption sources. Point the
`files` globs at your copies.

### Stage 1

```bash
SIZE=0.37b bash scripts/pretrain.sh                     # one node of 8 GPUs
SIZE=7b NNODES=8 NODE_RANK=$RANK MASTER_ADDR=$ADDR bash scripts/pretrain.sh
```

Every micro-batch holds text windows and image-caption pairs. Each position predicts the next embedding. An image
enters twice, a noisy copy followed by the clean one, and each noisy patch predicts its clean embedding. The loss is
the mixture likelihood of the target's direction under the model's prediction. The recipe is the same at every
size:

| | |
|---|---|
| per step | 256 text windows of 4,096 tokens (1M tokens) and 3,584 image-caption pairs |
| optimizer | AdamW (0.9, 0.95), weight decay 0.1, gradient clipping 1.0 |
| learning rate | 3e-4, 4,000 warmup steps, cosine to 1.5e-5 |
| steps | 250k |
| images | 256 x 256, RAEv2 latents 1024 x 16 x 16, noise level time shift 8 |
| precision | float32 weights, bf16 autocast, FSDP2 |

The frozen image encoder and the tokenizer are copied from a released model (`--image_encoder_from`, default
`sihanxu/let-0.16b`). The script writes sharded checkpoints to `outputs/let-<size>/step-*`, resumes from the
latest one when restarted, and writes the final model in Hugging Face format to `outputs/let-<size>/final`.

### Stage 2

```bash
SIZE=0.37b bash scripts/readout.sh
```

The frozen model reads `[<bos>, caption, <boi>, noisy latent]` and predicts the embeddings of the clean image. The
readout, RAEv2's DDT generator, turns those predictions into the image latent; it sees nothing of the caption
except through them. 100k steps at batch 256, AdamW at 1e-4, EMA 0.9999; 10% of captions are left empty to train
classifier-free guidance. The final pipeline is written to `outputs/let-<size>-t2i/final` and loads with
`LeTT2IPipeline.from_pretrained`.

## Layout

```
let/modeling_let.py            the model: config, backbone, mixture head, text readout, image encoder
let/modeling_let_readout.py    the text-to-image readout (RAEv2's DDT generator)
let/modeling_raev2_decoder.py  the RAEv2 pixel decoder
let/pipeline_let_t2i.py        the text-to-image pipeline
data.py                        text windows and image-caption pairs
train.py                       stage 1
train_readout.py               stage 2
prepare_text.py                text tokenization
configs/                       model sizes, readout, data
```

## License

The code is released under Apache-2.0 ([`LICENSE`](LICENSE)), except `let/modeling_let_readout.py` and
`let/modeling_raev2_decoder.py`, which are adapted from [RAEv2](https://github.com/nanovisionx/RAEv2) and released
under CC BY-NC 4.0 ([`LICENSE_RAEv2`](LICENSE_RAEv2)). The image encoder weights are DINOv3 (Meta), under the DINOv3
License. The tokenizer is Llama-2's, under the Llama 2 Community License.

## Citation

```bibtex
@misc{xu2026let,
  title        = {{An Exploration of Large Embedding Transformers}},
  author       = {Xu, Sihan and others},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://sihanxu.me/large-embedding-transformer/}},
  note         = {Blog post}
}
```
