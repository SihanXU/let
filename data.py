"""Training data: text windows and image-caption pairs in every micro-batch.

Text
    Fixed windows of a flat ``uint16`` token file (``prepare_text.py``), read in order: the micro-batch with global
    index ``g`` takes windows ``[g * text_batch, (g + 1) * text_batch)``.

Image-caption pairs
    Each pair is caption-first (the image follows its caption: generation) with probability ``caption_first_prob``
    (0.8), else image-first (the caption follows the image: captioning). Each direction draws from its own weighted
    mixture of sources, so captioning can be limited to short captions while generation also sees long ones. Images:
    short side resized to ``image_size`` (bicubic), centre crop, uint8. Captions: BOS + at most ``caption_tokens - 1``
    tokens, so that the trainer's EOS fits.

The data spec is a JSON file (see ``configs/data.json``)::

    {"caption_first_prob": 0.8,
     "caption_first": [{"name": ..., "format": "parquet" | "wds", "files": "<glob>",
                        "image_column": "image", "captions": {"<field>": <weight>, ...}, "pairs": <count>}, ...],
     "image_first": [...]}

``parquet``: rows with an image column (bytes or ``{"bytes": ...}``) and caption columns (a list column gives one
random element). ``wds``: webdataset tars, ``<key>.jpg`` next to ``<key>.txt`` (caption field ``txt``). Several
caption fields are drawn by their weights. A source's ``weight`` (default: ``pairs``) is its sampling rate within its
mixture; ``uncond_prob`` empties that fraction of the captions (the unconditional branch of classifier-free
guidance, used by the readout).
"""

from __future__ import annotations

import glob
import json
import logging
import random
import tarfile
import zlib

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

from let import load_image

logger = logging.getLogger(__name__)

IMAGE_EXTS = ("jpg", "jpeg", "png", "webp")


class ImageTextSource:
    """One image-caption source of the data spec."""

    def __init__(self, spec: dict) -> None:
        self.name, self.format = spec["name"], spec["format"]
        if self.format not in ("parquet", "wds"):
            raise ValueError(f"source {self.name}: unknown format {self.format!r}")
        self.files = sorted(glob.glob(spec["files"]))
        if not self.files:
            raise FileNotFoundError(f"source {self.name}: no files match {spec['files']}")
        self.image_column = spec.get("image_column", "image")
        captions = spec.get("captions", {"txt": 1.0})
        self.caption_fields = list(captions)
        self.caption_weights = [float(captions[k]) for k in self.caption_fields]
        self.weight = float(spec.get("weight", spec.get("pairs", 0)))
        if self.weight <= 0:
            raise ValueError(f"source {self.name}: set 'weight' or 'pairs'")

    def _caption(self, row: dict, rng: random.Random) -> str | None:
        fields = [(f, w) for f, w in zip(self.caption_fields, self.caption_weights) if row.get(f)]
        if not fields:
            return None
        value = row[rng.choices([f for f, _ in fields], weights=[w for _, w in fields])[0]]
        if isinstance(value, (list, tuple)):
            value = rng.choice(value)
        value = str(value).strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1].strip()
        return value or None

    def iter_shard(self, path: str, rng: random.Random):
        if self.format == "parquet":
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256,
                                                           columns=[self.image_column] + self.caption_fields):
                for row in batch.to_pylist():
                    image = row[self.image_column]
                    image = image.get("bytes") if isinstance(image, dict) else image
                    caption = self._caption(row, rng)
                    if image and caption:
                        yield image, caption
        else:
            key, image, text = None, None, None
            with tarfile.open(path, "r|") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    stem, _, ext = member.name.rpartition(".")
                    if stem != key:
                        key, image, text = stem, None, None
                    if ext.lower() in IMAGE_EXTS:
                        image = tar.extractfile(member).read()
                    elif ext.lower() == "txt":
                        text = tar.extractfile(member).read().decode("utf-8", errors="replace")
                    if image is not None and text is not None:
                        caption = self._caption({"txt": text}, rng)
                        if caption:
                            yield image, caption
                        key, image, text = None, None, None


def _seed(*parts) -> int:
    return zlib.crc32(json.dumps(parts).encode())


class MixedDataset(IterableDataset):
    """Yields whole micro-batches (``DataLoader(batch_size=None)``)::

        text_input_ids      [text_batch, text_seq_len]      (absent when text_batch == 0)
        cap_input_ids       [pair_batch, caption_tokens]    BOS + caption, right-padded
        cap_attention_mask  [pair_batch, caption_tokens]
        cap_first           [pair_batch] bool               True: caption-first, False: image-first
        pixel_values        [pair_batch, 3, image_size, image_size] uint8

    Every (rank, worker) reads its own shards. ``start_microbatch`` (resumed steps x accumulation) continues the
    text stream where it stopped; the image streams restart from a seed that depends on it.
    """

    def __init__(self, *, text_tokens: str | None, text_batch: int, text_seq_len: int, spec: dict, pair_batch: int,
                 tokenizer, caption_tokens: int = 64, image_size: int = 256, shuffle_buffer: int = 1024,
                 seed: int = 0, rank: int = 0, world_size: int = 1, start_microbatch: int = 0) -> None:
        super().__init__()
        self.text_tokens, self.text_batch, self.text_seq_len = text_tokens, text_batch, text_seq_len
        self.pair_batch, self.tokenizer, self.caption_tokens = pair_batch, tokenizer, caption_tokens
        self.image_size, self.shuffle_buffer, self.seed = image_size, shuffle_buffer, seed
        self.rank, self.world_size, self.start_microbatch = rank, world_size, start_microbatch
        self.caption_first_prob = float(spec.get("caption_first_prob", 0.8))
        self.uncond_prob = float(spec.get("uncond_prob", 0.0))
        self.mixtures = {d: spec.get(d, []) for d in ("caption_first", "image_first")}

    def _text_windows(self, tokens: np.ndarray, g: int) -> torch.Tensor:
        n = len(tokens) // self.text_seq_len
        idx = (g * self.text_batch + np.arange(self.text_batch)) % n
        return torch.from_numpy(np.stack([tokens[i * self.text_seq_len:(i + 1) * self.text_seq_len]
                                          for i in idx]).astype(np.int64))

    def _source_stream(self, src: ImageTextSource, tag: str, gw: int, n_workers: int):
        rng = random.Random(_seed(self.seed, self.start_microbatch, tag, src.name, gw, "rows"))
        epoch = 0
        while True:
            files = list(src.files)
            random.Random(_seed(self.seed, self.start_microbatch, tag, src.name, epoch)).shuffle(files)
            if len(files) >= n_workers:
                mine = files[gw::n_workers]
            else:                                   # a small source: every worker reads all of it, in its own order
                mine = list(files)
                random.Random(_seed(self.seed, self.start_microbatch, tag, src.name, epoch, gw)).shuffle(mine)
            for path in mine:
                try:
                    yield from src.iter_shard(path, rng)
                except Exception as ex:  # noqa: BLE001  (a corrupt shard must not stop training)
                    logger.warning(f"{src.name}: skipping {path}: {type(ex).__name__}: {ex}")
            epoch += 1

    def _pair_stream(self, direction: str, gw: int, n_workers: int):
        sources = [ImageTextSource(s) for s in self.mixtures[direction]]
        streams = [self._source_stream(s, direction, gw, n_workers) for s in sources]
        weights = [s.weight for s in sources]
        rng = random.Random(_seed(self.seed, self.start_microbatch, direction, gw, "mix"))
        buffer = []
        while True:
            while len(buffer) < self.shuffle_buffer:
                buffer.append(next(streams[rng.choices(range(len(streams)), weights=weights)[0]]))
            j = rng.randrange(len(buffer))
            buffer[j], buffer[-1] = buffer[-1], buffer[j]
            image_bytes, caption = buffer.pop()
            try:
                image = load_image(image_bytes, self.image_size)
            except Exception:  # noqa: BLE001  (an undecodable image: skip the pair)
                continue
            if direction == "caption_first" and self.uncond_prob and rng.random() < self.uncond_prob:
                caption = ""
            yield image, caption

    def __iter__(self):
        info = get_worker_info()
        worker, n_local = (info.id, info.num_workers) if info is not None else (0, 1)
        gw, n_workers = self.rank * n_local + worker, self.world_size * n_local
        torch.set_num_threads(1)
        tokens = np.memmap(self.text_tokens, dtype=np.uint16, mode="r") if self.text_batch else None
        tok = self.tokenizer
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        streams = {d: self._pair_stream(d, gw, n_workers) for d, s in self.mixtures.items() if s and self.pair_batch}
        rng = random.Random(_seed(self.seed, self.start_microbatch, gw, "direction"))
        k = worker
        while True:
            batch = {}
            if self.text_batch:
                batch["text_input_ids"] = self._text_windows(tokens, (self.start_microbatch + k) * self.world_size
                                                             + self.rank)
            if self.pair_batch:
                cap_first = [rng.random() < self.caption_first_prob for _ in range(self.pair_batch)]
                pairs = [next(streams["caption_first" if c else "image_first"]) for c in cap_first]
                enc = tok([c for _, c in pairs], add_special_tokens=True, truncation=True,
                          max_length=self.caption_tokens - 1)["input_ids"]
                ids = torch.full((self.pair_batch, self.caption_tokens), pad_id, dtype=torch.long)
                mask = torch.zeros((self.pair_batch, self.caption_tokens), dtype=torch.long)
                for i, e in enumerate(enc):
                    ids[i, :len(e)] = torch.tensor(e)
                    mask[i, :len(e)] = 1
                batch.update(cap_input_ids=ids, cap_attention_mask=mask,
                             cap_first=torch.tensor(cap_first, dtype=torch.bool),
                             pixel_values=torch.stack([image for image, _ in pairs]))
            yield batch
            k += n_local


def load_data_spec(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
