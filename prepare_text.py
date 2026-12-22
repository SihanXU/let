"""Tokenize text parquet shards into the flat uint16 token file that train.py reads.

Every document becomes ``tokenizer(text)`` (Llama-2 prepends <s> and adds no </s>); documents are concatenated in
file order until ``--num_tokens``. The runs trained on SlimPajama (``gmongaras/SlimPajama-627B_Reupload`` on the
Hugging Face Hub): 250k steps x 1M tokens.

    python prepare_text.py --files "data/slimpajama/train-*.parquet" --out data/text/train.bin \
        --num_tokens 262000000000 --workers 64
"""

import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from transformers import LlamaTokenizer

TOKENIZER = None


def _init(name):
    global TOKENIZER
    TOKENIZER = LlamaTokenizer.from_pretrained(name)


def _tokenize(job):
    path, group, column = job
    texts = pq.ParquetFile(path).read_row_group(group, columns=[column]).column(column).to_pylist()
    ids = TOKENIZER([t for t in texts if t])["input_ids"]
    return np.concatenate([np.asarray(x, dtype=np.uint16) for x in ids]) if ids else np.zeros(0, np.uint16)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--files", required=True, help="Glob of parquet shards.")
    p.add_argument("--out", required=True)
    p.add_argument("--column", default="text")
    p.add_argument("--tokenizer", default="sihanxu/let-0.16b", help="Llama-2's tokenizer.")
    p.add_argument("--num_tokens", type=int, required=True)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    files = sorted(glob.glob(args.files))
    jobs = [(f, g, args.column) for f in files for g in range(pq.ParquetFile(f).num_row_groups)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    written = 0
    with open(args.out, "wb") as out, Pool(args.workers, initializer=_init, initargs=(args.tokenizer,)) as pool:
        for tokens in pool.imap(_tokenize, jobs, chunksize=1):          # in order: the output is deterministic
            tokens = tokens[:args.num_tokens - written]
            out.write(tokens.tobytes())
            written += len(tokens)
            if written >= args.num_tokens:
                break
    print(f"{written:,} tokens -> {args.out}")


if __name__ == "__main__":
    main()
