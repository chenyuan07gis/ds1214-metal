"""Build lookup tables locally from the pinned tokenizer and configuration.
Adapted from oMLX deepseek_v41/engram.py (MIT). No inference runtime required.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from tokenizers import Regex, Tokenizer, normalizers


def normalized_ids(tokenizer):
    keep_space = "\ue000"
    normalize = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), keep_space),
            normalizers.Strip(),
            normalizers.Replace(keep_space, " "),
        ]
    )
    groups = {}
    for index in range(tokenizer.get_vocab_size()):
        text = tokenizer.decode([index], skip_special_tokens=False)
        key = (
            tokenizer.id_to_token(index)
            if "\ufffd" in text
            else normalize.normalize_str(text) or text
        )
        yield groups.setdefault(key, len(groups))


def generate(model, dest):
    cfg = json.loads((model / "config.json").read_text())["text_config"]
    token_map = list(normalized_ids(Tokenizer.from_file(str(model / "tokenizer.json"))))
    size = max(token_map) + 1
    if size != cfg["engram_compressed_vocab_size"] or len(token_map) != 129280:
        raise ValueError("Tokenizer normalization mismatch")
    mods, starts, mul = [], [], []
    p = cfg["engram_vocab_size"]
    width = cfg["engram_max_ngram_size"]
    for layer, rows in zip(cfg["engram_layer_ids"], cfg["engram_num_embeddings"]):
        offset = 0
        for _ in range(cfg["engram_n_heads"] * (width - 1)):
            while any(p % d == 0 for d in range(2, math.isqrt(p) + 1)):
                p += 1
            mods.append(p)
            starts.append(offset)
            offset += p
            p += 1
        if offset != rows:
            raise ValueError("Engram layout mismatch")
        rng = np.random.default_rng(10007 * layer)
        mul.extend(
            2 * rng.integers(0, (2**63 - 1) // size // 2, width, dtype=np.int64) + 1
        )
    for name, data in [
        ("token_map", token_map),
        ("primes", mods),
        ("offsets", starts),
        ("multipliers", mul),
    ]:
        np.asarray(data, dtype="<i8").tofile(dest / name)


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
