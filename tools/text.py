"""High-effort single-message input and visible response. Uses HF Tokenizers only."""

import runpy
import struct
import sys
from pathlib import Path

from tokenizers import Tokenizer

root = Path(sys.argv[2]).parent
t = Tokenizer.from_file(str(root / "tokenizer.json"))
if sys.argv[1] == "input":
    encode = runpy.run_path(str(Path(__file__).with_name("formatting.py")))[
        "encode_messages"
    ]
    prompt = encode(
        [{"role": "user", "content": sys.stdin.read()}],
        thinking_mode="thinking",
        reasoning_effort="high",
    )
    ids = t.encode(prompt, add_special_tokens=False).ids
    if not 0 < len(ids) <= 125000 or ids[-1] != 128821:
        raise ValueError("unsupported length or template")
    sys.stdout.buffer.write(struct.pack(f"<{len(ids)}i", *ids))
else:
    print(t.decode(list(map(int, sys.stdin.read().split())), skip_special_tokens=False))
