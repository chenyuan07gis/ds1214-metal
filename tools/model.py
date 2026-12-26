"""Pinned, read-only safetensors importer and resumable public model download."""

import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
LOCK = json.loads((CONFIG / "model.lock.json").read_text())
FILES = LOCK["files"]
GIB = 1 << 30


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(path, name, meta, rate):
    check(not path.exists() and not path.is_symlink(), f"Refusing to overwrite {path}")
    part = path.with_name(path.name + ".ds1214.part")
    check(not part.is_symlink(), f"Unexpected link {part}")
    url = (
        "https://huggingface.co/"
        + LOCK["repo"]
        + "/resolve/"
        + LOCK["revision"]
        + "/"
        + name
    )
    if not part.exists() or part.stat().st_size < meta["size"]:
        cmd = [
            "/usr/bin/curl",
            "-q",
            "--fail",
            "--location",
            "--proto",
            "=https",
            "--retry",
            "5",
            "--connect-timeout",
            "30",
            "--speed-limit",
            "1024",
            "--speed-time",
            "180",
            "--continue-at",
            "-",
            "--output",
            str(part),
        ]
        if rate:
            cmd += ["--limit-rate", str(rate * 1000000)]
        subprocess.run(cmd + [url], check=True)
    check(
        part.stat().st_size == meta["size"] and sha(part) == meta["sha256"],
        f"SHA-256 mismatch. Inspect incomplete file {part} and move it aside before retrying.",
    )
    os.link(part, path)
    part.unlink()


def load_header(path, meta):
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        check(size == meta["header"], f"Wrong header length in {path.name}")
        header = f.read(size)
    check(
        hashlib.sha256(header).hexdigest() == meta["header_sha256"],
        f"Unrecognized tensor layout in {path.name}",
    )
    items = {}
    for key, value in json.loads(header).items():
        if not key.startswith("language_model."):
            continue
        a, b = value["data_offsets"]
        check(0 <= a < b <= meta["size"] - 8 - size, f"Bad tensor bounds {key}")
        items[key[15:]] = [str(path), 8 + size + a, b - a]
    return items


def inventory(root, fetch=False, rate=50, full=False):
    missing = []
    for name, meta in FILES.items():
        check(Path(name).name == name, "Invalid filename")
        f = root / name
        if not f.is_file():
            missing.append(name)
        else:
            check(
                f.stat().st_size == meta["size"],
                f"Unexpected file size for {name}. Existing files will not be overwritten.",
            )
    if missing:
        size = sum(FILES[n]["size"] for n in missing)
        check(
            fetch,
            f"{len(missing)} missing files ({size / GIB:.2f} GiB) under {root}. Use ./ds1214 deploy or --model DIR.",
        )
        root.mkdir(parents=True, exist_ok=True)
        left = size
        for n in missing:
            part = root / (n + ".ds1214.part")
            if part.is_file():
                left -= min(part.stat().st_size, FILES[n]["size"])
        check(
            shutil.disk_usage(root).free >= left + 4 * GIB,
            f"Need {left / GIB + 4:.2f} GiB free at {root}",
        )
        for i, name in enumerate(missing, 1):
            print(f"Downloading {i}/{len(missing)} {name}", flush=True)
            download(root / name, name, FILES[name], rate)
    result = {"tables": {}, "spec": {}}
    for name, meta in FILES.items():
        path = root / name
        if name not in missing and (full or "header" not in meta):
            if full:
                print("Checking SHA-256", name, flush=True)
            check(sha(path) == meta["sha256"], f"SHA-256 mismatch {name}")
        if "header" in meta:
            for k, item in load_header(path, meta).items():
                group = "spec" if k.startswith("mtp.") else "tables"
                check(k not in result[group], f"Duplicate {k}")
                result[group][k] = item
    return result


def prepare(weights, cache, packer):
    for group, count, layer in [("tables", 40, "layers."), ("spec", 3, "mtp.")]:
        folder = cache / group
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            pref = layer + str(i)
            names = [prefix + str(i) for prefix in ("wo", "ws", "bias")]

            def valid(name, dest=folder, group=group):
                return (dest / name).is_file() and sha(dest / name) == LOCK["derived"][
                    group + "/" + name
                ]

            if all(valid(n) for n in names):
                continue
            print("Preparing", pref, flush=True)
            with tempfile.TemporaryDirectory(dir=folder) as td:
                temp = Path(td)
                path, offset, size = weights[group][pref + ".attn.wo_a.weight"]
                check(size == 67108864, "Invalid projection")
                subprocess.run(
                    [packer, path, str(offset), temp / names[0], temp / names[1]],
                    check=True,
                )
                path, offset, size = weights[group][pref + ".ffn.gate.bias"]
                with open(path, "rb") as f:
                    f.seek(offset)
                    data = bytearray(f.read(size))
                for j in LOCK["sinks"].get(pref, []):
                    v = struct.unpack_from("<f", data, 4 * j)[0]
                    struct.pack_into("<f", data, 4 * j, v - 10000.0)
                (temp / names[2]).write_bytes(data)
                for name in names:
                    check(valid(name, temp), f"Derived tensor mismatch {pref} {name}")
                    (temp / name).replace(folder / name)


def stage(session, cache, weights):
    for f in (ROOT / "src").iterdir():
        if f.name != "spec" and (f.is_dir() or f.suffix == ".metal"):
            (session / f.name).symlink_to(f)
    (session / "plan.json").symlink_to(CONFIG / "plan.json")
    for key, items in weights.items():
        folder = session / key
        folder.mkdir()
        (folder / "weights.json").write_text(json.dumps(items))
        if key == "spec":
            for f in (ROOT / "src/spec").iterdir():
                (folder / f.name).symlink_to(f)
        for rel in LOCK["derived"]:
            if rel.startswith(key + "/"):
                (session / rel).symlink_to(cache / rel)
