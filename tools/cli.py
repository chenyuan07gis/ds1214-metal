"""Single-request Apple GPU inference and repeatable warm-cache measurements."""

import argparse
import fcntl
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from model import (
    FILES,
    GIB,
    LOCK,
    ROOT,
    check,
    inventory,
    prepare,
    sha,
    stage,
)

SRC = ROOT / "src"
LOCAL = ROOT / ".local"
DEFAULT = Path.home() / "AI/models" / LOCK["repo"].split("/")[-1]


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def memory():
    page = os.sysconf("SC_PAGE_SIZE")
    counts = dict(re.findall(r"^([^:]+):\s+(\d+)\.", output("vm_stat"), re.MULTILINE))
    return (
        page
        * sum(
            int(counts[k])
            for k in ("Pages free", "File-backed pages", "Pages speculative")
        )
        / GIB
    )


def wait_for_memory():
    # macOS may still be retiring a previous 191 GiB Metal residency set.
    for step in range(16):
        available = memory()
        if available >= 202:
            return
        if step == 0:
            print(
                f"Waiting up to 30 s for Metal allocations to retire ({available:.1f} GiB available).",
                file=sys.stderr,
                flush=True,
            )
        if step < 15:
            time.sleep(2)
    raise ValueError(
        f"Only {available:.1f} GiB estimated free or reclaimable. Close other large models and retry."
    )


def hardware():
    check(
        platform.system() == "Darwin" and platform.machine() == "arm64",
        "Requires native Apple Silicon macOS",
    )
    ram = int(output("sysctl", "-n", "hw.memsize")) / GIB
    chip = output("sysctl", "-n", "machdep.cpu.brand_string")
    print(
        f"{chip} / {ram:.0f} GiB / macOS {platform.mac_ver()[0]} / estimated available {memory():.1f} GiB",
        flush=True,
    )
    check(ram >= 256, "Tested profile needs a 256 GiB or larger machine")
    if chip != "Apple M5 Ultra":
        print("Warning: Only M5 Ultra has been measured.", file=sys.stderr)
    return {
        "chip": chip,
        "ram_gib": ram,
        "os": platform.mac_ver()[0],
        "clang": output("xcrun", "clang++", "--version").splitlines()[0],
    }


def build(test=False):
    files = sorted(f for f in SRC.rglob("*") if f.is_file())
    key = [sha(f) for f in files] + [output("xcrun", "clang++", "--version")]
    targets = {"engine": "parallel.mm", "pack": "pack.cpp", "metalcheck": "test.mm"}
    if test:
        targets.update(probe="cohort_test.mm", dispatch="cohort_dispatch.mm")
    stamp = LOCAL / "build.json"
    if (
        not test
        and stamp.exists()
        and json.loads(stamp.read_text()) == key
        and all((LOCAL / g).is_file() for g in targets)
    ):
        return
    # An interrupted rebuild must not retain a successful stamp.
    stamp.unlink(missing_ok=True)
    print("Building native executables and compiling Metal source...", flush=True)
    for name, source in targets.items():
        args = ["xcrun", "clang++", "-O3", "-std=c++17"]
        if source.endswith(".mm"):
            args += ["-fobjc-arc", "-framework", "Foundation", "-framework", "Metal"]
        subprocess.run(args + [SRC / source, "-o", LOCAL / name], check=True)
    subprocess.run(
        [LOCAL / "metalcheck"] + [f for f in files if f.suffix == ".metal"], check=True
    )
    if test:
        for name in ("probe", "dispatch"):
            subprocess.run([LOCAL / name], cwd=SRC, check=True)
    stamp.write_text(json.dumps(key))


def summarize(log, count):
    pre = re.search(r"cold prefill (\d+) tokens ([\d.]+) sec", log)
    rows = re.findall(r"^generated (\d+) time ([\d.]+) eos ([01])$", log, re.MULTILINE)
    check(
        pre and len(rows) == count + 1 and "all samples matched" in log,
        "Incomplete benchmark",
    )
    tokens = int(rows[0][0])
    times = [float(t) for _, t, _ in rows]
    check(tokens > 0 and all(t > 0 for t in times), "No timed tokens")
    check(
        all(int(n) == tokens and eos == rows[0][2] for n, _, eos in rows),
        "Inconsistent outputs",
    )
    rates = [tokens / t for t in times[1:]]
    return {
        "context": int(pre[1]),
        "prefill_seconds": float(pre[2]),
        "timed_tokens_per_run": tokens,
        "eos": rows[0][2] == "1",
        "warmup_seconds": times[0],
        "seconds": times[1:],
        "tokens_per_second": rates,
        "pooled_tps": tokens * count / sum(times[1:]),
        "median_tps": statistics.median(rates),
    }


def helper():
    uv = shutil.which("uv")
    if uv:
        cmd = [
            uv,
            "run",
            "--quiet",
            "--no-project",
            "--python",
            "3.11",
            "--with",
            "tokenizers==0.23.3",
            "--with",
            "numpy==2.3.5",
            "python",
        ]
    else:
        py = LOCAL / "tokenizer/bin/python"
        if not py.exists():
            subprocess.run(
                [sys.executable, "-m", "venv", LOCAL / "tokenizer"], check=True
            )
        if subprocess.run(
            [
                py,
                "-c",
                "import numpy,tokenizers;assert tokenizers.__version__=='0.23.3'",
            ],
            check=False,
            stderr=subprocess.DEVNULL,
        ).returncode:
            subprocess.run(
                [py, "-m", "pip", "install", "tokenizers==0.23.3", "numpy>=1.26,<3"],
                check=True,
                stdout=sys.stderr,
            )
        cmd = [py]
    return cmd


def tokenize(mode, root, text):
    cmd = helper()
    return subprocess.run(
        cmd + ["-B", ROOT / "tools/text.py", mode, root / "tokenizer.json"],
        input=text,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def execute(args, root, weights, cache, info):
    bench = args.action != "ask"
    with tempfile.TemporaryDirectory(dir=LOCAL) as td:
        session = Path(td)
        stage(session, cache, weights)
        cmd = [
            LOCAL / "engine",
            "bench" if bench else "ask",
            str(args.runs),
            str(args.limit),
            str(args.draft_cut),
            str(args.matrix_min),
            "input",
        ]
        data = args.prompt.read_bytes() if args.prompt else sys.stdin.buffer.read()
        check(data.strip(), "Empty input")
        ids = tokenize("input", root, data)
        (session / "input").write_bytes(ids)
        subprocess.run(
            helper() + ["-B", ROOT / "tools/engram.py", root, session / "tables"],
            check=True,
        )
        wait_for_memory()
        start = time.monotonic()
        lines = []
        with subprocess.Popen(
            cmd, cwd=session, text=True, stdout=subprocess.PIPE
        ) as proc:
            for line in proc.stdout:
                lines.append(line)
                if line.startswith("layer ") and int(line.split()[1]) % 5 == 4:
                    print(
                        f"Loaded {int(line.split()[1]) + 1}/40 layers",
                        file=sys.stderr,
                        flush=True,
                    )
                if not line.startswith(
                    ("layer ", "width ", "branches ", "deep rounds ")
                ):
                    print(line.strip(), file=sys.stderr, flush=True)
            check(
                proc.wait() == 0,
                f"Engine exited {proc.returncode}. No performance result accepted.",
            )
        if not bench:
            visible = (session / "response.ids").read_bytes()
            check(visible.strip(), "No complete visible answer. Try a larger --limit.")
            sys.__stdout__.buffer.write(tokenize("output", root, visible))
            return
        report = summarize("".join(lines), args.runs)
        report.update(
            hardware=info,
            revision=LOCK["revision"],
            model=LOCK["repo"],
            draft_cut=args.draft_cut,
            matrix_min=args.matrix_min,
            wall_seconds=time.monotonic() - start,
            temperature=0,
            engine_sha256=sha(LOCAL / "engine"),
        )
        report["reached_100_tps"] = report["pooled_tps"] >= 100
        result = LOCAL / ("bench-" + str(time.time_ns()) + ".json")
        result.write_text(json.dumps(report, indent=2) + "\n")
        print(
            f"OUTPUT MATCH  {report['context']} cached tokens / {args.runs} measured runs / {report['pooled_tps']:.2f} token/s pooled / {report['median_tps']:.2f} median"
        )
        print(
            "Throughput goal 100 token/s:",
            "met" if report["reached_100_tps"] else "not met",
        )
    print(f"Report: {result}")


def main():
    parser = argparse.ArgumentParser(
        description="DS1214 Metal. Default deploy downloads missing weights (~477 GiB for a new installation)."
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="deploy",
        choices=[
            "deploy",
            "doctor",
            "prepare",
            "verify",
            "bench",
            "ask",
            "test",
        ],
    )
    parser.add_argument(
        "--model", type=Path, default=os.environ.get("DS1214_MODEL", DEFAULT)
    )
    parser.add_argument(
        "--rate",
        type=int,
        default=50,
        help="Download cap in decimal MB/s, 0 for unlimited",
    )
    parser.add_argument("--offline", action="store_true", help="Disable downloads")
    parser.add_argument("--draft-cut", type=float, default=0.4)
    parser.add_argument("--matrix-min", type=int, choices=(0, 3, 4, 5, 6), default=0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument(
        "--prompt", type=Path, help="Read your own local UTF-8 file instead of stdin"
    )
    args = parser.parse_args()
    if args.action in ("ask", "bench", "deploy"):
        if not args.prompt and sys.stdin.isatty():
            args.prompt = Path(input("Local UTF-8 prompt file: ").strip()).expanduser()
        if args.prompt and (
            not args.prompt.is_file() or not args.prompt.stat().st_size
        ):
            parser.error("Provide a nonempty local input file")
    check(
        1 <= args.runs <= 20
        and 2 <= args.limit <= 4088
        and 0 < args.draft_cut <= 1
        and args.rate >= 0,
        "Invalid runs, limit, threshold or rate",
    )
    if args.offline:
        os.environ.update(UV_OFFLINE="1", PIP_NO_INDEX="1")
    root = args.model.expanduser().resolve()
    if args.action == "ask":
        sys.stdout = sys.stderr
    info = hardware()

    missing = sum(m["size"] for n, m in FILES.items() if not (root / n).is_file())
    print(
        f"Model directory {root}\nMissing {missing / GIB:.2f} GiB. Project disk free {shutil.disk_usage(ROOT).free / GIB:.1f} GiB.",
        flush=True,
    )
    if args.action == "doctor":
        if memory() < 202:
            print("Insufficient free + reclaimable memory for inference now.")
        if missing:
            print("Use deploy to fetch missing files or pass --model DIR.")
        return
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    with (LOCAL / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "test":
            build(True)
            subprocess.run(
                [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
                check=True,
            )
            return
        if args.action == "verify":
            inventory(root, full=True)
            print("Verification passed.")
            return
        check(
            shutil.disk_usage(ROOT).free >= 4 * GIB,
            "Allow 4 GiB for local derived buffers and builds",
        )
        build()
        weights = inventory(
            root, fetch=args.action == "deploy" and not args.offline, rate=args.rate
        )
        cache = LOCAL / "derived"
        prepare(weights, cache, LOCAL / "pack")
        if args.action != "prepare":
            execute(args, root, weights, cache, info)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except BlockingIOError:
        sys.exit("Another instance is already running.")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"ds1214: {exc}")
