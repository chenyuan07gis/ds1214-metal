# Run locally

Use a native arm64 macOS terminal with Apple Command Line Tools installed. The target is a Mac Studio with an M5 Ultra and 256 GiB of unified memory. Allow at least 202 GiB of available or reclaimable memory before inference. Other chips are unverified.

## Fresh deployment

Reserve 500 GiB on a local SSD. The first deployment fetches about 477 GiB from the upstream checkpoint pinned in [model.lock.json](../config/model.lock.json). The default location is the checkpoint name under `~/AI/models/`. The default download cap is 50 decimal MB/s. Repeat the same command to resume an interrupted download.

```sh
git clone --depth 1 https://github.com/chenyuan07gis/ds1214-metal.git
cd ds1214-metal
./ds1214 doctor
./ds1214 deploy --prompt "$HOME/input.txt"
```

Supply your own nonempty UTF-8 file. You can also launch **Run Benchmark.command** and choose the file in Finder. The engine builds locally. The tokenizer and table generator use Python with tokenizers and NumPy. Install uv for the pinned Python 3.11 environment, or let the launcher create a local virtual environment with system Python and pip.

## Existing checkpoint

Set the path to the directory containing the exact pinned shards, tokenizer and configuration. The full hash check reads the entire checkpoint. Once Python dependencies are cached, add `--offline` to disable downloads.

```sh
export DS1214_MODEL="/absolute/path/to/checkpoint"
./ds1214 verify
./ds1214 prepare --offline
./ds1214 bench --offline --prompt "$HOME/input.txt" --runs 3 --limit 2048
./ds1214 ask --offline --prompt "$HOME/input.txt"
```

The launcher resolves relative file paths from the checkout root. Both commands also accept standard input. The chat template uses a single user message with high reasoning effort. Allow room for reasoning when setting the generation limit (2–4,088 tokens). The input limit after formatting is 125,000 tokens.

## Read the measurements

Check the actual context length before interpreting a long-context result. Divide the input token count by prefill seconds for cold prefill throughput. The engine captures the resulting state in memory and restores it before each repetition. It discards the warm-up timing and compares generated token sequences against that run. Pooled speed divides all timed tokens by total measured decoding time. It includes reasoning and excludes loading, prefill and the seed token.

The 100 token/s goal depends on draft acceptance and hardware conditions. Repeatability does not establish equivalence to the upstream checkpoint. Evaluate accuracy separately on your own tasks.

Measurements and build products stay under `.local/`. Session files can contain token IDs until cleanup. A forced termination may leave these files behind. Keep your inputs outside the repository.
