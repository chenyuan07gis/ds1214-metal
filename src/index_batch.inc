// The high-water mark excludes every staged row, even if later committed.
// A single-row pass may append raw keys without refreshing this cache.
u decodedTo[21] = {};
void invalidateKeys() { fill_n(decodedTo, 21, 0u); }
void indexBatch(int i, u start, u n, const Paths &paths) {
  u ratio = i < 20 ? 2 : 1;
  if ((start + 1) / ratio <= 16384 || n == 1) {
    for (u j = 0; j < n; j++)
      index41(i, start + j, j);
    return;
  }
  S ix = prefix(i) + "attn.indexer.";
  u meta[6 * 32], select[3 * 32], coarse[3 * 32], maxWidth = 0;
  B z = tmp("zero"), scores = tmp("rowScores", 131072 * 32 * 4);
  for (u j = 0; j < n; j++) {
    u pos = start + paths.depth[j], total = (pos + 1) / ratio, width = i > 20 ? 16384 : total;
    maxWidth = max(width, maxWidth);
    array<u, 6> shape = {32, total, width, pos, ratio, paths.extra(start, j, ratio)};
    array<u, 3> params = {width, 512, i > 20 ? 2u : 0u}, blocks = {(total + 7) / 8, 2048, 1};
    memcpy(meta + 6 * j, shape.data(), 24);
    memcpy(select + 3 * j, params.data(), 12);
    memcpy(coarse + 3 * j, blocks.data(), 12);
    index41(i, pos, j, true, int(paths.depth[j]) - 1, paths.extra(start, j, ratio));
    go("F45", 1280, 256, {{tmp("qr"), 2560ull * j}, {tmp("ia"), 2560ull * j}});
  }
  tiled(n, 16, kernel(46, n), 32768, 256,
        {tmp("ia"), weight(ix + "wq_b.weight"), weight(ix + "wq_b.scales"), z, z, z, z, tmp("iq"),
         tmp("ignore")},
        {2560, 0, 0, 0, 0, 0, 0, 8192, 0});
  for (u j = 0; j < n; j++) {
    go("F47", 512, 256,
       {{tmp("iq"), 8192ull * j},
        trig(false, true, start + paths.depth[j]),
        trig(true, true, start + paths.depth[j]),
        {tmp("rqi"), 8192ull * j}});
    go("indexWeights", 8192, 256,
       {{tmp("xn"), 10240ull * j}, weight(ix + "weights_proj.weight"), {tmp("iwb"), 128ull * j}});
  }
  go("quantIndex", 4096 * n, 256, {tmp("rqi"), tmp("iq4")});
  B lookup = keys;
  bool cached = strategy.fast & KeyCache;
  if (cached) {
    int source = min(20, i);
    lookup = tmp("expandedKeys" + to_string(source), 131072 * 512ull);
    if (i <= 20) {
      u from = min(decodedTo[i], start / ratio);
      u stop = (start + paths.trunk) / ratio + n - paths.trunk;
      require(stop <= 131072 && U(stop) * 68 <= keys.length, "expanded key range");
      if (stop > from)
        go("expandKeys", 128 * (stop - from), 128, {{keys, U(from) * 68}, {lookup, U(from) * 512}});
      decodedTo[i] = start / ratio;
    }
  }
  go(cached ? "cachedScore" : "batchScore", ((maxWidth + 7) / 8) * 128, 128,
     {tmp("iq4"), lookup, tmp("iwb"), tmp("cand"), scalarBytes(meta, n * 24), scores}, n);
  A params = scalarBytes(select, n * 12);
  if ((strategy.fast & SplitRanks) && i <= 20) {
    auto hist = tmp("histograms", 32 * 8192 * 4), threshold = tmp("thresholds");
    for (u k : {0u, 1u}) {
      auto digit = ints({k});
      go("countRanks", 32 * 256, 256, {scores, params, hist, threshold, digit}, n);
      go("selectDigit", 256 * n, 256, {hist, params, threshold, digit});
    }
    go("collectRanks", 1024, 1024, {scores, tmp("cand"), tmp("ci"), params, threshold}, n);
  } else
    go("batchSelect", 1024, 1024, {scores, tmp("cand"), tmp("ci"), params}, n);
  if (i == 20) {
    go("reduceBatch", (maxWidth + 7) / 8, 256, {scores, tmp("max8"), scalarBytes(select, n * 12)},
       n);
    go("batchSelect", 1024, 1024, {tmp("max8"), z, tmp("cand"), scalarBytes(coarse, n * 12)}, n);
  }
}
