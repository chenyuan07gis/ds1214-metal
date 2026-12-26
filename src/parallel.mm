// Native speculative single-stream driver for the pinned DS1214 weights.
#include "runner.mm"
#include <array>
#include <optional>
using History = array<U, 3>;
constexpr u vocab = 129280;
constexpr u span = 128, kvbytes = 528;
B spec(S key) { return localTable("../spec/" + key); }
#include "wide_tiles.inc"
void rotary(u pos) {
  tableStart = -1;
  int start = pos ? pos - 1 : 0;
  for (int k = 0; k < 4; k++) {
    B dst = tmp("table" + to_string(k), 80 * 128);
    for (int j = 0; j < 80; j++) {
      A src = trig(k % 2, k / 2, start + j);
      memcpy((char *)dst.contents + 128 * j, src.b.contents, 128);
    }
  }
  tableStart = start;
}
S kernel(int id, u n) {
  if (n > 6)
    n = 16;
  return n == 1 ? "F" + to_string(id) : "B" + to_string(id) + "_" + to_string(n);
}
struct Request {
  u pos;
  History hist;
};
#include "branch.inc"
#include "hints.inc"
struct Block {
  Paths paths;
  u picked = 0;
  // Copy one selected leaf back into the chronological prefix. All
  // mutations happen only after GPU completion, before the next proposal.
  void promote(u leaf) {
    require(leaf >= paths.trunk && leaf < n && !picked, "invalid leaf");
    picked = leaf;
    u d = paths.depth[leaf];
    auto moveRow = [&](B buffer, u from, u to, u stride) {
      require(U(from + 1) * stride <= buffer.length && U(to + 1) * stride <= buffer.length,
              "leaf buffer");
      auto bytes = (char *)buffer.contents;
      memcpy(bytes + to * stride, bytes + from * stride, stride);
    };
    for (int i = 0; i < 40; i++)
      moveRow(cache(i, 1), 128 + leaf, 128 + d, 528);
    for (int i : {2, 8, 14, 20}) {
      u ratio = i == 20 ? 1 : 2;
      auto slot = paths.extra(start, leaf, ratio);
      if (slot) {
        u dst = (start + d + 1) / ratio - 1;
        moveRow(cache(i, 2), slot, dst, 288);
        moveRow(cache(i, 3), slot, dst, 68);
      } else {
        for (int k : {4, 5})
          memcpy(pending(i, k, d).contents, pending(i, k, leaf).contents, 2048);
      }
    }
    moveRow(tmp("tap"), leaf, d, 30720);
    hist[d + 1] = hist[leaf + 1];
  }

  u n, start;
  History hist[33];
  vector<u> ids;
  vector<u> top;
  Block(const Request &request, const vector<u> &input, const vector<u> &forks = {})
      : paths(input.size(), forks), n(input.size()), start(request.pos), ids(input) {
    require((n >= 1 && n <= 6) || n == 16 || n == 32, "block width");
    hist[0] = request.hist;
    auto map = (U *)localTable("token_map").contents;
    for (u j = 0; j < n; j++) {
      require(ids[j] < vocab, "input id");
      auto d = paths.depth[j];
      hist[j + 1] = {hist[d][1], hist[d][2], map[ids[j]]};
    }
  }
  void commit(Request &request, u keep) {
    require(keep >= 1 && keep <= paths.trunk && (!picked || paths.depth[picked] + 1 == keep) &&
                request.pos == start,
            "invalid commit prefix");
    u dst = start % span;
    u left = min(keep, span - dst);
    for (int i = 0; i < 40; i++) {
      char *ring = (char *)cache(i, 1).contents;
      memcpy(ring + dst * kvbytes, ring + span * kvbytes, left * kvbytes);
      if (left < keep)
        memcpy(ring, ring + (span + left) * kvbytes, (keep - left) * kvbytes);
    }
    // Compression rows are append-only. Truncation is a logical high-water mark:
    // every read is bounded by floor(pos/ratio) and rewrites the next complete pair.
    if ((start + keep) % 2)
      for (int i : {2, 8, 14})
        for (int j : {4, 5})
          memcpy(cache(i, j).contents, pending(i, j, keep - 1).contents, 2048);
    request.hist = hist[keep];
    request.pos += keep;
  }
};
void prepareBatch(const vector<u> &ids) {
  for (u j = 0; j < ids.size(); j++)
    go("prepare", 20480, 256,
       {{weight("embed.weight"), U(ids[j]) * 10240},
        {tmp("state"), 40960ull * j},
        {tmp("pre"), 96ull * j}});
}
void embedBatch(const Block &b, int i) {
  u n = b.n;
  int layerId = i == 1 ? 0 : 1;
  S p = prefix(i) + "engram.";
  auto mult = (U *)localTable("multipliers").contents + 4 * layerId;
  auto prime = (U *)localTable("primes").contents + 24 * layerId;
  auto offsets = (U *)localTable("offsets").contents + 24 * layerId;
  U index[32 * 24];
  B rows = tmp(p + "batchrows", 32 * 6144), sc = tmp(p + "batchscales", 32 * 192);
  for (u r = 0; r < n; r++) {
    U h = mult[0] * b.hist[r + 1][2];
    for (int j = 0; j < 3; j++) {
      h ^= mult[j + 1] * b.hist[b.paths.depth[r]][2 - j];
      for (int k = j * 8; k < j * 8 + 8; k++)
        index[r * 24 + k] = h % prime[k] + offsets[k];
    }
  }
  NSArray *entry = weights[str(p + "embed.weight")], *scale = weights[str(p + "embed.scales")];
  int fd = getfd(entry[0]), fs = getfd(scale[0]);
  U base = [entry[1] unsignedLongLongValue], bias = [scale[1] unsignedLongLongValue];
  auto ids = index;
  dispatch_apply(n * 48, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
    int k = int(j / 2);
    if (j & 1)
      require(pread(fs, (char *)sc.contents + 8 * k, 8, bias + 8 * ids[k]) == 8, "scale");
    else
      require(pread(fd, (char *)rows.contents + 256 * k, 256, base + 256 * ids[k]) == 256, "row");
  });
  go("rows8", 6144 * n, 256, {rows, sc, tmp("emb")});
  for (u j = 0; j < n; j++)
    go("F18", 6144, 256, {{tmp("emb"), 12288ull * j}, {tmp("e8"), 12288ull * j}});
  tiled(n, 16, kernel(19, n), 32, 32,
        {weight(p + "wkv.weight"), weight(p + "wkv.scales"), tmp("e8"), tmp("ekv")},
        {0, 0, 12288, 51200}, 25600, 2);
  for (u j = 0; j < n; j++)
    go("inject", 4096, 1024,
       {{tmp("state"), 40960ull * j},
        {tmp("ekv"), 51200ull * j},
        weight(p + "q_weight"),
        weight(p + "k_weight"),
        {tmp("afterE"), 40960ull * j}});
}
void mixBatch(u n, S l, B h, bool post) {
  S tag = post ? "ffn" : "attn", m = l + "hc_" + tag + "_";
  B coef = tmp("coeff");
  go(post ? "B9" : "B0", 5120, 64,
     {h,
      weight(m + "fn"),
      post ? tmp("att") : tmp("zero"),
      {coef, 16},
      {coef, 32},
      post ? coef : tmp("pre"),
      tmp("partial"),
      tmp("hout"),
      tmp("xpre")},
     n);
  go("F1", 6144, 1024,
     {tmp("partial"), tmp("xpre"), weight(l + tag + "_norm.weight"), weight(m + "scale"),
      weight(m + "base"), f32(1.e-20f), f32(1.e-6f), coef, tmp("xn"), tmp("xq")},
     n);
}
void finishBatch(u n) {
  auto coef = tmp("coeff");
  go("B17", 20480, 256, {tmp("ff"), tmp("hout"), {coef, 16}, {coef, 32}, tmp("state")}, n);
  swap(buf["pre"], buf["coeff"]);
}
enum LaneMode {
  CompactQO = 1,
  CompactQB = 2,
  LaneUp = 4,
  LaneDown = 8,
  BalanceUp = 16,
  BalanceDown = 32
};
int laneMode = 0;
#include "cohort.inc"
int minGroup = 0, indirect = 0, projections = 3;
#include "phase.inc"
bool sorted = true;
void experts(u n, int i) {
  S f = prefix(i) + "ffn.", e = f + "experts.", s = f + "shared_experts.", t = layout[i];
  B z = tmp("zero");
  tiled(n, 16, kernel(11, n), 49152, 256,
        {tmp("xn"), weight(f + "gate.weight"), f32(1.f), tmp("log"), tmp("xg")},
        {10240, 0, 0, 1536, 10240});
  go("select6" + t, 32 * n, 32,
     {tmp("log"), localTable("bias" + to_string(i)), f32(1.5f), tmp("idx"), tmp("rw")});
  bool pair = pairAt(i, n), fused = fuseAt(i, n);
  bool narrow =
      sorted && n >= 2 && n <= 6 && reuseMode == 3 && contractMode == 3 && sharedMode == 2;
  bool up3 = narrow && t == "333" && (laneMode & LaneUp);
  bool down3 = narrow && t == "333" && (laneMode & LaneDown);
  bool up2 = narrow && t == "222" && fused && (laneMode & BalanceUp);
  bool down2 = narrow && t == "222" && fused && (laneMode & BalanceDown);
  // When only one projection is paired, the second part of the plan
  // still contains the original sorted order for the other projection.
  bool usePairs = pair || up3 || down3;
  bool multi = minGroup > 0 && n >= u(minGroup) && up2 && !down2;
  bool matrixUp = multi && (projections & 1);
  bool matrixDown = multi && (projections & 2);
  optional<ExpertGroups> dense;
  if (multi) {
    dense.emplace(n * 6, minGroup, indirect);
    dense->sortRoutes(tmp("idx"), tmp("order"));
  } else if (sorted)
    go(usePairs ? "pairRoutes" : "groupRoutes", 6 * n, 64,
       {tmp("idx"), ints({6 * n}), tmp("order")});
  boundary("route");
  initializer_list<A> args = {tmp("idx"),
                              tmp("rw"),
                              f32(10.f),
                              tmp("xg"),
                              weight(e + "w1.weight"),
                              weight(e + "w1.scales"),
                              weight(e + "w1.biases"),
                              weight(e + "w3.weight"),
                              weight(e + "w3.scales"),
                              weight(e + "w3.biases"),
                              tmp("hq")};
  bool grouped = (strategy.fast & GroupedExperts) && fused && t != "333" && !up2;
  if (sorted) {
    auto a = args.begin();
    bool layout2 = up2 || up3;
    go((matrixUp                 ? "residualUp"
        : up3                    ? "lane2Up"
        : up2                    ? "balanceUp"
        : grouped                ? "groupedUp"
        : fused                  ? "fusedUp"
        : pair && reuseMode != 4 ? "reuseUp"
                                 : "batchUp") +
           t,
       layout2   ? 3072 * n
       : grouped ? 256 * 72
                 : 1536 * n,
       layout2 ? 512 : 256,
       {a[0],
        a[1],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7],
        a[8],
        a[9],
        a[10],
        {matrixUp ? dense->other : tmp("order"),
         usePairs && !up3 && (!pair || reuseMode == 4) ? max(288ull, U(n) * 48) : 0ull}},
       up2       ? 36
       : grouped ? n * 6
                 : 72);
  } else
    go("expand6" + t, 1536 * n, 256, args, 72);
  if (matrixUp) {
    auto a = args.begin();
    dense->up(a[1].b, a[3].b, a[4].b, a[5].b, a[6].b, a[7].b, a[8].b, a[9].b, a[10].b);
  }
  boundary("up");
  auto &m = tiles[i];
  if (n > 6) {
    require(sharedMode == 2 && contractMode == 3 && sorted && projMode == 1, "wide configuration");
    go("wideUp", 18432, 128,
       {tmp("xg"), m[0].codes, m[0].scale, m[2].codes, m[2].scale, tmp("sg"), tmp("su")}, n / 16);
  } else if (sharedMode)
    go("tileUp" + to_string(sharedMode), 18432, 128,
       {tmp("xg"), m[0].codes, m[0].scale, m[2].codes, m[2].scale, tmp("sg"), tmp("su"),
        ints({n})});
  else
    go(kernel(13, n), 18432, 128,
       {tmp("xg"), weight(s + "w1.weight"), weight(s + "w1.scales"), z, weight(s + "w3.weight"),
        weight(s + "w3.scales"), z, tmp("sg"), tmp("su")});
  go("F14", 2304, 32, {tmp("sg"), tmp("su"), f32(10.f), tmp("sh")}, n);
  boundary("shared");
  // Modes 0 and 3 use the same per-route dot. Mode 3 reads its
  // contributions from the shared output tile, removing joinRoutes.
  // 1 reduces locally, 2 stripes four outputs, 4 uses the older paired dot.
  int down = sorted && sharedMode ? contractMode : 0;
  bool merge = down >= 2;
  if (down == 1) {
    go("compactDown" + t, 192 * 1280, 192,
       {tmp("hq"), tmp("idx"), weight(e + "w2.weight"), weight(e + "w2.scales"),
        weight(e + "w2.biases"), tmp("part")},
       n);
  } else if (down == 2) {
    go("stripeDown" + t, 1536 * n, 256,
       {tmp("hq"),
        tmp("idx"),
        weight(e + "w2.weight"),
        weight(e + "w2.scales"),
        weight(e + "w2.biases"),
        tmp("terms"),
        {tmp("order"), pair ? max(288ull, U(n) * 48) : 0ull}},
       160);
  } else if (sorted) {
    bool transpose = grouped && down != 4 && !down2;
    go((down3                ? "lane2Down"
        : down2              ? "balanceDown"
        : transpose          ? "groupedDown"
        : fused && down != 4 ? "fusedDown"
        : pair               ? "reuseDown"
                             : "batchDown") +
           t,
       transpose ? 256 * 160 : 1536 * n, 256,
       {tmp("hq"),
        tmp("idx"),
        weight(e + "w2.weight"),
        weight(e + "w2.scales"),
        weight(e + "w2.biases"),
        tmp("terms"),
        {matrixDown ? dense->other : tmp("order"), usePairs && !down3 && !pair ? 288ull : 0ull}},
       transpose    ? n * 6
       : t == "333" ? 320
                    : 160);
    if (!merge)
      go("joinRoutes", 5120, 256, {tmp("terms"), tmp("part")}, n);
  } else
    go("contract6" + t, 192 * n, 192,
       {tmp("hq"), tmp("idx"), weight(e + "w2.weight"), weight(e + "w2.scales"),
        weight(e + "w2.biases"), tmp("part")},
       t == "333" ? 2560 : 1280);
  if (matrixDown)
    dense->down(tmp("hq"), weight(e + "w2.weight"), weight(e + "w2.scales"),
                weight(e + "w2.biases"), tmp("terms"));
  boundary("down");
  if (n > 6)
    go("wideDown", 20480, 128, {tmp("sh"), m[1].codes, m[1].scale, tmp("terms"), tmp("ff")},
       n / 16);
  else if (sharedMode)
    go((merge ? "mergeDown" : "tileDown") + to_string(sharedMode), 20480, 128,
       {tmp("sh"), m[1].codes, m[1].scale, merge ? tmp("terms") : tmp("part"), tmp("ff"),
        ints({n})});
  else
    go(kernel(16, n), 20480, 128,
       {tmp("sh"), tmp("part"), weight(s + "w2.weight"), weight(s + "w2.scales"), z, tmp("ff")});
  boundary("shared");
}
void decide(u n, A scores, A bias, u mode, A result, A confidence) {
  if (!(strategy.fast & TiledVotes) || mode == 2) {
    go("greedy", 1024 * n, 1024, {scores, bias, ints({mode}), result, confidence});
    return;
  }
  auto scratch = tmp("votes");
  auto flags = ints({mode});
  go("voteTiles", 253 * 256, 256, {scores, bias, flags, scratch}, n);
  go("voteFinal", 256 * n, 256, {scratch, flags, result, confidence});
}
void headBatch(u n, S norm) {
  for (u r = 0; r < n; r++) {
    go("mergeHC", 5120, 256,
       {{tmp("state"), 40960ull * r}, {tmp("pre"), 96ull * r}, {tmp("hidden"), 10240ull * r}});
    go("rms", 1024, 1024,
       {{tmp("hidden"), 10240ull * r}, weight(norm), {tmp("norm"), 10240ull * r}, ints({5120})});
  }
  tiled(n, 16, kernel(783, n), 517120, 128,
        {tmp("norm"), weight("head.weight"), tmp("scoresAll", 32 * vocab * 4)},
        {10240, 0, vocab * 4});
}
#include "index_batch.inc"
void attention(u n, u pos, int layerId, bool draft, u filled = 128, const Paths *paths = nullptr) {
  int i = layerId;
  S l = draft ? "mtp." + to_string(i) + "." : prefix(i), a = l + "attn.";
  bool pooled = !draft && i >= 2;
  auto rotations = [&](bool sine) -> A {
    if (!paths || paths->n == paths->trunk)
      return trig(sine, pooled, pos);
    return tmp("treeRot" + to_string(2 * pooled + sine));
  };
  A cos = rotations(false), sin = rotations(true);
  B z = tmp("zero");
  bool compact = !draft && n >= 2 && n <= 6 && projMode == 1;
  bool qa = compact && (laneMode & CompactQO), ob = qa && n >= 4;
  bool qb = compact && n >= 4 && (laneMode & CompactQB);
  tiled(n, draft ? 16 : 8,
        n > 6             ? (draft ? "wideD2" : "V2_8")
        : draft           ? "D2"
        : qa              ? "L2_" + to_string(n) + "_2"
        : projectAt(2, n) ? "V2_" + to_string(n)
                          : kernel(2, n),
        qa ? 28672 : 14336, draft ? 256 : 64,
        {tmp("xq"), weight(a + "wq_a.weight"), weight(a + "wq_a.scales"), z,
         weight(a + "wkv.weight"), weight(a + "wkv.scales"), z, tmp("qa"), tmp("kv")},
        {10240, 0, 0, 0, 0, 0, 0, 2560, 1024});
  boundary("qa_kv");
  B window = draft ? tmp("draftkv" + to_string(i)) : cache(i, 1);
  go("F3", 1024, 1024,
     {tmp("qa"),
      tmp("kv"),
      weight(a + "q_norm.weight"),
      weight(a + "kv_norm.weight"),
      cos,
      sin,
      f32(1.e-20f),
      tmp("qr"),
      tmp("qrq"),
      {window, U(draft ? filled : span) * kvbytes}},
     n);
  boundary("norm");
  tiled(n, draft ? 16 : 8,
        n > 6             ? (draft ? "wideD4" : "V4_8")
        : draft           ? "D4"
        : qb              ? "L4_" + to_string(n) + "_2"
        : projectAt(4, n) ? "V4_" + to_string(n)
                          : kernel(4, n),
        draft ? 65536
        : qb  ? 524288
              : 262144,
        64,
        {tmp("qrq"), weight(a + "wq_b.weight"), weight(a + "wq_b.scales"), z, cos, sin, tmp("q")},
        {2560, 0, 0, 0, 128, 128, 65536});
  boundary("qb");
  if (!draft &&
      (i == 2 || i == 8 || i == 14 || i == 20 || i == 24 || i == 28 || i == 32 || i == 36)) {
    indexBatch(i, pos, n, *paths);
    boundary("index");
  }
  u fields[32 * 9] = {};
  const u maxBlocks = draft ? 2 : pooled ? 5 : 1;
  for (u j = 0; j < n; j++) {
    u depth = paths ? paths->depth[j] : j;
    u p = pos + depth, slot = p % 128;
    u nw = min(p + 1, 128u), seen = (p + 1) / (i < 20 ? 2u : 1u),
      count = pooled ? min(512u, seen) : 0;
    array<u, 9> meta = {nw,
                        count,
                        depth,
                        seen,
                        (nw + count + 127) / 128,
                        paths ? paths->extra(pos, j, i < 20 ? 2 : 1) : 0,
                        512,
                        maxBlocks,
                        p < 128 ? 0u : slot + 1};
    if (draft) {
      // Preserve the checkpoint's first five predictions. Later mask
      // groups can attend earlier groups but never a future group.
      u visible = filled + min(n, 5 * (1 + j / 5));
      meta = {visible, 0, visible, 0, (visible + 127) / 128, 0, 1, 2, 0};
    }
    memcpy(fields + 9 * j, meta.data(), 36);
  }
  A meta = scalarBytes(fields, 36 * n);
  B pv = tmp("batchedPV", 32 * 5 * 32768 * 4);
  go(draft ? "D6" : "B5", 512, 256,
     {tmp("q"), window, pooled ? pool : z, draft ? tmp("consecutive") : z, tmp("ci"), meta,
      f32(0.04419417382415922f), pv, tmp("den"), tmp("bmax")},
     maxBlocks, 1, n);
  go("B6", 32768, 256,
     {pv, tmp("den"), tmp("bmax"), weight(a + "attn_sink"), meta, cos, sin, tmp("oq")}, n);
  boundary("sparse");
  S num = to_string(i);
  tiled(n, 16, kernel(7, n), 32768, 128,
        {tmp("oq"), draft ? spec("wo" + num) : localTable("wo" + num),
         draft ? spec("ws" + num) : localTable("ws" + num), tmp("wo")},
        {65536, 0, 0, 16384});
  boundary("oa");
  tiled(n, draft ? 16 : 8,
        n > 6             ? (draft ? "wideD9" : "V8_8")
        : draft           ? "D9"
        : ob              ? "L8_" + to_string(n) + "_2"
        : projectAt(8, n) ? "V8_" + to_string(n)
                          : kernel(8, n),
        draft ? 20480
        : ob  ? 81920
              : 40960,
        draft ? 128 : 64,
        {tmp("wo"), weight(a + "wo_b.weight"), weight(a + "wo_b.scales"), z, z, z, z, tmp("att"),
         tmp("ignore")},
        {16384, 0, 0, 0, 0, 0, 0, 10240, 0});
  boundary("ob");
}
bool overlap = true;
void verify(Block &b) {
  u n = b.n;
  rotary(b.start);
  if (b.paths.trunk < n) {
    require(b.start >= 32770, "branch index boundary");
    for (int k = 0; k < 4; k++) {
      B dst = tmp("treeRot" + to_string(k));
      for (u r = 0; r < n; r++) {
        A src = trig(k % 2, k / 2, b.start + b.paths.depth[r]);
        memcpy((char *)dst.contents + r * 128, (char *)src.b.contents + src.off, 128);
      }
    }
  }
  begin();
  prepareBatch(b.ids);
  id<MTLCommandBuffer> early = nil, front = nil;
  for (int i = 0; i < 40; i++) {
    B h = tmp("state");
    if (i == 1 || i == 14) {
      embedBatch(b, i);
      h = tmp("afterE");
    }
    if (i >= 37)
      go("tap", 5120, 256, {h, tmp("tap"), ints({u(i - 37)})}, n);
    mixBatch(n, prefix(i), h, false);
    boundary("mix");
    attention(n, b.start, i, false, 128, &b.paths);
    mixBatch(n, prefix(i), h, true);
    boundary("mix");
    experts(n, i);
    finishBatch(n);
    // Start layer zero before the SSD fetch for Engram 1. Keep the first
    // indexer and the following layers on the same serial command queue.
    if (!measuring && overlap && i == 0) {
      front = cb;
      [enc endEncoding];
      [front commit];
      cb = [queue41 commandBuffer];
      enc = [cb computeCommandEncoder];
    }
    if (!measuring && i == 3) {
      early = cb;
      [enc endEncoding];
      [early commit];
      cb = [queue41 commandBuffer];
      enc = [cb computeCommandEncoder];
    }
  }
  boundary("mix");
  headBatch(n, "norm.weight");
  decide(n, tmp("scoresAll"), tmp("zero"), 0, tmp("target"), tmp("ignore"));
  boundary("head");
  end();
  if (measuring)
    summarize(n);
  if (front) {
    [front waitUntilCompleted];
    require(!front.error, "front verify");
  }
  [early waitUntilCompleted];
  require(!early.error, "early verify");
  auto top = (u *)tmp("target").contents;
  b.top.assign(top, top + n);
}
void draftFFN(u i, u n) {
  S f = "mtp." + to_string(i) + ".ffn.", e = f + "experts.", s = f + "shared_experts.";
  B z = tmp("zero");
  tiled(n, 16, n == 5 ? "D12" : "wideD12", 16384, 256,
        {tmp("xn"), weight(f + "gate.weight"), f32(1.f), tmp("log"), tmp("xg")},
        {10240, 0, 0, 512, 10240});
  go("D13", 768 * n, 256,
     {tmp("log"), spec("bias" + to_string(i)), f32(1.5f), f32(10.f), tmp("xg"),
      weight(e + "w1.weight"), weight(e + "w1.scales"), z, weight(e + "w3.weight"),
      weight(e + "w3.scales"), z, tmp("hq"), tmp("idx"), tmp("rw")},
     72);
  tiled(n, 16, kernel(13, n), 18432, 128,
        {tmp("xg"), weight(s + "w1.weight"), weight(s + "w1.scales"), z, weight(s + "w3.weight"),
         weight(s + "w3.scales"), z, tmp("sg"), tmp("su")},
        {10240, 0, 0, 0, 0, 0, 0, 4608, 4608});
  go("F14", 2304, 32, {tmp("sg"), tmp("su"), f32(10.f), tmp("sh")}, n);
  go("D16", 96 * n, 96,
     {tmp("hq"), tmp("idx"), weight(e + "w2.weight"), weight(e + "w2.scales"), z, tmp("part")},
     1280);
  tiled(n, 16, kernel(16, n), 20480, 128,
        {tmp("sh"), tmp("part"), weight(s + "w2.weight"), weight(s + "w2.scales"), z, tmp("ff")},
        {4608, 20480, 0, 0, 0, 10240});
  boundary("shared");
}
void appendTile(u pos, u keep, u base) {
  // Taps stay on the GPU. Only committed hidden rows can enter the draft ring.
  B z = tmp("zero");
  for (u j = 0; j < keep; j++)
    go("quant15360", 15360, 256, {{tmp("tap"), 30720ull * (j + base)}, {tmp("tq"), 30720ull * j}});
  go("context15360", 20480, 128,
     {tmp("tq"), weight("mtp.0.main_proj.weight"), weight("mtp.0.main_proj.scales"), z, z, z, z,
      tmp("context"), tmp("ignore")});
  for (u j = 0; j < keep; j++) {
    go("rms", 1024, 1024,
       {{tmp("context"), 10240ull * j},
        weight("mtp.0.main_norm.weight"),
        tmp("main"),
        ints({5120})});
    go("quant5120", 5120, 256, {tmp("main"), {tmp("mainq"), 10240ull * j}});
  }
  for (u i = 0; i < 3; i++) {
    S a = "mtp." + to_string(i) + ".attn.";
    go("context5120", 2048, 128,
       {tmp("mainq"), weight(a + "wkv.weight"), weight(a + "wkv.scales"), z, z, z, z, tmp("ckv"),
        tmp("ignore")});
    for (u j = 0; j < keep; j++) {
      go("rmsShort", 32, 32,
         {{tmp("ckv"), 1024ull * j}, weight(a + "kv_norm.weight"), tmp("ckvn"), ints({512})});
      go("F50", 64, 256,
         {tmp("ckvn"),
          trig(false, false, pos + j),
          trig(true, false, pos + j),
          {tmp("rotated"), 1024ull * j}});
    }
    go("D5", 512, 256, {tmp("rotated"), {tmp("newkv" + to_string(i)), 528ull * base}}, keep);
  }
}

void append(u pos, u keep) {
  for (u j = 0; j < keep; j += 6)
    appendTile(pos + j, min(6u, keep - j), j);
}
void slideDraft(u start, u keep) {
  for (u i = 0; i < 3; i++) {
    S k = to_string(i);
    go("slide", 128 * 132, 256,
       {tmp("draftkv" + k), tmp("newkv" + k), tmp("work" + k), ints({keep, min(128u, start)})});
    swap(buf["draftkv" + k], buf["work" + k]);
  }
}
void draftStart(u pos, u anchor, u keep, u n = 5, array<u, 6> hint = {}) {
  rotary(pos - keep);
  begin();
  if (keep) {
    append(pos - keep, keep);
    slideDraft(pos - keep, keep);
  }
  require(n == 5 || n == 16 || n == 32, "draft count");
  vector<u> masks(n, 128799);
  masks[0] = anchor;
  prepareBatch(masks);
  for (u i = 0; i < 3; i++) {
    S l = "mtp." + to_string(i) + ".";
    mixBatch(n, l, tmp("state"), false);
    attention(n, pos, i, true, min(128u, pos));
    mixBatch(n, l, tmp("state"), true);
    draftFFN(i, n);
    finishBatch(n);
  }
  headBatch(n, "mtp.2.norm.weight");
  B prev = tmp("prev"), props = tmp("proposal"), confidence = tmp("confidence");
  *(u *)prev.contents = anchor;
  for (u j = 0; j < (n == 5 ? 5 : n - 1); j++) {
    A last = j ? A(props, 4 * (j - 1)) : A(prev);
    go("markovEmbedding", 256, 256, {last, weight("mtp.2.markov_head.embed.weight"), tmp("mark")});
    go("D58", 517120, 128, {tmp("mark"), weight("mtp.2.markov_head.head.weight"), tmp("bias")});
    if (n == 5 && ((hint[0] > j && strategy.hint != 0) || strategy.markov != 1))
      go("refineDraft", vocab, 256,
         {tmp("bias"), props, scalarBytes(hint.data(), 24), ints({j}), f32(strategy.hint),
          f32(strategy.markov)});
    bool two = n == 5 && ((branchMin > 0 && pos >= 32770) || strategy.policy == RunnerUp);
    if (n == 5 && strategy.policy >= Learned)
      go("draftTrust", 256, 256,
         {{tmp("hidden"), 10240ull * j},
          tmp("mark"),
          weight("mtp.2.confidence_head.proj.weight"),
          {tmp("trust"), 4ull * j}});
    decide(1, {tmp("scoresAll"), U(j) * 4 * vocab}, tmp("bias"), two ? 2u : 1u, {props, 4ull * j},
           {confidence, 4ull * j});
  }
  end();
}
void setup() {
  common();
  wideBuffers();
  int count = 0;
  ifstream("spec/libs") >> count;
  require(count > 0, "batch libraries");
  for (int i = 0; i < count; i++)
    library("spec/p" + to_string(i) + ".metal");
  library("spec/experts.metal");
  library("proposal.metal");
  library("confidence.metal");
  library("split_select.metal");
  library("spec/batched_index.metal");
  library("tune/pair.metal");
  library("tune/project.metal");
  library("fused/shared.metal");
  library("fused/affine.metal");
  library("cohort/matrix.metal");
  checkMatrixKernels();
  library("lanes/panel.metal");
  library("lanes/dots.metal");
  library("lanes/pack.metal");
  library("sprint/keys.metal");
  library("sprint/grouped.metal");
  NSDictionary *more =
      [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:@"spec/weights.json"]
                                      options:0
                                        error:nil];
  NSMutableDictionary *combined = [weights mutableCopy];
  [combined addEntriesFromDictionary:more];
  weights = combined;
  for (NSString *k in more) {
    S name = k.UTF8String;
    if (name.find("wo_a.") == S::npos)
      weight(name);
  }
  for (u j = 0; j < 512; j++)
    ((u *)tmp("consecutive").contents)[j] = j;
  printf("draft loaded %.2f GiB\n", gpu.currentAllocatedSize / 1073741824.);
  load(40);
}
vector<u> decode(Request req, u seed, u limit, double cut, int width, const vector<u> *prompt,
                 bool bench) {
  vector<u> out{seed};
  u leaves = 0, leafHits = 0, branched = 0;
  u keep = 0, rounds = 0, accepted = 0, proposed = 0, rejected = 0;
  u hist[33] = {}, kept[33] = {};
  u extra = 0, deep = 0;
  double draft = 0, target = 0, commit = 0, t0 = timer();
  bool eos = seed == 1;
  Hints refs;
  bool useHints = strategy.hint != 0 && width <= 5 && width;
  if (useHints)
    refs.init(prompt);
  u seen = 0, found = 0, tried = 0, matched = 0;
  u firstHits = 0, firstTrials = 0;
  while (out.size() < limit && out.back() != 1)
    @autoreleasepool {
      vector<u> inputs{out.back()};
      double a = timer();
      array<u, 6> trial{};
      if (width) {
        int active = width;
        // Fall back to the short decoder near the requested output bound.
        if (active > 5 && out.size() + active + 1 > limit)
          active = 5;
        array<u, 6> hint{};
        if (useHints) {
          while (seen < out.size())
            refs.push(out[seen++]);
          trial = hint = refs.lookup();
          found += hint[0] > 0;
        }
        draftStart(req.pos, inputs.front(), keep, active > 5 ? active + 1 : 5, hint);
        auto props = (u *)tmp("proposal").contents;
        auto conf = (float *)tmp("confidence").contents;
        double prob = 1;
        for (int j = 0; j < active && out.size() + 1 + inputs.size() <= limit; j++) {
          double q = conf[j];
          if (active <= 5 && strategy.policy == RunnerUp) {
            // Compare to the runner-up, discounting the long tail of tiny logits.
            q = 0.5 * q + 0.5 * q / max(1.e-12, q + conf[j + 5]);
          }
          if (active <= 5 && strategy.policy >= Learned) {
            double trust = ((float *)tmp("trust").contents)[j];
            require(isfinite(trust), "invalid confidence");
            if (strategy.policy == Learned)
              q = trust;
            if (strategy.policy == Blended)
              q = 0.5 * (trust + q);
          }
          prob *= q;
          if (j && prob < cut)
            break;
          inputs.push_back(props[j]);
          // In fixed wide tests the target must still decide EOS. Draft
          // EOS is only a guess, never a reason to expose a short batch.
          if (props[j] == 1 && (active <= 5 || cut > 0))
            break;
        }
        if (inputs.size() > 6 && inputs.size() != 16 && inputs.size() != 32)
          inputs.resize(inputs.size() > 16 ? 16 : 6);
      }
      vector<u> forks;
      if (width <= 5)
        makeBranches(inputs, forks, req.pos);
      leaves += forks.size();
      branched += !forks.empty();
      double b = timer();
      Block stage(req, inputs, forks);
      verify(stage);
      double c = timer();
      if (stage.paths.trunk >= 2) {
        firstTrials++;
        firstHits += stage.top[0] == inputs[1];
      }
      keep = 0;
      for (u j = 0; j < stage.paths.trunk; j++) {
        u next = stage.top[j];
        keep++;
        if (j < trial[0] && j + 1 < stage.paths.trunk && inputs[j + 1] == trial[j + 1]) {
          tried++;
          matched += next == inputs[j + 1];
        } else
          trial[0] = 0;
        if (next == 1) {
          eos = true;
          break;
        }
        out.push_back(next);
        if (j + 1 == stage.paths.trunk)
          break;
        if (next == inputs[j + 1])
          continue;
        for (u r = stage.paths.trunk; r < stage.n; r++) {
          if (stage.paths.depth[r] != j + 1 || next != inputs[r])
            continue;
          stage.promote(r);
          keep++;
          leafHits++;
          if (stage.top[r] == 1)
            eos = true;
          else
            out.push_back(stage.top[r]);
          break;
        }
        break;
      }
      stage.commit(req, keep);
      proposed += stage.n - 1;
      accepted += keep - 1;
      rejected += keep < stage.paths.trunk || stage.picked;
      if (keep > 6) {
        extra += keep - 6;
        deep++;
      }
      hist[stage.n]++;
      kept[keep]++;
      rounds++;
      draft += b - a;
      target += c - b;
      commit += timer() - c;
      if (rounds % 64 == 0 || rounds == 1)
        printf("%u rounds %zu output %.2f t/s average rows %.2f accepted %.2f\n", rounds,
               out.size(), (out.size() - 1) / (timer() - t0), 1. + double(proposed) / rounds,
               double(accepted) / max(1u, proposed));
      if (eos)
        break;
    }
  double sec = timer() - t0;
  printf("proposal first %u trials %u hints %u followed %u matched %u\n", firstHits, firstTrials,
         found, tried, matched);
  printf("deep rounds %u accepted_after_five %u\n", deep, extra);
  printf("branches %u leaves %u hits %u\n", branched, leaves, leafHits);
  printf("rounds %u drafted %u accepted %u rollbacks %u draft %.5f verify %.5f commit %.5f\n",
         rounds, proposed, accepted, rejected, draft, target, commit);
  for (int i = 1; i <= 32; i++)
    if (hist[i] || kept[i])
      printf("width %d count %u keep %u\n", i, hist[i], kept[i]);
  if (!bench) {
    auto visible = find(out.begin(), out.end(), 128822u);
    ofstream result("response.ids");
    if (eos && visible != out.end())
      for (++visible; visible != out.end(); ++visible)
        result << *visible << " ";
  }
  printf("generated %zu time %.8f eos %d\n", out.size() - 1, sec, eos);
  return out;
}
#include "cold_batch.inc"

#ifndef COHORT_TEST
int main(int argc, char **argv) {
  @autoreleasepool {
    setbuf(stdout, nullptr);
    require(argc == 7, "expected bench|ask runs limit cut matrix input");
    bool bench = S(argv[1]) == "bench";
    require(bench || S(argv[1]) == "ask", "mode");
    int count = atoi(argv[2]), limit = atoi(argv[3]);
    double cut = strtod(argv[4], nullptr);
    minGroup = atoi(argv[5]);
    require(count >= 1 && count <= 20 && limit >= 2 && limit <= 4088 && cut > 0 && cut <= 1 &&
                (minGroup == 0 || (minGroup >= 3 && minGroup <= 6)),
            "settings");
    setup();
    reuseMode = 3;
    projMode = 1;
    contractMode = 3;
    strategy = draftStrategy("auto", true);
    laneMode = CompactQO | CompactQB | LaneUp | LaneDown | BalanceUp;
    indirect = minGroup ? 1 : 0;
    branchMin = 0;
    branchCap = 2;
    configureExperts(2, 11);
    printf("device %s draft-cut %.6f matrix-min %d\n", gpu.name.UTF8String, cut, minGroup);
    textRequest(argv[6], limit, cut, bench ? count : 0);
    return 0;
  }
}
#endif
