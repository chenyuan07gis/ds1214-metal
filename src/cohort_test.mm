#define main modelEntry
#include "runner.mm"
#undef main
#include "cohort.inc"
#include "expert_test.inc"
int main() {
  @autoreleasepool {
    initGPU();
    library("tune/pair.metal");
    library("lanes/pack.metal");
    library("fused/affine.metal");
    library("cohort/matrix.metal");
    for (auto key : {"multiUp", "multiDown"})
      printf("%s threads %lu\n", key, (unsigned long)pipes.at(key).maxTotalThreadsPerThreadgroup);
    mt19937 gen(127);
    auto fill = [&](u len, u exp) {
      auto b = alloc(len * 2);
      for (u j = 0; j < len; j++)
        ((uint16_t *)b.contents)[j] = (gen() & 0x807f) | ((exp + gen() % 4) << 7);
      return b;
    };
    u experts = 36;
    auto codes = [&]() {
      B w = alloc(experts * cells / 4);
      for (u j = 0; j < w.length / 4; j++)
        ((u *)w.contents)[j] = gen();
      return w;
    };
    B x = alloc(6 * 5120 * 2), w1 = codes(), w3 = codes(), w2 = codes();
    B s = fill(experts * cells / 64, 117), b = fill(experts * cells / 64, 118),
      s3 = fill(experts * cells / 64, 119), b3 = fill(experts * cells / 64, 116);
    B ids = alloc(144), rw = alloc(144), pairs = alloc(432), basePairs = alloc(432);
    B a = alloc(36 * 2304 * 4), p = alloc(a.length), c = alloc(36 * 5120 * 2), d = alloc(c.length);
    for (u j = 0; j < 36; j++)
      ((float *)rw.contents)[j] = (1 + gen() % 16) / 48.f;
    size_t tested = 0;
    for (u batch = 0; batch < 5; batch++) {
      for (u i = 0; i < 6 * 5120; i += 32) {
        int shift = int(gen() % 8) - 11;
        for (u j = 0; j < 32; j++) {
          int q = batch == 1 ? (j % 3 ? 1 : 126) : gen() % 127;
          float v = ldexpf((q < 8 ? q : 8 + (q & 7)), max(1, q >> 3) - 10 + shift);
          if (gen() & 1)
            v = -v;
          u bits;
          memcpy(&bits, &v, 4);
          ((uint16_t *)x.contents)[i + j] = bits >> 16;
        }
      }
      for (u n = 1; n <= 6; n++)
        @autoreleasepool {
          u slots = n * 6;
          for (u i = 0; i < slots; i++)
            ((u *)ids.contents)[i] = batch == 3   ? i
                                     : batch == 4 ? (i % 6 < 3 ? i % 6 : i)
                                     : batch == 2 ? (i / 6 * 2 + i % 6) % 36
                                                  : (i % 6 + 5 * (i / 6)) % 6;
          begin();
          go("pairRoutes", slots, 64, {ids, ints({slots}), basePairs});
          end();
          auto oldUp = [&] {
            go("balanceUp222", slots * 512, 512,
               {ids, rw, f32(10), x, w1, s, b, w3, s3, b3, a, basePairs}, 36);
          };
          auto oldDown = [&] {
            go("fusedDown222", slots * 256, 256, {a, ids, w2, s, b, c, basePairs}, 160);
          };
          begin();
          oldUp();
          oldDown();
          end();
          for (u cut = 1; cut <= n; cut++)
            for (bool dynamic : {false, true}) {
              ExpertGroups groups(slots, cut, dynamic);
              auto newUp = [&] {
                groups.sortRoutes(ids, pairs);
                go("residualUp222", slots * 512, 512,
                   {ids, rw, f32(10), x, w1, s, b, w3, s3, b3, p, groups.other}, 36);
                groups.up(rw, x, w1, s, b, w3, s3, b3, p);
              };
              auto newDown = [&] {
                go("fusedDown222", slots * 256, 256, {p, ids, w2, s, b, d, groups.other}, 160);
                groups.down(p, w2, s, b, d);
              };
              memset(p.contents, 0xcd, p.length);
              memset(d.contents, 0xcd, d.length);
              begin();
              newUp();
              newDown();
              end();
              require(!memcmp(pairs.contents, basePairs.contents, slots * 8), "pairing");
              auto grid = (u *)groups.grid.contents;
              u expected = 0;
              for (u id = 0; id < 36; id++) {
                auto start = (u *)ids.contents;
                if (count(start, start + slots, id) >= cut)
                  expected++;
              }
              require(grid[0] == expected && grid[3] == expected && grid[6] == expected,
                      "compact grid");
              u bad = 0, bad2 = 0;
              for (u j = 0; j < slots * 2304; j++)
                bad += ((u *)a.contents)[j] != ((u *)p.contents)[j];
              for (u j = 0; j < slots * 5120; j++)
                bad2 += ((uint16_t *)c.contents)[j] != ((uint16_t *)d.contents)[j];
              if (bad || bad2)
                printf("failed n %u cut %u indirect %d up %u down %u\n", n, cut, dynamic, bad,
                       bad2);
              if (batch == 0 && n >= 3 && cut == n && !bad && !bad2) {
                double times[2][5];
                for (int rep = 0; rep < 5; rep++)
                  for (int j = 0; j < 2; j++) {
                    int alt = j ^ (rep & 1);
                    times[alt][rep] = bench(
                        [&] {
                          if (alt) {
                            newUp();
                            newDown();
                          } else {
                            go("pairRoutes", slots, 64, {ids, ints({slots}), basePairs});
                            oldUp();
                            oldDown();
                          }
                        },
                        4);
                  }
                for (auto &r : times)
                  sort(r, r + 5);
                printf("shared %u indirect %d old %.1f matrix %.1f us\n", n, dynamic, times[0][2],
                       times[1][2]);
              }
              fflush(stdout);
              require(!bad && !bad2, "matrix parity");
              tested += slots * (2304 + 5120);
            }
        }
    }
    printf("210/210 cases matched bitwise %zu values\n", tested);
  }
}
