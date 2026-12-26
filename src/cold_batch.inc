// Teacher-forced prefill consumes all rows. Only the last 128 need DSpark KV.
void textRequest(const char *path, u limit, double cut, int runs) {
  ifstream f(path, ios::binary | ios::ate);
  auto size = f.tellg();
  require(size > 0 && size % 4 == 0 && size <= 500000, "input size");
  vector<u> ids(size / 4);
  f.seekg(0);
  f.read((char *)ids.data(), size);
  require(f.good() && *max_element(ids.begin(), ids.end()) < vocab, "invalid token");
  invalidateKeys();

  auto pad = ((U *)localTable("token_map").contents)[2];
  Request req{0, {pad, pad, pad}};
  u seed = 1;
  double start = timer();
  while (req.pos < ids.size())
    @autoreleasepool {
      if (req.pos && req.pos % 3072 == 0)
        printf("prefill %u/%zu\n", req.pos, ids.size());
      u startPos = req.pos, endPos = min(u(ids.size()), startPos + 6);
      Block b(req, vector<u>(ids.begin() + startPos, ids.begin() + endPos));
      verify(b);
      b.commit(req, b.n);
      seed = b.top.back();
      if (req.pos + 128 > ids.size()) {
        begin();
        append(startPos, b.n);
        slideDraft(startPos, b.n);
        end();
      }
    }
  printf("cold prefill %zu tokens %.4f sec\n", ids.size(), timer() - start);
  if (!runs) {
    decode(req, seed, limit, cut, 5, &ids, false);
    return;
  }
  // Capture only the request's in-memory KV and draft state. Cached kernels
  // can swap their buffers, so restore by logical name, not object identity.
  unordered_map<S, vector<unsigned char>> snapshot;
  for (const auto &item : buf) {
    if (item.first.rfind("cold", 0) != 0 && item.first.rfind("draftkv", 0) != 0)
      continue;
    auto ptr = static_cast<const unsigned char *>(item.second.contents);
    snapshot[item.first].assign(ptr, ptr + item.second.length);
  }
  vector<u> reference;
  for (int k = 0; k <= runs; k++)
    @autoreleasepool {
      for (auto &item : snapshot) {
        B target = buf.at(item.first);
        require(target.length == item.second.size(), "cache shape");
        memcpy(target.contents, item.second.data(), item.second.size());
      }
      invalidateKeys();
      tableStart = -1;
      printf("sample %d\n", k);
      auto result = decode(req, seed, limit, cut, 5, &ids, true);
      if (!k)
        reference = std::move(result);
      else
        require(reference == result, "token mismatch vs warmup");
    }
  puts("all samples matched");
}
