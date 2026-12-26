// Only committed tokens from this request may enter this search index.
// Keep linked occurrence lists to bound both memory and work on repeated text.
struct Hints {
  vector<u> ids, previous, last;
  void push(u token) {
    previous.push_back(last.at(token));
    last[token] = ids.size();
    ids.push_back(token);
  }
  void init(const vector<u> *prompt) {
    last.assign(vocab, ~0u);
    require(prompt != nullptr, "missing local prefix");
    for (auto x : *prompt)
      push(x);
  }
  // Search for a previous occurrence of the longest matching suffix.
  // Do not reward a continuation when equally good matches disagree.
  array<u, 6> lookup() const {
    array<u, 6> result{};
    u n = ids.size(), best = 2, count = 0;
    if (n < 4)
      return result;
    for (u i = previous.back(); i != ~0u && count < 256; i = previous[i], count++) {
      u length = 1;
      while (length < min(i + 1, 32u) && ids[i - length] == ids[n - 1 - length])
        length++;
      if (length < 3 || length < best)
        continue;
      u extra = min(5u, n - 1 - i);
      if (length > best) {
        best = length;
        result[0] = extra;
        for (u j = 1; j <= extra; j++)
          result[j] = ids[i + j];
      } else {
        for (u j = 1; j <= min(result[0], extra); j++)
          if (result[j] != ids[i + j]) {
            result[0] = j - 1;
            break;
          }
      }
    }
    return result;
  }
};
struct Strategy {
  int fast = 0;
  float hint = 0, markov = 1;
  int policy = 0;
} strategy;

enum KernelFeature { KeyCache = 1, GroupedExperts = 2, TiledVotes = 4, SplitRanks = 8 };
enum ConfidencePolicy { MaxProb = 0, RunnerUp = 1, Learned = 3, Blended = 4 };
Strategy draftStrategy(const S &method, bool linearSix) {
  require(method == "auto" || linearSix, "draft requires narrow linear");
  const int kernels = KeyCache | TiledVotes | SplitRanks;
  if (method == "auto")
    return {kernels, linearSix ? 1.f : 0.f, 1.f, linearSix ? Blended : MaxProb};
  if (method == "confidence")
    return {kernels, 0, 1, Learned};
  if (method == "hybrid")
    return {kernels, 0, 1, Blended};
  if (method == "copy")
    return {kernels, 1, 1, MaxProb};
  require(method == "stock", "draft selection");
  return {};
}
