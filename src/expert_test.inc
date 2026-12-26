#include <random>
void initGPU() {
  gpu = MTLCreateSystemDefaultDevice();
  queue41 = [gpu newCommandQueue];
}
void loadFamily(S name) {
  for (auto dir : {"gen", "spec"}) {
    for (int j = 0; j < 64; j++) {
      S path = S(dir) + (S(dir) == "gen" ? "/lib" : "/p") + to_string(j) + ".metal";
      ifstream f(path);
      if (!f)
        break;
      S src((istreambuf_iterator<char>(f)), istreambuf_iterator<char>());
      if (src.find("kernel void " + name + "(") != S::npos) {
        library(path);
        return;
      }
    }
  }
  require(false, name);
}
template <class F> double bench(F run, int reps = 12) {
  vector<double> times;
  for (int j = 0; j < 6; j++)
    @autoreleasepool {
      begin();
      for (int i = 0; i < reps; i++)
        run();
      auto b = cb;
      end();
      if (j)
        times.push_back(1e6 * (b.GPUEndTime - b.GPUStartTime) / reps);
    }
  sort(times.begin(), times.end());
  return times[2];
}
