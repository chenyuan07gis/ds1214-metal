// Repack this checkpoint's exact BF16 expansion of block-scaled E4M3.
// All arithmetic is on bits. Keep negative zero, and reject any lossy conversion.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
using namespace std;
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  constexpr size_t N = 8192 * 4096;
  ifstream input(argv[1], ios::binary);
  vector<uint16_t> data(N);
  input.seekg(stoll(argv[2]));
  if (!input.read(reinterpret_cast<char *>(data.data()), 2 * N))
    return 3;
  vector<uint8_t> codes(N), scales(N / 32);
  for (size_t i = 0; i < N; i += 32) {
    int m = 0;
    for (int j = 0; j < 32; j++)
      m = max(m, data[i + j] & 32767);
    int scale = max(0, (m >> 7) - 8 + int((m & 127) > 96));
    scales[i / 32] = scale;
    for (int j = 0; j < 32; j++) {
      int v = data[i + j] & 32767, e = (v >> 7) - scale + 7, mant = v & 127;
      int q = 0;
      if (v) {
        if (e > 15 || e < -2)
          return 4;
        int shift = e >= 1 ? 4 : 5 - e;
        if (mant & ((1 << shift) - 1))
          return 5;
        q = e >= 1 ? e * 8 + (mant >> 4) : (128 + mant) >> shift;
        if (q > 126 || q < 1)
          return 6;
      }
      codes[i + j] = q | ((data[i + j] >> 8) & 128);
    }
  }
  ofstream a(argv[3], ios::binary), b(argv[4], ios::binary);
  a.write((char *)codes.data(), codes.size());
  b.write((char *)scales.data(), scales.size());
  a.close();
  b.close();
  return (!a || !b) ? 7 : 0;
}
