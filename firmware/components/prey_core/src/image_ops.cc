#include "image_ops.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace prey {

// Averages a grid of bilinear samples per output pixel, in whole numbers. Rows and columns
// are independent, so each source row is reduced once to one sum per output column and then
// shared by every output row that needs it: several times less work than sampling directly.
void Resample(const Gray& s, float x0, float y0, float x1, float y1,
              uint8_t* dst, int dw, int dh) {
  const float sx = (x1 - x0) / dw, sy = (y1 - y0) / dh;
  // Sample grid per output pixel: enough points that no source pixel is skipped.
  const int nx = std::min(8, std::max(1, (int)std::ceil(sx)));
  const int ny = std::min(8, std::max(1, (int)std::ceil(sy)));
  const uint32_t norm = nx * ny * 65536u;
  const int fx_step = (int)(sx / nx * 256.f), fy_step = (int)(sy / ny * 256.f);
  // Replicate one pixel so interpolation does not darken the frame border; black beyond it.
  auto inside = [](int v, int n) { return v == -1 ? 0 : v == n ? n - 1 : v < 0 || v > n ? -1 : v; };

  struct Column { int first; int count; };
  const int span = ((nx - 1) * fx_step >> 8) + 3;
  std::vector<Column> col(dw);
  std::vector<uint16_t> weight(dw * span);
  for (int i = 0; i < dw; ++i) {
    const int fx0 = (int)std::floor((x0 + i * sx + sx / nx * 0.5f - 0.5f) * 256.f);
    uint16_t* w = &weight[i * span];
    const int first = std::min(std::max(0, fx0 >> 8), s.w - 1);
    int count = 0;
    auto add = [&](int x, int v) {
      x = inside(x, s.w);
      if (x < 0 || !v) return;
      w[x - first] += v;
      count = std::max(count, x - first + 1);
    };
    for (int a = 0; a < nx; ++a) {
      const int fx = fx0 + a * fx_step;
      add(fx >> 8, 256 - (fx & 255));
      add((fx >> 8) + 1, fx & 255);
    }
    col[i] = {first, count};
  }

  std::vector<uint32_t> sums(2 * dw), acc(dw);
  int held[2] = {-1, -1};  // source rows whose sums are kept; a row lives in slot (row & 1)
  auto row = [&](int y) -> const uint32_t* {
    uint32_t* out = &sums[(y & 1) * dw];
    if (held[y & 1] == y) return out;
    held[y & 1] = y;
    const uint8_t* p = s.data + y * s.stride;
    const uint16_t* w = weight.data();
    for (int i = 0; i < dw; ++i, w += span) {
      const uint8_t* q = p + col[i].first;
      uint32_t v = 0;
      for (int k = 0, n = col[i].count; k < n; ++k) v += q[k] * w[k];
      out[i] = v;
    }
    return out;
  };
  for (int j = 0; j < dh; ++j) {
    const int fy0 = (int)std::floor((y0 + j * sy + sy / ny * 0.5f - 0.5f) * 256.f);
    std::fill(acc.begin(), acc.end(), norm / 2);
    auto add = [&](int y, uint32_t w) {
      y = inside(y, s.h);
      if (y < 0 || !w) return;
      const uint32_t* r = row(y);
      for (int i = 0; i < dw; ++i) acc[i] += r[i] * w;
    };
    for (int b = 0; b < ny; ++b) {
      const int fy = fy0 + b * fy_step;
      add(fy >> 8, 256 - (fy & 255));
      add((fy >> 8) + 1, fy & 255);
    }
    for (int i = 0; i < dw; ++i) dst[j * dw + i] = (uint8_t)std::min<uint32_t>(255, acc[i] / norm);
  }
}

void StretchContrast(uint8_t* img, int n) {
  int hist[256] = {0};
  for (int i = 0; i < n; ++i) ++hist[img[i]];
  const int cut = n / 100;
  int lo = 0, hi = 255;
  for (int c = hist[0]; c <= cut && lo < 255;) c += hist[++lo];
  for (int c = hist[255]; c <= cut && hi > 0;) c += hist[--hi];
  if (hi - lo < 16) return;  // essentially flat: do not amplify noise
  uint8_t lut[256];
  for (int v = 0; v < 256; ++v)
    lut[v] = (uint8_t)std::min(255, std::max(0, ((v - lo) * 255 + (hi - lo) / 2) / (hi - lo)));
  for (int i = 0; i < n; ++i) img[i] = lut[img[i]];
}

}  // namespace prey
