#include "image_ops.h"

#include <algorithm>
#include <cmath>

namespace prey {

void Resample(const Gray& s, float x0, float y0, float x1, float y1,
              uint8_t* dst, int dw, int dh) {
  const float sx = (x1 - x0) / dw, sy = (y1 - y0) / dh;
  // Sample grid per output pixel: enough points that no source pixel is skipped.
  const int nx = std::min(8, std::max(1, (int)std::ceil(sx)));
  const int ny = std::min(8, std::max(1, (int)std::ceil(sy)));
  const int norm = nx * ny * 65536;
  const int fx_step = (int)(sx / nx * 256.f), fy_step = (int)(sy / ny * 256.f);
  auto px = [&](int x, int y) -> int {
    // Replicate one pixel so interpolation does not darken the frame border.
    if (x == -1) x = 0; else if (x == s.w) x = s.w - 1;
    if (y == -1) y = 0; else if (y == s.h) y = s.h - 1;
    if (x < 0 || y < 0 || x >= s.w || y >= s.h) return 0;
    return s.data[y * s.stride + x];
  };
  for (int j = 0; j < dh; ++j) {
    const int fy0 = (int)std::floor((y0 + j * sy + sy / ny * 0.5f - 0.5f) * 256.f);
    for (int i = 0; i < dw; ++i) {
      const int fx0 = (int)std::floor((x0 + i * sx + sx / nx * 0.5f - 0.5f) * 256.f);
      int64_t acc = 0;
      for (int b = 0; b < ny; ++b) {
        const int fy = fy0 + b * fy_step, iy = fy >> 8, wy = fy & 255;
        for (int a = 0; a < nx; ++a) {
          const int fx = fx0 + a * fx_step, ix = fx >> 8, wx = fx & 255;
          int p00, p01, p10, p11;
          if (ix >= 0 && iy >= 0 && ix + 1 < s.w && iy + 1 < s.h) {
            const uint8_t* p = s.data + iy * s.stride + ix;
            p00 = p[0]; p01 = p[1]; p10 = p[s.stride]; p11 = p[s.stride + 1];
          } else {
            p00 = px(ix, iy); p01 = px(ix + 1, iy);
            p10 = px(ix, iy + 1); p11 = px(ix + 1, iy + 1);
          }
          acc += (p00 * (256 - wx) + p01 * wx) * (256 - wy) +
                 (p10 * (256 - wx) + p11 * wx) * wy;
        }
      }
      dst[j * dw + i] = (uint8_t)std::min<int64_t>(255, (acc + norm / 2) / norm);
    }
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
