#include "motion.h"

#include <algorithm>
#include <cmath>

namespace prey {

namespace {
// The camera's automatic exposure brightens or darkens everything at once. This is the
// typical brightness ratio of two pictures; the median ignores the part where the cat is.
float Gain(const float* a, const float* b) {
  static float ratio[Motion::kCells];
  for (int i = 0; i < Motion::kCells; ++i) ratio[i] = (a[i] + 4.f) / (b[i] + 4.f);
  std::nth_element(ratio, ratio + Motion::kCells / 2, ratio + Motion::kCells);
  return ratio[Motion::kCells / 2];
}
float Diff(float a, float b, float gain) { return std::fabs(a - ((b + 4.f) * gain - 4.f)); }
}  // namespace

int Motion::Update(const uint8_t* rgb, int w, int h) {
  for (int cy = 0; cy < kH; ++cy) {
    const int y0 = cy * h / kH, y1 = (cy + 1) * h / kH;
    for (int cx = 0; cx < kW; ++cx) {
      const int x0 = cx * w / kW, x1 = (cx + 1) * w / kW;
      uint32_t sum = 0;
      for (int y = y0; y < y1; ++y) {
        const uint8_t* p = rgb + 3 * (y * w + x0);
        for (int i = 0; i < 3 * (x1 - x0); ++i) sum += p[i];
      }
      now_[cy * kW + cx] = sum / (3.f * (y1 - y0) * (x1 - x0));
    }
  }
  if (!ready_) {
    std::copy(now_, now_ + kCells, mean_);
    std::copy(now_, now_ + kCells, last_);
    std::fill(flicker_, flicker_ + kCells, 0.f);
    ready_ = true;
    return 0;
  }
  const float gain = Gain(now_, mean_), step_gain = Gain(now_, last_);

  int changed = 0;
  for (int i = 0; i < kCells; ++i) {
    const float d = Diff(now_[i], mean_[i], gain);
    const bool c = d > std::max(threshold_, 3.f * flicker_[i]);
    changed += c;
    // Changed cells are learned slowly, so a sitting cat counts for about a minute.
    mean_[i] += (c ? .01f : .1f) * (now_[i] - mean_[i]);
    // Flicker is the change since the last picture: leaves have it, a sitting cat does not.
    flicker_[i] += .01f * (Diff(now_[i], last_[i], step_gain) - flicker_[i]);
    last_[i] = now_[i];
  }
  return changed;
}

}  // namespace prey
