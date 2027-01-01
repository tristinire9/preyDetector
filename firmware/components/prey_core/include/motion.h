// "Did something move?" on small grey pictures, for the recording mode.
// The picture is averaged into 40x30 cells and compared with a slowly learned background.
// Cells that always flicker (leaves in the wind) learn to tolerate more change.
#pragma once
#include <cstdint>

namespace prey {

class Motion {
 public:
  static constexpr int kW = 40, kH = 30, kCells = kW * kH;
  explicit Motion(float threshold = 10.f) : threshold_(threshold) {}
  // Returns how many cells changed (0 for the first picture after a reset).
  // `rgb` is w x h, 3 bytes per pixel; w >= kW and h >= kH.
  int Update(const uint8_t* rgb, int w, int h);
  void Reset() { ready_ = false; }

 private:
  float threshold_;
  bool ready_ = false;
  float now_[kCells], last_[kCells], mean_[kCells], flicker_[kCells];
};

}  // namespace prey
