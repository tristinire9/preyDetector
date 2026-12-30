// 8-bit greyscale image helpers. No ESP-IDF dependencies, so the exact same
// code runs on the board, in the host test harness and (via ctypes) in training.
#pragma once
#include <cstdint>

namespace prey {

struct Gray {
  const uint8_t* data;
  int w, h, stride;
};

struct Box {          // normalised to the full frame, 0..1
  float x0, y0, x1, y1;
  float score;
};

// Resample the source rectangle [x0,x1)x[y0,y1) (source pixels, may extend
// outside the image; outside reads as black) to dw x dh. Area-averages when
// shrinking, bilinear when enlarging.
void Resample(const Gray& src, float x0, float y0, float x1, float y1,
              uint8_t* dst, int dw, int dh);

// Stretch the 1st..99th percentile to 0..255 in place. Rescues under-exposed
// (black cat at night) and washed-out (IR hot-spot) crops.
void StretchContrast(uint8_t* img, int n);

}  // namespace prey
