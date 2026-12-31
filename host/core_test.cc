#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "decision.h"
#include "image_ops.h"

#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)
using prey::Verdict;

static void ImageOps() {
  std::vector<uint8_t> img(640 * 480);
  for (int y = 0; y < 480; ++y) for (int x = 0; x < 640; ++x) img[y * 640 + x] = x * 255 / 639;
  prey::Gray g{img.data(), 640, 480, 640};
  std::vector<uint8_t> d(192 * 144);
  prey::Resample(g, 0, 0, 640, 480, d.data(), 192, 144);
  for (int x = 0; x < 192; ++x) CHECK(abs(d[70 * 192 + x] - (x + 0.5) * 255 / 192) < 2.5);
  // Identity copy, and fully outside => black.
  std::vector<uint8_t> e(640 * 480);
  prey::Resample(g, 0, 0, 640, 480, e.data(), 640, 480);
  CHECK(!memcmp(e.data(), img.data(), e.size()));
  prey::Resample(g, 700, 500, 800, 600, d.data(), 100, 100);
  for (int i = 0; i < 10000; ++i) CHECK(d[i] == 0);
  // A region starting exactly on the right border still sees the one replicated pixel.
  std::vector<uint8_t> flat(640 * 480, 100);
  prey::Resample({flat.data(), 640, 480, 640}, 640, 100, 740, 200, d.data(), 100, 100);
  CHECK(d[0] == 100 && d[1] == 0);
  // Stretch: a dim ramp fills the range; a flat image is left alone.
  std::vector<uint8_t> s(10000);
  for (int i = 0; i < 10000; ++i) s[i] = 20 + i % 40;
  prey::StretchContrast(s.data(), 10000);
  CHECK(s[0] < 10 && s[39] > 245);
  std::fill(s.begin(), s.end(), 77);
  prey::StretchContrast(s.data(), 10000);
  CHECK(s[5] == 77);
}

static void DecisionLogic() {
  prey::DecisionConfig c;
  c.prey_hold_ms = 10000; c.visit_timeout_ms = 2000;
  { prey::Decision d(c);                       // one noisy frame never locks
    CHECK(d.Update(0, false, false, 0) == Verdict::kNoCat);
    CHECK(d.Update(300, true, true, 3) == Verdict::kCatUndecided);
    CHECK(d.Update(600, true, true, -4) == Verdict::kCatUndecided);
    CHECK(d.Update(900, true, true, -4) == Verdict::kCatClear); }
  { prey::Decision d(c);                       // prey, held after the cat turns away
    d.Update(0, true, true, 2);
    CHECK(d.Update(300, true, true, 2) == Verdict::kCatWithPrey);
    for (int i = 0; i < 6; ++i) CHECK(d.Update(600 + 300 * i, true, true, -4) == Verdict::kCatWithPrey);
    CHECK(d.Update(9000, false, false, 0) == Verdict::kCatWithPrey);
    CHECK(d.Update(20000, false, false, 0) == Verdict::kNoCat); }
  { prey::Decision d(c);                       // no mouth view => undecided, then gone
    CHECK(d.Update(0, true, false, 0) == Verdict::kCatUndecided);
    CHECK(d.Update(1000, false, false, 0) == Verdict::kCatUndecided);
    CHECK(d.Update(2100, false, false, 0) == Verdict::kNoCat); }
  { prey::Decision d(c);                       // evidence never leaks into the next visit
    d.Update(0, true, true, 3);
    d.Update(5000, false, false, 0);
    CHECK(d.Update(6000, true, true, 3) == Verdict::kCatUndecided); }
  { prey::Decision d(c);                       // 32-bit millisecond wrap-around
    d.Update(0xFFFFFF00u, true, true, 2);
    CHECK(d.Update(0x00000010u, true, true, 2) == Verdict::kCatWithPrey);
    CHECK(d.Update(0x00000100u, false, false, 0) == Verdict::kCatWithPrey); }
}

int main() { ImageOps(); DecisionLogic(); puts("ok"); }
