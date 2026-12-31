#include "pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#if __has_include("tensorflow/lite/micro/schema/schema_generated.h")
#include "tensorflow/lite/micro/schema/schema_generated.h"  // esp-tflite-micro >= 1.4
#else
#include "tensorflow/lite/schema/schema_generated.h"
#endif

namespace prey {
namespace {

using Resolver = tflite::MicroMutableOpResolver<10>;

const Resolver& Ops() {
  static Resolver r;
  static bool ready = false;
  if (!ready) {
    r.AddConv2D(); r.AddDepthwiseConv2D(); r.AddFullyConnected();
    r.AddMean(); r.AddAdd(); r.AddResizeNearestNeighbor();
    r.AddReshape(); r.AddPad(); r.AddConcatenation(); r.AddMaxPool2D();
    ready = true;
  }
  return r;
}

inline float Deq(const TfLiteTensor* t, int i) {
  return (t->data.int8[i] - t->params.zero_point) * t->params.scale;
}
inline float Sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// The k strongest, mutually distant cells of one class, best first. Returns how many.
// Box channels per class: dx, dy (cells, from the cell centre), log w, log h (cells).
int Peaks(const TfLiteTensor* hm, const TfLiteTensor* bx, int cls, int k, Box* out) {
  int cell[kMaxPeaks];
  k = std::min(k, kMaxPeaks);
  int n = 0;
  for (; n < k; ++n) {
    int best = -1, best_v = -129;
    for (int i = 0; i < kGridW * kGridH; ++i) {
      const int v = hm->data.int8[i * 2 + cls];
      if (v <= best_v) continue;
      bool near = false;
      for (int j = 0; j < n && !near; ++j)
        near = std::abs(i % kGridW - cell[j] % kGridW) < 4 && std::abs(i / kGridW - cell[j] / kGridW) < 4;
      if (!near) { best_v = v; best = i; }
    }
    if (best < 0) break;
    cell[n] = best;
    const float cx = best % kGridW + 0.5f + Deq(bx, best * 8 + cls * 4 + 0);
    const float cy = best / kGridW + 0.5f + Deq(bx, best * 8 + cls * 4 + 1);
    const float w = std::exp(Deq(bx, best * 8 + cls * 4 + 2));
    const float h = std::exp(Deq(bx, best * 8 + cls * 4 + 3));
    auto f = [](float v, int d) { return std::min(1.f, std::max(0.f, v / d)); };
    out[n] = {f(cx - w / 2, kGridW), f(cy - h / 2, kGridH), f(cx + w / 2, kGridW),
              f(cy + h / 2, kGridH), Sigmoid(Deq(hm, best * 2 + cls))};
  }
  return n;
}

}  // namespace

struct Pipeline::Net {
  tflite::MicroInterpreter interp;
  Net(const uint8_t* model, tflite::MicroAllocator* alloc)
      : interp(tflite::GetModel(model), Ops(), alloc) {}
  static Net* Make(const uint8_t* model, uint8_t* scratch, size_t scratch_size,
                   uint8_t* persistent, size_t persistent_size) {
    if (tflite::GetModel(model)->version() != TFLITE_SCHEMA_VERSION) return nullptr;
    auto* alloc = tflite::MicroAllocator::Create(persistent, persistent_size, scratch, scratch_size);
    if (!alloc) return nullptr;
    Net* n = new Net(model, alloc);  // lives for the life of the firmware
    return n->interp.AllocateTensors() == kTfLiteOk ? n : nullptr;
  }
};

void MouthRegion(const Box& b, int w, int h, float* x0, float* y0, float* x1, float* y1) {
  const float bw = (b.x1 - b.x0) * w, bh = (b.y1 - b.y0) * h;
  const float s = std::max(bw, bh);
  const float cx = (b.x0 + b.x1) * 0.5f * w, cy = (b.y0 + b.y1) * 0.5f * h + 0.30f * s;
  *x0 = cx - 0.9f * s; *x1 = cx + 0.9f * s;
  *y0 = cy - 0.9f * s; *y1 = cy + 0.9f * s;
}

bool Pipeline::Init(const uint8_t* dm, const uint8_t* cm, uint8_t* scratch, size_t ss,
                    uint8_t* persistent, size_t ps, const PipelineConfig& cfg,
                    uint32_t (*now_us)()) {
  cfg_ = cfg;
  now_us_ = now_us;
  const size_t half = ps / 2 & ~(size_t)15;
  det_ = Net::Make(dm, scratch, ss, persistent, half);
  cls_ = Net::Make(cm, scratch, ss, persistent + half, half);
  if (!det_ || !cls_ || det_->interp.outputs_size() != 2) return false;
  // Converters do not guarantee output order; tell them apart by channel count.
  hm_idx_ = det_->interp.output(0)->dims->data[3] == 2 ? 0 : 1;
  box_idx_ = 1 - hm_idx_;
  return det_->interp.input(0)->bytes == (size_t)kDetW * kDetH &&
         cls_->interp.input(0)->bytes == (size_t)kClsSize * kClsSize &&
         det_->interp.output(hm_idx_)->bytes == (size_t)kGridW * kGridH * 2 &&
         det_->interp.output(box_idx_)->bytes == (size_t)kGridW * kGridH * 8;
}

bool Pipeline::Classify(const uint8_t* crop, float* logit) {
  int8_t* in = cls_->interp.input(0)->data.int8;
  for (int i = 0; i < kClsSize * kClsSize; ++i) in[i] = (int8_t)(crop[i] - 128);
  if (cls_->interp.Invoke() != kTfLiteOk) return false;
  *logit = Deq(cls_->interp.output(0), 0);
  return true;
}

int Pipeline::Detect(const Gray& f, float x0, float y0, float x1, float y1, Box* body,
                     Box* heads, int max_heads) {
  // The input tensor is the same size as the image, so resample straight into it.
  uint8_t* in = det_->interp.input(0)->data.uint8;
  Resample(f, x0, y0, x1, y1, in, kDetW, kDetH);
  for (int i = 0; i < kDetW * kDetH; ++i) in[i] ^= 0x80;  // u8 -> s8 (v - 128)
  if (det_->interp.Invoke() != kTfLiteOk) return -1;
  const TfLiteTensor *hm = det_->interp.output(hm_idx_), *bx = det_->interp.output(box_idx_);
  auto to_frame = [&](Box* b) {
    auto mx = [&](float v) { return std::min(1.f, std::max(0.f, (x0 + v * (x1 - x0)) / f.w)); };
    auto my = [&](float v) { return std::min(1.f, std::max(0.f, (y0 + v * (y1 - y0)) / f.h)); };
    *b = {mx(b->x0), my(b->y0), mx(b->x1), my(b->y1), b->score};
  };
  if (body) { Peaks(hm, bx, 0, 1, body); to_frame(body); }
  const int n = Peaks(hm, bx, 1, max_heads, heads);
  for (int i = 0; i < n; ++i) to_frame(heads + i);
  return n;
}

bool Pipeline::Run(const Gray& f, FrameResult* r) {
  *r = FrameResult{};
  const uint32_t t0 = now_us_ ? now_us_() : 0;
  // First look: whole frame. Far away, a whole cat can resemble one head, and clutter can
  // outscore the cat, so the best few places are then looked at again, enlarged, in the
  // full-resolution frame. The search stops as soon as a head is confirmed.
  Box c[kMaxPeaks];
  const int n = Detect(f, 0, 0, f.w, f.h, &r->body, c, std::min(cfg_.max_looks, kMaxPeaks));
  if (n < 1) return false;
  auto size = [&](const Box& b) { return std::max((b.x1 - b.x0) * f.w, (b.y1 - b.y0) * f.h); };
  r->head = c[0];
  const bool near = size(c[0]) >= 0.2f * f.w;      // already large: a zoom adds nothing
  if (!(near && c[0].score >= cfg_.head_threshold)) {
    if (!near) r->head.score = 0.f;                // small heads count only once confirmed
    for (int i = 0; i < n && c[i].score >= cfg_.candidate_threshold; ++i) {
      const float w = std::min(std::max(4.f * size(c[i]), 0.25f * f.w), 0.5f * f.w), h = w * kDetH / kDetW;
      const float cx = (c[i].x0 + c[i].x1) * 0.5f * f.w, cy = (c[i].y0 + c[i].y1) * 0.5f * f.h;
      const float x0 = std::min(std::max(cx - w / 2, 0.f), f.w - w);
      const float y0 = h >= f.h ? (f.h - h) / 2 : std::min(std::max(cy - h / 2, 0.f), f.h - h);
      Box z;
      if (Detect(f, x0, y0, x0 + w, y0 + h, nullptr, &z, 1) < 1) return false;
      r->zoomed = true;
      if (z.score > r->head.score) r->head = z;
      if (r->head.score >= cfg_.head_threshold) break;
    }
  }
  r->has_body = r->body.score >= cfg_.body_threshold;
  r->has_head = r->head.score >= cfg_.head_threshold;
  const uint32_t t1 = now_us_ ? now_us_() : 0;
  r->detect_us = t1 - t0;

  const float head_px = std::max((r->head.x1 - r->head.x0) * f.w, (r->head.y1 - r->head.y0) * f.h);
  if (r->has_head && head_px >= cfg_.min_head_px) {
    float x0, y0, x1, y1;
    MouthRegion(r->head, f.w, f.h, &x0, &y0, &x1, &y1);
    uint8_t* c = cls_->interp.input(0)->data.uint8;
    // Judge the mouth and its mirror image: averaging the two is clearly more reliable.
    const int looks = cfg_.mirror ? 2 : 1;
    float sum = 0;
    for (int m = 0; m < looks; ++m) {
      Resample(f, x0, y0, x1, y1, c, kClsSize, kClsSize);  // again: Invoke reuses the input's memory
      if (m) for (int y = 0; y < kClsSize; ++y) std::reverse(c + y * kClsSize, c + (y + 1) * kClsSize);
      StretchContrast(c, kClsSize * kClsSize);
      float logit;
      if (!Classify(c, &logit)) return false;
      sum += logit;
    }
    r->prey_logit = sum / looks;
    r->has_logit = true;
    r->classify_us = (now_us_ ? now_us_() : 0) - t1;
  }
  return true;
}

}  // namespace prey
