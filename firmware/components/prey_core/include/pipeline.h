// Two-stage cat / prey pipeline on TensorFlow Lite Micro.
//   stage 1: 192x144 whole frame  -> cat body box + cat head box; a possible head is
//            looked at again in a zoomed window of the full-resolution frame
//   stage 2: 128x128 mouth region, cut from the FULL-resolution frame -> prey logit
#pragma once
#include <cstddef>
#include <cstdint>

#include "image_ops.h"

namespace prey {

constexpr int kDetW = 192, kDetH = 144, kDetStride = 8;
constexpr int kGridW = kDetW / kDetStride, kGridH = kDetH / kDetStride;
constexpr int kClsSize = 128;

struct PipelineConfig {
  float head_threshold = 0.45f;
  // First-look heads above this get the zoomed second look, which then decides.
  float candidate_threshold = 0.15f;
  float body_threshold = 0.40f;
  // Smaller heads carry too few mouth pixels to judge; wait for the cat to
  // come closer. In pixels of the source frame.
  float min_head_px = 36.f;
};

struct FrameResult {
  bool has_body, has_head, has_logit, zoomed;
  Box body, head;
  float prey_logit;            // > 0 leans prey
  uint32_t detect_us, classify_us;
};

// Square region handed to stage 2, in source pixels. The head sits in the upper
// part so that dangling prey stays inside. Training uses the same function.
void MouthRegion(const Box& head, int w, int h, float* x0, float* y0, float* x1, float* y1);

class Pipeline {
 public:
  // Buffers must be 16-byte aligned and outlive the pipeline. The networks never run
  // at the same time, so they share `scratch` (activations; put it in the fastest RAM).
  // `persistent` holds per-tensor bookkeeping and may live in slow RAM.
  bool Init(const uint8_t* det_model, const uint8_t* cls_model, uint8_t* scratch,
            size_t scratch_size, uint8_t* persistent, size_t persistent_size,
            const PipelineConfig& cfg, uint32_t (*now_us)() = nullptr);
  bool Run(const Gray& frame, FrameResult* out);
  // Exposed for tests: stage 2 on an already prepared 128x128 crop.
  bool Classify(const uint8_t* crop, float* logit);

 private:
  bool Detect(const Gray& f, float x0, float y0, float x1, float y1, Box* body, Box* head);
  PipelineConfig cfg_;
  uint32_t (*now_us_)() = nullptr;
  struct Net;  // hides the TFLite-Micro types, whose namespaces vary by version
  Net* det_ = nullptr;
  Net* cls_ = nullptr;
  int hm_idx_ = 0, box_idx_ = 1;
};

}  // namespace prey
