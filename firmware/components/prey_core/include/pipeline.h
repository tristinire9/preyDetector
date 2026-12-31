// Two-stage cat / prey pipeline on TensorFlow Lite Micro.
//   stage 1: 192x144 whole frame  -> cat body box + cat head box; possible heads are
//            looked at again in zoomed windows of the full-resolution frame
//   check:   "is that really a cat's head?" on the 128x128 region stage 2 would judge;
//            if not, the next best place is tried
//   stage 2: 128x128 mouth region, cut from the FULL-resolution frame -> prey logit
#pragma once
#include <cstddef>
#include <cstdint>

#include "image_ops.h"

namespace prey {

constexpr int kDetW = 192, kDetH = 144, kDetStride = 8;
constexpr int kGridW = kDetW / kDetStride, kGridH = kDetH / kDetStride;
constexpr int kClsSize = 128;
constexpr int kMaxPeaks = 4;

struct PipelineConfig {
  float head_threshold = 0.2f;
  // Places above this in the first look are looked at again, enlarged, best first, until
  // a head is confirmed or max_looks are used up. Each look costs one detector run.
  float candidate_threshold = 0.10f;
  int max_looks = 3;
  bool mirror = true;   // also judge the mirrored mouth crop (doubles that step's time)...
  float sure_prey = 1e9f, sure_clear = -1e9f;  // ...unless the first logit is beyond one of these
  // After finding a head, look for it near its last place in up to this many following
  // pictures before searching the whole frame again. 0: every picture stands alone.
  int follow = 0;
  float check_threshold = -1.f;  // logit of the check network; lower keeps more cats and more clutter
  float body_threshold = 0.50f;
  // Smaller heads carry too few mouth pixels to judge; wait for the cat to
  // come closer. In pixels of the source frame.
  float min_head_px = 28.f;
};

struct FrameResult {
  bool has_body, has_head, has_logit, zoomed;
  Box body, head;
  float prey_logit;            // > 0 leans prey
  float check_logit;           // of the head reported, or of the last place rejected
  uint8_t detector_runs, check_runs, prey_runs;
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
  // check_model may be null: then every confirmed head is believed.
  bool Init(const uint8_t* det_model, const uint8_t* check_model, const uint8_t* cls_model, uint8_t* scratch,
            size_t scratch_size, uint8_t* persistent, size_t persistent_size,
            const PipelineConfig& cfg, uint32_t (*now_us)() = nullptr);
  bool Run(const Gray& frame, FrameResult* out);
  // Exposed for tests: stage 2 on an already prepared 128x128 crop.
  bool Classify(const uint8_t* crop, float* logit);
  bool Check(const uint8_t* crop, float* logit);

 private:
  // Returns the number of head candidates written, or -1 on failure.
  int Detect(const Gray& f, float x0, float y0, float x1, float y1, Box* body, Box* heads, int max_heads);
  void CutMouth(const Gray& f, const Box& head);   // fills crop_
  PipelineConfig cfg_;
  uint8_t* crop_ = nullptr;   // the mouth crop, kept for its mirror image
  Box last_head_{};
  int follow_left_ = 0;
  uint32_t (*now_us_)() = nullptr;
  struct Net;  // hides the TFLite-Micro types, whose namespaces vary by version
  Net* det_ = nullptr;
  Net* chk_ = nullptr;
  Net* cls_ = nullptr;
  int hm_idx_ = 0, box_idx_ = 1;
};

}  // namespace prey
