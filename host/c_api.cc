// Flat C interface so Python (ctypes) drives the firmware's own code.
#include <cstdlib>

#include "decision.h"
#include "pipeline.h"

extern "C" {
void prey_resample(const uint8_t* img, int w, int h, float x0, float y0, float x1, float y1,
                   uint8_t* dst, int dw, int dh) {
  prey::Resample({img, w, h, w}, x0, y0, x1, y1, dst, dw, dh);
}
void prey_stretch(uint8_t* img, int n) { prey::StretchContrast(img, n); }
void prey_mouth_region(const float* box, int w, int h, float* out) {
  prey::MouthRegion({box[0], box[1], box[2], box[3], 1.f}, w, h, out, out + 1, out + 2, out + 3);
}
static prey::Pipeline g_pipe;
static prey::PipelineConfig g_cfg;
// Optional, before prey_init: the speed settings (pipeline.h). By default every picture
// stands alone and every mouth is judged twice.
void prey_speed(int mirror, float sure_prey, float sure_clear, int follow) {
  g_cfg.mirror = mirror; g_cfg.sure_prey = sure_prey; g_cfg.sure_clear = sure_clear; g_cfg.follow = follow;
}
void prey_check_threshold(float v) { g_cfg.check_threshold = v; }  // before prey_init
// check may be null. Returns 1 on success. scratch_kb/persistent_kb <= 0 means "plenty"; pass the
// firmware's numbers to check that the models really fit.
int prey_init(const uint8_t* det, const uint8_t* check, const uint8_t* cls, float head_thr, float body_thr,
              float min_head_px, float cand_thr, int scratch_kb, int persistent_kb) {
  const size_t ss = (scratch_kb > 0 ? scratch_kb : 4096) * 1024;
  const size_t ps = (persistent_kb > 0 ? persistent_kb : 4096) * 1024;
  uint8_t* a = (uint8_t*)aligned_alloc(16, ss);
  uint8_t* b = (uint8_t*)aligned_alloc(16, ps);
  prey::PipelineConfig c = g_cfg;
  if (head_thr >= 0) c.head_threshold = head_thr;
  if (body_thr >= 0) c.body_threshold = body_thr;
  if (min_head_px >= 0) c.min_head_px = min_head_px;
  if (cand_thr >= 0) c.candidate_threshold = cand_thr;
  g_pipe = prey::Pipeline();
  return g_pipe.Init(det, check, cls, a, ss, b, ps, c);
}
// out: body x0 y0 x1 y1 score | head x0 y0 x1 y1 score | has_logit | logit | zoomed | detector runs | prey runs | check logit | check runs | has_head
int prey_run(const uint8_t* img, int w, int h, float* out) {
  prey::FrameResult r;
  if (!g_pipe.Run({img, w, h, w}, &r)) return 0;
  const prey::Box* b[2] = {&r.body, &r.head};
  for (int i = 0; i < 2; ++i) {
    out[i * 5] = b[i]->x0; out[i * 5 + 1] = b[i]->y0; out[i * 5 + 2] = b[i]->x1;
    out[i * 5 + 3] = b[i]->y1; out[i * 5 + 4] = b[i]->score;
  }
  out[10] = r.has_logit; out[11] = r.prey_logit; out[12] = r.zoomed;
  out[13] = r.detector_runs; out[14] = r.prey_runs;
  out[15] = r.check_logit; out[16] = r.check_runs; out[17] = r.has_head;
  return 1;
}
int prey_classify(const uint8_t* crop, float* logit) { return g_pipe.Classify(crop, logit); }
}
