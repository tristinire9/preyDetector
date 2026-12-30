#include "decision.h"

#include <algorithm>

namespace prey {

const char* ToString(Verdict v) {
  switch (v) {
    case Verdict::kNoCat: return "NO_CAT";
    case Verdict::kCatUndecided: return "CAT_UNDECIDED";
    case Verdict::kCatClear: return "CAT_CLEAR";
    case Verdict::kCatWithPrey: return "CAT_WITH_PREY";
  }
  return "?";
}

void Decision::ResetVisit() { n_ = head_ = 0; in_visit_ = false; }

float Decision::mean_logit() const {
  if (!n_) return 0.f;
  float s = 0;
  for (int i = 0; i < n_; ++i) s += win_[i];
  return s / n_;
}

Verdict Decision::Update(uint32_t now, bool cat, bool has_logit, float logit) {
  if (cat) { in_visit_ = true; last_cat_ms_ = now; }
  else if (in_visit_ && now - last_cat_ms_ >= c_.visit_timeout_ms) ResetVisit();

  if (cat && has_logit) {
    // Clip so that one wildly confident frame cannot outvote the others.
    win_[head_] = std::min(4.f, std::max(-4.f, logit));
    head_ = (head_ + 1) % kWindow;
    n_ = std::min(n_ + 1, (int)kWindow);
  }
  const float m = mean_logit();
  if (in_visit_ && n_ >= c_.min_frames_prey && m > c_.prey_logit) {
    v_ = Verdict::kCatWithPrey;
    prey_ms_ = now;
    return v_;
  }
  // The hold stops a cat from "clearing" itself by briefly turning its head.
  if (v_ == Verdict::kCatWithPrey && now - prey_ms_ < c_.prey_hold_ms) return v_;
  if (!in_visit_) v_ = Verdict::kNoCat;
  else if (n_ >= c_.min_frames_clear && m < c_.clear_logit) v_ = Verdict::kCatClear;
  else v_ = Verdict::kCatUndecided;
  return v_;
}

}  // namespace prey
