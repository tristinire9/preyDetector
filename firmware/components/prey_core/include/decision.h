// Turns noisy per-frame scores into one decision per cat visit.
#pragma once
#include <cstdint>

namespace prey {

enum class Verdict : uint8_t { kNoCat, kCatUndecided, kCatClear, kCatWithPrey };
const char* ToString(Verdict v);

struct DecisionConfig {
  float prey_logit = -0.5f;      // windowed mean logit above this => prey
  float clear_logit = -1.f;     // windowed mean logit below this => clear
  int min_frames_prey = 2;      // usable mouth views needed before each verdict
  int min_frames_clear = 3;
  uint32_t visit_timeout_ms = 4000;   // no cat for this long ends the visit
  uint32_t prey_hold_ms = 60000;      // a prey verdict sticks at least this long
};

class Decision {
 public:
  explicit Decision(const DecisionConfig& c) : c_(c) {}
  // cat: a cat (head or body) is in frame. has_logit: the mouth was visible and
  // large enough to classify.
  Verdict Update(uint32_t now_ms, bool cat, bool has_logit, float logit);
  Verdict verdict() const { return v_; }
  float mean_logit() const;

 private:
  static constexpr int kWindow = 6;
  void ResetVisit();
  DecisionConfig c_;
  float win_[kWindow] = {0};
  int n_ = 0, head_ = 0;
  bool in_visit_ = false;
  uint32_t last_cat_ms_ = 0, prey_ms_ = 0;
  Verdict v_ = Verdict::kNoCat;
};

}  // namespace prey
