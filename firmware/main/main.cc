// Cat-flap prey detector: camera -> two-stage int8 networks -> verdict -> lock.
#include <cinttypes>
#include <cstdio>
#include <cstring>

#include "camera.h"
#include "decision.h"
#include "driver/gpio.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_nn_multicore.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "pipeline.h"
#include "recorder.h"

extern const uint8_t det_start[] asm("_binary_detector_tflite_start");
extern const uint8_t det_end[] asm("_binary_detector_tflite_end");
extern const uint8_t chk_start[] asm("_binary_check_tflite_start");
extern const uint8_t chk_end[] asm("_binary_check_tflite_end");
extern const uint8_t cls_start[] asm("_binary_prey_tflite_start");
extern const uint8_t cls_end[] asm("_binary_prey_tflite_end");

namespace {
constexpr char TAG[] = "prey";
// The shipped models need 222 KB here, including ESP-NN's own buffers (the PC build,
// which uses reference kernels, needs only 197 KB).
constexpr size_t kScratch = 240 * 1024, kPersistent = 288 * 1024;

uint32_t NowUs() { return (uint32_t)esp_timer_get_time(); }

uint8_t* Alloc(size_t n, uint32_t caps) {
  return (uint8_t*)heap_caps_aligned_alloc(16, n, caps | MALLOC_CAP_8BIT);
}

// The networks read their weights from here on every run, and PSRAM is faster than flash.
const uint8_t* InPsram(const uint8_t* start, const uint8_t* end) {
  uint8_t* copy = Alloc(end - start, MALLOC_CAP_SPIRAM);
  if (!copy) { ESP_LOGW(TAG, "no PSRAM for a model: reading it from flash (slower)"); return start; }
  memcpy(copy, start, end - start);
  return copy;
}

void ConfigureOutput(int pin, int level) {
  if (pin < 0) return;
  gpio_set_level((gpio_num_t)pin, level);
  gpio_set_direction((gpio_num_t)pin, GPIO_MODE_OUTPUT);
  gpio_set_level((gpio_num_t)pin, level);
}

void SetLock(bool locked) {
#if CONFIG_PREY_LOCK_ACTIVE_HIGH
  const int level = locked;
#else
  const int level = !locked;
#endif
  if (CONFIG_PREY_LOCK_GPIO >= 0) gpio_set_level((gpio_num_t)CONFIG_PREY_LOCK_GPIO, level);
}

bool ShouldLock(prey::Verdict v) {
#if CONFIG_PREY_LOCK_UNTIL_CLEAR
  return v != prey::Verdict::kCatClear;
#else
  return v == prey::Verdict::kCatWithPrey;
#endif
}

#if CONFIG_PREY_REPLAY
// Runs the pipeline on 8-bit frames stored back to back in the "frames"
// partition (host/make_frames.py writes them), without needing a camera.
void Replay(prey::Pipeline& pipe) {
  const esp_partition_t* p =
      esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "frames");
  uint32_t head[4] = {0};  // magic, count, width, height
  if (!p || esp_partition_read(p, 0, head, sizeof(head)) != ESP_OK || head[0] != 0x59455250 ||
      !head[2] || !head[3] || head[2] > 1600 || head[3] > 1200) {
    ESP_LOGE(TAG, "no replay frames in flash");
    return;
  }
  const int w = (int)head[2], h = (int)head[3];
  const size_t kFrame = (size_t)w * h;
  uint8_t* buf = Alloc(kFrame, MALLOC_CAP_SPIRAM);
  if (!buf) { ESP_LOGE(TAG, "no memory for a replay frame"); return; }
  for (uint32_t i = 0; i < head[1] && 4096 + (i + 1) * kFrame <= p->size; ++i) {
    ESP_ERROR_CHECK(esp_partition_read(p, 4096 + i * kFrame, buf, kFrame));
    prey::FrameResult r;
    const bool ok = pipe.Run({buf, w, h, w}, &r);
    printf("REPLAY %u ok=%d body=%.4f head=%.4f box=%.4f,%.4f,%.4f,%.4f judged=%d logit=%.4f ms=%u+%u\n",
           (unsigned)i, ok, r.body.score, r.head.score, r.head.x0, r.head.y0, r.head.x1, r.head.y1,
           r.has_logit, r.prey_logit, (unsigned)(r.detect_us / 1000), (unsigned)(r.classify_us / 1000));
    vTaskDelay(1);
  }
  printf("REPLAY done, main stack left %u bytes\n", (unsigned)uxTaskGetStackHighWaterMark(nullptr));
}
#endif
}  // namespace

extern "C" void app_main() {
  ConfigureOutput(CONFIG_PREY_LOCK_GPIO, 0);
  SetLock(ShouldLock(prey::Verdict::kNoCat));
  ConfigureOutput(CONFIG_PREY_IR_LED_GPIO, CONFIG_PREY_PIR_GPIO < 0);
  if (CONFIG_PREY_PIR_GPIO >= 0) {
    gpio_set_direction((gpio_num_t)CONFIG_PREY_PIR_GPIO, GPIO_MODE_INPUT);
    gpio_set_pull_mode((gpio_num_t)CONFIG_PREY_PIR_GPIO, GPIO_PULLDOWN_ONLY);
  }

#if CONFIG_PREY_RECORD
  SetLock(false);   // nothing is being judged, so the flap stays open
  RecorderRun();
  return;
#endif

  // Scratch first, while the largest internal RAM block is still free: internal SRAM
  // is several times faster than PSRAM.
  static prey::Pipeline pipe;
  uint8_t* scratch = Alloc(kScratch, MALLOC_CAP_INTERNAL);
  ESP_LOGI(TAG, "scratch: %u KB in %s", (unsigned)(kScratch / 1024), scratch ? "internal RAM" : "PSRAM (slower)");
  if (!scratch) scratch = Alloc(kScratch, MALLOC_CAP_SPIRAM);
  uint8_t* persistent = Alloc(kPersistent, MALLOC_CAP_SPIRAM);
  // Let the heavier layers use both cores. Results are identical to using one.
  esp_nn_dual_core_enable();
  ESP_LOGI(TAG, "networks run on %s", esp_nn_dual_core_active() ? "both cores" : "one core (slower)");
  // Shortcuts that save time without changing verdicts (measured; see training/README.md).
  prey::PipelineConfig cfg;
  cfg.sure_prey = 1.5f; cfg.sure_clear = -2.5f;
#if !CONFIG_PREY_REPLAY   // replayed pictures are unrelated to each other
  cfg.follow = 2;
#endif
  if (!scratch || !persistent ||
      !pipe.Init(InPsram(det_start, det_end), InPsram(chk_start, chk_end), InPsram(cls_start, cls_end), scratch, kScratch,
                 persistent, kPersistent, cfg, NowUs)) {
    ESP_LOGE(TAG, "model setup failed (PSRAM disabled, or kScratch too small for a new model?)");
    return;
  }
#if CONFIG_PREY_REPLAY
  Replay(pipe);
  return;
#endif
  if (esp_err_t e = camera_start(); e != ESP_OK) {
    ESP_LOGE(TAG, "camera init failed: %s (check board choice in menuconfig)", esp_err_to_name(e));
    return;
  }

  prey::DecisionConfig dc;
  dc.prey_logit = CONFIG_PREY_LOGIT_THRESHOLD_X100 / 100.f;
  dc.prey_hold_ms = CONFIG_PREY_HOLD_SECONDS * 1000u;
  prey::Decision decision(dc);
  prey::Verdict last = prey::Verdict::kNoCat;

  int64_t last_motion_us = 0;
  bool awake = CONFIG_PREY_PIR_GPIO < 0;
  for (;;) {
    if (CONFIG_PREY_PIR_GPIO >= 0) {
      const int64_t now = esp_timer_get_time();
      if (gpio_get_level((gpio_num_t)CONFIG_PREY_PIR_GPIO)) last_motion_us = now;
      const bool want = last_motion_us && now - last_motion_us < CONFIG_PREY_PIR_SECONDS * 1000000LL;
      if (want != awake) {
        awake = want;
        if (CONFIG_PREY_IR_LED_GPIO >= 0) gpio_set_level((gpio_num_t)CONFIG_PREY_IR_LED_GPIO, awake);
        ESP_LOGI(TAG, "%s", awake ? "motion" : "idle");
        // Frames already in the queue predate the light: drop them.
        for (int i = 0; awake && i < 2; ++i)
          if (camera_fb_t* old = esp_camera_fb_get()) esp_camera_fb_return(old);
      }
      if (!awake) {                       // keep the hold timer and the lock up to date
        const prey::Verdict v = decision.Update((uint32_t)(now / 1000), false, false, 0.f);
        SetLock(ShouldLock(v));
        if (v != last) { ESP_LOGW(TAG, ">>> %s", prey::ToString(v)); last = v; }
        vTaskDelay(pdMS_TO_TICKS(20));
        continue;
      }
    }
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) { vTaskDelay(pdMS_TO_TICKS(50)); continue; }
    prey::FrameResult r;
    const bool ok = pipe.Run({fb->buf, (int)fb->width, (int)fb->height, (int)fb->width}, &r);
    esp_camera_fb_return(fb);
    if (!ok) { ESP_LOGE(TAG, "inference failed"); vTaskDelay(pdMS_TO_TICKS(100)); continue; }

    const bool cat = r.has_body || r.has_head;
    const prey::Verdict v =
        decision.Update((uint32_t)(esp_timer_get_time() / 1000), cat, r.has_logit, r.prey_logit);
    SetLock(ShouldLock(v));
    if (v != last) { ESP_LOGW(TAG, ">>> %s", prey::ToString(v)); last = v; }
    if (cat) {
      ESP_LOGI(TAG, "body %.2f head %.2f prey_logit %s%.2f mean %.2f | %" PRIu32 "+%" PRIu32 " ms",
               r.body.score, r.head.score, r.has_logit ? "" : "(none) ", r.prey_logit,
               decision.mean_logit(), r.detect_us / 1000, r.classify_us / 1000);
    }
    vTaskDelay(1);  // let the idle task feed the watchdog
  }
}
