// Recording mode: no networks, just camera -> "something moved" -> JPEG files on the card.
//   REC/V00012/00003250.JPG   visit 12, 3.25 s after its first picture
//   REC/LOG.CSV               one line per visit
//   REC/AIM.JPG               a picture from the last start, to check where the camera points
#include "recorder.h"

#include "sdkconfig.h"
#if CONFIG_PREY_RECORD
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "camera.h"
#include "driver/gpio.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "jpeg_decoder.h"
#include "motion.h"
#include "sdcard.h"

namespace {
constexpr char TAG[] = "record";
constexpr char kDir[] = CARD_ROOT "/REC";
constexpr int kBefore = 3;                       // pictures kept from before the movement
constexpr uint32_t kIntervalMs = 1000 / CONFIG_PREY_RECORD_FPS;
constexpr uint32_t kQuietMs = 4000;              // a visit ends after this long without movement
constexpr uint32_t kMaxMs = CONFIG_PREY_RECORD_MAX_SECONDS * 1000u;
constexpr uint64_t kKeepFree = 20 * 1024 * 1024;
constexpr bool kPir = CONFIG_PREY_PIR_GPIO >= 0;

uint32_t NowMs() { return (uint32_t)(esp_timer_get_time() / 1000); }

void Led(bool on) {
  if (CONFIG_PREY_STATUS_LED_GPIO >= 0) gpio_set_level((gpio_num_t)CONFIG_PREY_STATUS_LED_GPIO, on);
}
void Blink(int times, int ms) {
  for (int i = 0; i < times; ++i) {
    Led(true); vTaskDelay(pdMS_TO_TICKS(ms));
    Led(false); vTaskDelay(pdMS_TO_TICKS(ms));
  }
}
void Light(bool on) {
  if (CONFIG_PREY_IR_LED_GPIO >= 0) gpio_set_level((gpio_num_t)CONFIG_PREY_IR_LED_GPIO, on);
}

struct Picture {
  uint8_t* data = nullptr;
  size_t size = 0, room = 0;
  uint32_t ms = 0;
};

bool Keep(Picture* p, const camera_fb_t* fb, uint32_t ms) {
  if (p->room < fb->len) {
    heap_caps_free(p->data);
    p->room = fb->len + 32 * 1024;
    p->data = (uint8_t*)heap_caps_malloc(p->room, MALLOC_CAP_SPIRAM);
    if (!p->data) { p->room = p->size = 0; return false; }
  }
  memcpy(p->data, fb->buf, fb->len);
  p->size = fb->len;
  p->ms = ms;
  return true;
}

bool Save(const char* path, const uint8_t* data, size_t n) {
  FILE* f = fopen(path, "wb");
  if (!f) { ESP_LOGE(TAG, "cannot create %s: %s", path, strerror(errno)); return false; }
  setvbuf(f, nullptr, _IONBF, 0);
  // Through internal RAM in large pieces: the card driver cannot send PSRAM directly.
  constexpr size_t kPiece = 16 * 1024;
  static uint8_t* piece = (uint8_t*)heap_caps_malloc(kPiece, MALLOC_CAP_DMA);
  bool ok = piece != nullptr;
  for (size_t i = 0; ok && i < n; i += kPiece) {
    const size_t k = n - i < kPiece ? n - i : kPiece;
    memcpy(piece, data + i, k);
    ok = fwrite(piece, 1, k, f) == k;
  }
  ok = fclose(f) == 0 && ok;
  if (!ok) { ESP_LOGE(TAG, "writing %s failed", path); unlink(path); }
  return ok;
}

// Shrinks a JPEG to 1/8 and compares it with the background. -1: not a readable picture.
int Changed(prey::Motion& motion, const camera_fb_t* fb) {
  static uint8_t work[3100];
  static size_t room = 0;
  static uint8_t* small = nullptr;
  const size_t need = (size_t)(fb->width / 8) * (fb->height / 8) * 3;
  if (room < need) {
    heap_caps_free(small);
    small = (uint8_t*)heap_caps_malloc(need, MALLOC_CAP_SPIRAM);
    room = small ? need : 0;
    if (!small) return -1;
  }
  esp_jpeg_image_cfg_t c = {};
  c.indata = fb->buf; c.indata_size = fb->len;
  c.outbuf = small; c.outbuf_size = room;
  c.out_format = JPEG_IMAGE_FORMAT_RGB888; c.out_scale = JPEG_IMAGE_SCALE_1_8;
  c.advanced.working_buffer = work; c.advanced.working_buffer_size = sizeof(work);
  esp_jpeg_image_output_t out = {};
  if (esp_jpeg_decode(&c, &out) != ESP_OK || out.width < prey::Motion::kW || out.height < prey::Motion::kH) return -1;
  return motion.Update(small, out.width, out.height);
}

// Highest visit number already on the card.
int LastVisit() {
  int last = 0;
  if (DIR* d = opendir(kDir)) {
    while (dirent* e = readdir(d))
      if (e->d_name[0] == 'V' || e->d_name[0] == 'v') last = std::max(last, atoi(e->d_name + 1));
    closedir(d);
  }
  return last;
}

// Waits, blinking fast, until there is a usable card with room on it.
int WaitForCard() {
  for (;;) {
    if (const esp_err_t e = card_mount(); e != ESP_OK) {
      ESP_LOGE(TAG, "no usable memory card (%s). It must be FAT32, 32 GB or smaller.", esp_err_to_name(e));
    } else if (mkdir(kDir, 0775) != 0 && errno != EEXIST) {
      ESP_LOGE(TAG, "the card cannot be written to: %s", strerror(errno));
      card_unmount();
    } else if (card_free_bytes() < kKeepFree) {
      ESP_LOGE(TAG, "the card is full");
      card_unmount();
    } else {
      const int last = LastVisit();
      ESP_LOGI(TAG, "card ready, %u MB free, %d visits on it", (unsigned)(card_free_bytes() >> 20), last);
      return last;
    }
    Blink(15, 100);
  }
}

// A picture too big for the camera driver's buffer never arrives: ask for smaller ones.
camera_fb_t* Grab() {
  static int quality = CONFIG_PREY_RECORD_JPEG_QUALITY;
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    sensor_t* s = esp_camera_sensor_get();
    if (s && quality < 30) s->set_quality(s, quality += 4);
    ESP_LOGW(TAG, "no picture from the camera; JPEG setting now %d", quality);
  }
  return fb;
}

void Drop(int n) {
  while (n--)
    if (camera_fb_t* fb = esp_camera_fb_get()) esp_camera_fb_return(fb);
}
}  // namespace

void RecorderRun() {
  if (CONFIG_PREY_STATUS_LED_GPIO >= 0) gpio_set_direction((gpio_num_t)CONFIG_PREY_STATUS_LED_GPIO, GPIO_MODE_OUTPUT);
  Light(true);
  if (const esp_err_t e = camera_start(); e != ESP_OK) {
    ESP_LOGE(TAG, "camera init failed: %s (check board choice in menuconfig)", esp_err_to_name(e));
    for (;;) Blink(1, 1000);
  }
  int visit = WaitForCard();
  Drop(10);  // let the exposure settle
  if (camera_fb_t* fb = Grab()) {
    char path[40];
    snprintf(path, sizeof(path), "%s/AIM.JPG", kDir);
    if (Save(path, fb->buf, fb->len))
      ESP_LOGI(TAG, "test picture saved: %ux%u, %u KB", (unsigned)fb->width, (unsigned)fb->height, (unsigned)(fb->len / 1024));
    esp_camera_fb_return(fb);
  }
  Blink(3, 400);
  Light(!kPir);

  static prey::Motion motion(CONFIG_PREY_RECORD_SENSITIVITY);
  static Picture before[kBefore];
  int next_before = 0;
  bool recording = false;
  uint32_t start = 0, last_motion = 0, last_picture = 0;
  int pictures = 0, seen = 0, peak = 0;
  char dir[32], path[48];

  for (;;) {
    vTaskDelay(1);
    const bool pir = kPir && gpio_get_level((gpio_num_t)CONFIG_PREY_PIR_GPIO);
    if (kPir && !recording && !pir) { vTaskDelay(pdMS_TO_TICKS(20)); continue; }
    if (kPir && !recording) { Light(true); Drop(2); }
    if (const uint32_t gap = NowMs() - last_picture; gap < kIntervalMs) vTaskDelay(pdMS_TO_TICKS(kIntervalMs - gap));
    camera_fb_t* fb = Grab();
    if (!fb) continue;
    const uint32_t now = last_picture = NowMs();

    // Looking for movement costs time, so while recording only every third picture is checked.
    bool moved = pir;
    if (!kPir && (!recording || ++seen % 3 == 0)) {
      const int cells = Changed(motion, fb);
      if (cells > peak) peak = cells;
      moved = cells >= CONFIG_PREY_RECORD_MIN_CELLS;
    }
    if (moved) last_motion = now;

    bool ok = true;
    if (!recording && moved) {
      recording = true;
      pictures = seen = 0;
      snprintf(dir, sizeof(dir), "%s/V%05d", kDir, ++visit);
      ok = mkdir(dir, 0775) == 0;
      start = now;
      for (int i = 0; i < kBefore; ++i)     // the oldest picture sets the clock
        if (const Picture& p = before[i]; p.size && now - p.ms < 2000 && now - p.ms > now - start) start = p.ms;
      for (int i = 0; i < kBefore && ok; ++i) {
        Picture& p = before[(next_before + i) % kBefore];
        if (p.size && now - p.ms < 2000) {
          snprintf(path, sizeof(path), "%s/%08u.JPG", dir, (unsigned)(p.ms - start));
          ok = Save(path, p.data, p.size);
          pictures += ok;
        }
        p.size = 0;
      }
      ESP_LOGI(TAG, "visit %d starts", visit);
    }
    if (recording && ok) {
      snprintf(path, sizeof(path), "%s/%08u.JPG", dir, (unsigned)(now - start));
      ok = Save(path, fb->buf, fb->len);
      pictures += ok;
    } else if (!recording && !kPir) {
      if (Keep(&before[next_before], fb, now)) next_before = (next_before + 1) % kBefore;
    }
    esp_camera_fb_return(fb);

    const bool too_long = recording && now - start > kMaxMs;
    if (recording && (!ok || too_long || now - last_motion > kQuietMs)) {
      recording = false;
      Light(!kPir);
      ESP_LOGI(TAG, "visit %d: %d pictures in %u s", visit, pictures, (unsigned)((now - start) / 1000));
      snprintf(path, sizeof(path), "%s/LOG.CSV", kDir);
      if (FILE* f = ok ? fopen(path, "a") : nullptr) {
        fseek(f, 0, SEEK_END);
        if (ftell(f) == 0) fprintf(f, "visit,pictures,seconds,most_cells_changed,minutes_since_power_on\n");
        fprintf(f, "%d,%d,%u,%d,%u\n", visit, pictures, (unsigned)((now - start) / 1000), peak, (unsigned)(now / 60000));
        fclose(f);
      }
      peak = 0;
      if (too_long) motion.Reset();         // whatever it is, it belongs to the scene now
      if (!ok || card_free_bytes() < kKeepFree) {
        card_unmount();
        visit = WaitForCard();
        motion.Reset();
      } else {
        Blink(1, 60);
      }
    }
  }
}
#else
void RecorderRun() {}
#endif
