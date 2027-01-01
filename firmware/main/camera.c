#include "camera.h"

#include "camera_pins.h"
#include "esp_camera.h"

esp_err_t camera_start(void) {
  const camera_config_t c = {
      .pin_pwdn = PIN_PWDN, .pin_reset = PIN_RESET, .pin_xclk = PIN_XCLK,
      .pin_sccb_sda = PIN_SDA, .pin_sccb_scl = PIN_SCL,
      .pin_d7 = PIN_D7, .pin_d6 = PIN_D6, .pin_d5 = PIN_D5, .pin_d4 = PIN_D4,
      .pin_d3 = PIN_D3, .pin_d2 = PIN_D2, .pin_d1 = PIN_D1, .pin_d0 = PIN_D0,
      .pin_vsync = PIN_VSYNC, .pin_href = PIN_HREF, .pin_pclk = PIN_PCLK,
      .xclk_freq_hz = 20000000,
      .ledc_timer = LEDC_TIMER_0, .ledc_channel = LEDC_CHANNEL_0,
#if CONFIG_PREY_RECORD
      .pixel_format = PIXFORMAT_JPEG, .jpeg_quality = CONFIG_PREY_RECORD_JPEG_QUALITY,
#else
      .pixel_format = PIXFORMAT_GRAYSCALE,
#endif
#if CONFIG_PREY_FRAME_UXGA
      .frame_size = FRAMESIZE_UXGA,
#elif CONFIG_PREY_FRAME_XGA
      .frame_size = FRAMESIZE_XGA,
#else
      .frame_size = FRAMESIZE_VGA,
#endif
      .fb_count = 2,
      .fb_location = CAMERA_FB_IN_PSRAM,
      .grab_mode = CAMERA_GRAB_LATEST,
  };
  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) return err;
  sensor_t *s = esp_camera_sensor_get();
  s->set_gain_ctrl(s, 1);
  s->set_exposure_ctrl(s, 1);
  s->set_aec2(s, 1);                          // night exposure algorithm
  s->set_gainceiling(s, GAINCEILING_16X);
#if CONFIG_PREY_FLIP
  s->set_vflip(s, 1);
  s->set_hmirror(s, 1);
#endif
  return ESP_OK;
}
