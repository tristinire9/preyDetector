#pragma once
#include "esp_err.h"
#ifdef __cplusplus
extern "C" {
#endif
esp_err_t camera_start(void);  // size from menuconfig, 8-bit greyscale, buffers in PSRAM
#ifdef __cplusplus
}
#endif
