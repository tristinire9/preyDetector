#pragma once
#include "sdkconfig.h"
#if CONFIG_PREY_BOARD_DFROBOT_AI_CAM  // DFR1154; IR LEDs on GPIO 47
#define PIN_XCLK 5
#define PIN_SDA 8
#define PIN_SCL 9
#define PIN_D7 4
#define PIN_D6 6
#define PIN_D5 7
#define PIN_D4 14
#define PIN_D3 17
#define PIN_D2 21
#define PIN_D1 18
#define PIN_D0 16
#define PIN_VSYNC 1
#define PIN_HREF 2
#define PIN_PCLK 15
#elif CONFIG_PREY_BOARD_XIAO_S3_SENSE
#define PIN_XCLK 10
#define PIN_SDA 40
#define PIN_SCL 39
#define PIN_D7 48
#define PIN_D6 11
#define PIN_D5 12
#define PIN_D4 14
#define PIN_D3 16
#define PIN_D2 18
#define PIN_D1 17
#define PIN_D0 15
#define PIN_VSYNC 38
#define PIN_HREF 47
#define PIN_PCLK 13
#else  // ESP32-S3-EYE, Freenove S3 CAM; edit here for a custom board
#define PIN_XCLK 15
#define PIN_SDA 4
#define PIN_SCL 5
#define PIN_D7 16
#define PIN_D6 17
#define PIN_D5 18
#define PIN_D4 12
#define PIN_D3 10
#define PIN_D2 8
#define PIN_D1 9
#define PIN_D0 11
#define PIN_VSYNC 6
#define PIN_HREF 7
#define PIN_PCLK 13
#endif
#define PIN_PWDN -1
#define PIN_RESET -1
