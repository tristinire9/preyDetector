#pragma once
#include <stdint.h>
#include "esp_err.h"
#ifdef __cplusplus
extern "C" {
#endif
#define CARD_ROOT "/sd"
esp_err_t card_mount(void);     // never formats: a card it cannot read is left alone
void card_unmount(void);
uint64_t card_free_bytes(void);  // 0 if unknown
#ifdef __cplusplus
}
#endif
