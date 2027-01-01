// microSD card on SPI.
#include "sdcard.h"

#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "esp_vfs_fat.h"
#include "sdkconfig.h"
#include "sdmmc_cmd.h"

#if CONFIG_PREY_RECORD
static sdmmc_card_t *card;

esp_err_t card_mount(void) {
  sdmmc_host_t host = SDSPI_HOST_DEFAULT();
  const spi_bus_config_t bus = {
      .mosi_io_num = CONFIG_PREY_SD_MOSI, .miso_io_num = CONFIG_PREY_SD_MISO,
      .sclk_io_num = CONFIG_PREY_SD_SCK, .quadwp_io_num = -1, .quadhd_io_num = -1,
      .max_transfer_sz = 16 * 1024,
  };
  esp_err_t err = spi_bus_initialize(host.slot, &bus, SDSPI_DEFAULT_DMA);
  if (err != ESP_OK) return err;
  sdspi_device_config_t slot = SDSPI_DEVICE_CONFIG_DEFAULT();
  slot.host_id = host.slot;
  slot.gpio_cs = CONFIG_PREY_SD_CS;
  const esp_vfs_fat_sdmmc_mount_config_t mount = {
      .format_if_mount_failed = false, .max_files = 3, .allocation_unit_size = 0};
  err = esp_vfs_fat_sdspi_mount(CARD_ROOT, &host, &slot, &mount, &card);
  if (err != ESP_OK) {
    card = NULL;
    spi_bus_free(host.slot);
  }
  return err;
}

void card_unmount(void) {
  if (!card) return;
  const int slot = SDSPI_DEFAULT_HOST;
  esp_vfs_fat_sdcard_unmount(CARD_ROOT, card);
  card = NULL;
  spi_bus_free(slot);
}

uint64_t card_free_bytes(void) {
  uint64_t total = 0, left = 0;
  return esp_vfs_fat_info(CARD_ROOT, &total, &left) == ESP_OK ? left : 0;
}
#endif
