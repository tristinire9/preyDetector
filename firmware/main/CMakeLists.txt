idf_component_register(
    SRCS "main.cc" "camera.c"
    INCLUDE_DIRS "."
    PRIV_REQUIRES prey_core esp-nn esp32-camera esp_driver_gpio esp_timer esp_psram esp_partition)
