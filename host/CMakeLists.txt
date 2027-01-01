# Builds the firmware's prey_core (unchanged) for the PC, on TFLite-Micro's
# reference kernels, plus unit tests.
#   cmake -S host -B build-host -DTFLM_DIR=/path/to/esp-tflite-micro && cmake --build build-host -j
cmake_minimum_required(VERSION 3.16)
project(prey_host CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(TFLM_DIR "" CACHE PATH "Checkout of github.com/espressif/esp-tflite-micro")
if(NOT EXISTS ${TFLM_DIR}/tensorflow/lite/micro)
  message(FATAL_ERROR "Set -DTFLM_DIR to an esp-tflite-micro checkout")
endif()
set(L ${TFLM_DIR}/tensorflow/lite)
set(CORE ${CMAKE_CURRENT_SOURCE_DIR}/../firmware/components/prey_core)

set(K ${L}/micro/kernels)
file(GLOB TFLM_SRCS ${L}/micro/*.cc ${L}/micro/memory_planner/*.cc ${L}/micro/arena_allocator/*.cc
     ${L}/micro/tflite_bridge/*.cc ${L}/core/c/*.cc ${L}/core/api/*.cc ${L}/kernels/*.cc
     ${L}/kernels/internal/*.cc ${L}/kernels/internal/reference/*.cc ${L}/schema/*.cc
     ${TFLM_DIR}/tensorflow/compiler/mlir/lite/core/api/*.cc
     ${TFLM_DIR}/tensorflow/compiler/mlir/lite/schema/*.cc)
file(GLOB KERNELS ${K}/*.cc ${K}/internal/*.cc ${K}/internal/reference/*.cc)
list(APPEND TFLM_SRCS ${KERNELS})
list(FILTER TFLM_SRCS EXCLUDE REGEX "(_test|test_helpers|test_helper_custom_ops|mock_).*\\.cc$")
add_library(tflm STATIC ${TFLM_SRCS})
target_include_directories(tflm PUBLIC ${TFLM_DIR} ${TFLM_DIR}/third_party/flatbuffers/include
  ${TFLM_DIR}/third_party/gemmlowp ${TFLM_DIR}/third_party/kissfft ${TFLM_DIR}/third_party/ruy)
target_compile_definitions(tflm PUBLIC TF_LITE_STATIC_MEMORY)
target_compile_options(tflm PRIVATE -w -O2 PUBLIC -fno-rtti)

add_library(prey SHARED ${CORE}/src/image_ops.cc ${CORE}/src/motion.cc ${CORE}/src/decision.cc ${CORE}/src/pipeline.cc c_api.cc)
target_include_directories(prey PUBLIC ${CORE}/include)
target_link_libraries(prey PRIVATE -Wl,--gc-sections tflm)

add_executable(core_test core_test.cc)
target_link_libraries(core_test prey)
enable_testing()
add_test(NAME core COMMAND core_test)
