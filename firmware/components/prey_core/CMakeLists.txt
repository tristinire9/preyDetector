idf_component_register(
    SRCS "src/image_ops.cc" "src/motion.cc" "src/decision.cc" "src/pipeline.cc"
    INCLUDE_DIRS "include"
    PRIV_REQUIRES esp-tflite-micro
    EMBED_FILES "models/detector.tflite" "models/check.tflite" "models/prey.tflite")
target_compile_options(${COMPONENT_LIB} PRIVATE -O2)
