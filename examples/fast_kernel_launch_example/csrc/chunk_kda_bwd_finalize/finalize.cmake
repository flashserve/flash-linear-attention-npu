# Copyright (c) 2026 Tianjin University, Ltd.
# The production vector headers select gate and beta types at compile time.
# Build all four combinations into this operator's object target.
target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
foreach(gate IN ITEMS bfloat16_t float)
    foreach(beta IN ITEMS bfloat16_t float)
        set(kernel "${CMAKE_CURRENT_BINARY_DIR}/finalize_${gate}_${beta}.cpp")
        configure_file(../chunk_kda_bwd_finalize_kernel.cpp "${kernel}" COPYONLY)
        set_source_files_properties("${kernel}" PROPERTIES
            COMPILE_FLAGS "${COMPILE_FLAGS}"
            COMPILE_DEFINITIONS "DTYPE_RAW_G=${gate};DTYPE_D_G=${gate};DTYPE_BETA=${beta};DTYPE_D_BETA=${beta}")
        target_sources(${TARGET_NAME} PRIVATE "${kernel}")
    endforeach()
endforeach()
