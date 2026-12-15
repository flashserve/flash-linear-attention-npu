# Copyright (c) 2026 Tianjin University, Ltd.

add_sources("--npu-arch=dav-3510 --cce-auto-sync=off -DENABLE_CV_COMM_VIA_SSBUF=true")
target_include_directories(chunk_kda_fwd_obj BEFORE PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/tikcpp/tikcfw)

# A5 specializes normalization, beta and the exponent domain at compile time.
# Split the existing Prepare policies across translation units for parallel builds.
foreach(norm RANGE 0 1)
    foreach(beta RANGE 0 2)
        foreach(exp2 RANGE 0 1)
            set(variant "${CMAKE_CURRENT_BINARY_DIR}/prepare_${norm}_${beta}_${exp2}.cpp")
            file(GENERATE OUTPUT "${variant}" CONTENT
                "#define KDA_PREPARE_KEY ${norm}, ${beta}, ${exp2}\n#include \"chunk_kda_fwd.cpp\"\n")
            set_source_files_properties("${variant}" PROPERTIES COMPILE_FLAGS "${COMPILE_FLAGS}")
            target_sources(chunk_kda_fwd_obj PRIVATE "${variant}")
        endforeach()
    endforeach()
endforeach()
