# The optional Ascend 950 DSL compiler is a build-time dependency.
if(NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    if("glm_kda_pd_verify" IN_LIST ASCEND_OP_NAME)
        message(FATAL_ERROR "glm_kda_pd_verify requires --soc=ascend950")
    endif()
    return()
endif()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c "from catlass.tla.runtime import make_fake_tensor"
                RESULT_VARIABLE glm_dsl_status OUTPUT_QUIET ERROR_QUIET)
if(NOT glm_dsl_status EQUAL 0)
    if("glm_kda_pd_verify" IN_LIST ASCEND_OP_NAME)
        message(FATAL_ERROR "glm_kda_pd_verify requires the CATLASS Python DSL compiler")
    endif()
    message(STATUS "Skipping glm_kda_pd_verify: CATLASS DSL compiler unavailable")
    return()
endif()

set(glm_kernel_dir "${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel")
set(glm_bundle "${CMAKE_CURRENT_BINARY_DIR}/glm_pd_kernels.inc")
add_custom_command(OUTPUT "${glm_bundle}"
    COMMAND "${Python3_EXECUTABLE}" "${glm_kernel_dir}/build_bundle.py" "${glm_bundle}"
    DEPENDS "${glm_kernel_dir}/build_bundle.py" "${glm_kernel_dir}/glm_kda_pd_verify.py"
            "${glm_kernel_dir}/glm_kda_pd_verify_legacy.py"
    VERBATIM)
add_op_to_compiled_list()
add_modules_sources(OPTYPE glm_kda_pd_verify ACLNNTYPE aclnn_exclude)
add_custom_target(glm_pd_dsl_bundle DEPENDS "${glm_bundle}")
add_dependencies(${OPHOST_NAME}_opapi_obj glm_pd_dsl_bundle)
target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(${OPHOST_NAME}_opapi_obj PUBLIC tiling_api platform)
if(TARGET cust_opapi)
    target_link_libraries(cust_opapi PRIVATE tiling_api platform)
endif()
