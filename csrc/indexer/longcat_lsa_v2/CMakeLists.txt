cmake_minimum_required(VERSION 3.20)
# CANN enumerates every indexer subdirectory to discover ACLNN declarations.
# These Torch adapters are built separately for the LongCat wheel.
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    return()
endif()
project(longcat_lsa_v2 LANGUAGES CXX)

get_filename_component(SGL_KERNEL_CSRC "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
include("${SGL_KERNEL_CSRC}/cmake/torch.cmake")

set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
if(NOT ASCEND_CANN_PACKAGE_PATH)
    message(FATAL_ERROR "Source the Ascend CANN set_env.sh before configuring")
endif()

find_library(TORCH_NPU_LIBRARY torch_npu PATHS "${torch_npu_root}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(ACL_LIBRARY ascendcl PATHS "${ASCEND_CANN_PACKAGE_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)
find_library(NNOPBASE_LIBRARY nnopbase PATHS "${ASCEND_CANN_PACKAGE_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)

add_library(longcat_qli_v2_probe SHARED qli_v2.cpp)
target_include_directories(longcat_qli_v2_probe PRIVATE "${SGL_KERNEL_CSRC}/aclnn_torch_adapter")
target_link_libraries(longcat_qli_v2_probe PRIVATE "${NNOPBASE_LIBRARY}" ${CMAKE_DL_LIBS})
set_target_properties(longcat_qli_v2_probe PROPERTIES
    CXX_EXTENSIONS OFF CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

set(SOC_VERSION Ascend950DT_9582 CACHE STRING "Ascend 950 compiler target")
# Keep device-side partitioning in sync with the host launch and workspace.
set(longcat_cube_cores 32)
if(SOC_VERSION STREQUAL "Ascend950DT_9572")
    set(longcat_cube_cores 28)
endif()
set(RUN_MODE npu)
set(vendor_indexer "${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/lightning_indexer_v2/op_kernel")
include("${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
ascendc_library(longcat_exact_device STATIC exact_lsa_kernel.cpp restore_windows.cpp decode_metadata.cpp)
ascendc_include_directories(longcat_exact_device PRIVATE "${vendor_indexer}")
ascendc_compile_definitions(longcat_exact_device PRIVATE
    LC_LSA_REDUCE_PAIR=1 LONGCAT_LSA_CUBE_CORES=${longcat_cube_cores})

add_library(longcat_lsa_v2_exact SHARED torch_adapter.cpp)
target_compile_definitions(longcat_lsa_v2_exact PRIVATE LONGCAT_LSA_CUBE_CORES=${longcat_cube_cores})
target_link_libraries(longcat_lsa_v2_exact PRIVATE longcat_exact_device)

foreach(adapter IN ITEMS longcat_qli_v2_probe longcat_lsa_v2_exact)
    target_compile_features(${adapter} PRIVATE cxx_std_17)
    target_compile_options(${adapter} PRIVATE ${torch_flags})
    target_include_directories(${adapter} PRIVATE
        "${torch_npu_root}/include" "${ASCEND_CANN_PACKAGE_PATH}/include" ${Python3_INCLUDE_DIRS})
    target_link_libraries(${adapter} PRIVATE ${TORCH_LIBRARIES} "${TORCH_NPU_LIBRARY}" "${ACL_LIBRARY}")
endforeach()

install(TARGETS longcat_qli_v2_probe longcat_lsa_v2_exact LIBRARY DESTINATION lib)
