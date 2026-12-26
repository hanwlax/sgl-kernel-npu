# Include Lexus25 in full Ascend 950 builds unless explicitly disabled.
if(NOT "$ENV{SGL_LEXUS25_CCE}" STREQUAL "0")
    sgl_register_operator(
        ID cce_lexus25
        EXECUTION_UNIT CCE
        SUPPORTED_ARCHS 3510
        TORCH_ADAPTER torch_adapter.cpp
    )
    sgl_register_cce_kernel(
        ID cce_lexus25
        ARCH 3510
        VARIANT simt
        SOURCE op_kernel/lexus25.cce
    )
endif()
