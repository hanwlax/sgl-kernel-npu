sgl_register_operator(
    ID cce_dequant_mxfp8_weight
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_dequant_mxfp8_weight
    ARCH 3510
    VARIANT simt
    SOURCE op_kernel/dequant_mxfp8_weight.cce
)
