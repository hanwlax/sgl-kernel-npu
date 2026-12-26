sgl_register_operator(
    ID cce_row_transfer
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_row_transfer
    ARCH 3510
    VARIANT simt
    SOURCE op_kernel/row_transfer.cce
)
