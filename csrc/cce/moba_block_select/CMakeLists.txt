sgl_register_operator(
    ID cce_moba_block_select
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_moba_block_select
    ARCH 3510
    VARIANT simt
    SOURCE op_kernel/moba_block_select.cce
)
