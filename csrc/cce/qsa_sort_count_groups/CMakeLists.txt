sgl_register_operator(
    ID cce_qsa_sort_count_groups
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_qsa_sort_count_groups
    ARCH 3510
    VARIANT simt
    SOURCE op_kernel/qsa_sort_count_groups.cce
)
