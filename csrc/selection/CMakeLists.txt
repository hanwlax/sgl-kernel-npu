sgl_register_operator(
    ID moba_topk
    EXECUTION_UNIT HOST
    SUPPORTED_ARCHS 2201 3510
    CPP_SOURCES moba_topk.cpp
    TORCH_ADAPTER torch_adapter.cpp
)
