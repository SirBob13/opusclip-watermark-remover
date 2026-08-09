from src.gpu import get_gpu_info
def test_gpu_query_is_safe():
    assert isinstance(get_gpu_info().available,bool)
