"""ldm_patched.modules.model_management 的最小替身。

easy_dwpose 只在模块加载时调用 get_torch_device()，这里给个等价实现，
不引入 ComfyUI 的显存管理逻辑。
"""
import torch


def get_torch_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unet_offload_device():
    return torch.device("cpu")


def soft_empty_cache(*args, **kwargs):
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def should_use_fp16(*args, **kwargs):
    return torch.cuda.is_available()


def get_free_memory(dev=None, torch_free_too=False):
    try:
        free, _total = torch.cuda.mem_get_info()
    except Exception:
        free = 0
    return (free, free) if torch_free_too else free
