import torch

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_npu
        if torch.npu.is_available():
            return "npu"
    except ImportError:
        pass
    return "cpu"

def is_npu_available():
    try:
        import torch_npu
        return torch.npu.is_available()
    except ImportError:
        return False

def device_str_to_torch(device_str=None):
    if device_str is None:
        device_str = get_device()
    return torch.device(device_str)

def empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        import torch_npu
        if torch.npu.is_available():
            torch.npu.empty_cache()
    except Exception:
        pass

def mem_get_info(device=None):
    if device is None:
        device = get_device()
    if "cuda" in device:
        return torch.cuda.mem_get_info()
    try:
        import torch_npu
        if "npu" in device:
            idx = int(device.split(":")[-1]) if ":" in device else 0
            return torch.npu.mem_get_info(idx)
    except Exception:
        pass
    return (0, 0)

def is_flash_attn_available():
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).major >= 8
    try:
        import torch_npu
        if torch.npu.is_available():
            return True
    except ImportError:
        pass
    return False

def is_accelerator_available():
    return torch.cuda.is_available() or is_npu_available()

def get_accelerator_type():
    if torch.cuda.is_available():
        return "cuda"
    if is_npu_available():
        return "npu"
    return "cpu"

def set_device(local_rank=0):
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    elif is_npu_available():
        torch.npu.set_device(local_rank)

def get_device_type_for_autocast():
    return get_accelerator_type()

def max_memory_allocated(device=None):
    if device is None:
        device = get_accelerator_type()
    if device == "cuda" and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated()
    try:
        import torch_npu
        if device == "npu" and torch.npu.is_available():
            return torch.npu.max_memory_allocated()
    except Exception:
        pass
    return 0

def reset_peak_memory_stats(device=None):
    if device is None:
        device = get_accelerator_type()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        import torch_npu
        if device == "npu" and torch.npu.is_available():
            torch.npu.reset_peak_memory_stats()
    except Exception:
        pass

def manual_seed_all(seed_value):
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    try:
        import torch_npu
        if torch.npu.is_available():
            torch.npu.manual_seed_all(seed_value)
    except Exception:
        pass

def get_device_properties(device_idx=0):
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(device_idx)
    try:
        import torch_npu
        if torch.npu.is_available():
            return torch.npu.get_device_properties(device_idx)
    except Exception:
        pass
    return None

def memory_allocated(device_idx=None):
    if torch.cuda.is_available():
        if device_idx is None:
            return torch.cuda.memory_allocated()
        return torch.cuda.memory_allocated(device_idx)
    try:
        import torch_npu
        if torch.npu.is_available():
            if device_idx is None:
                return torch.npu.memory_allocated()
            return torch.npu.memory_allocated(device_idx)
    except Exception:
        pass
    return 0

def memory_reserved(device_idx=None):
    if torch.cuda.is_available():
        if device_idx is None:
            return torch.cuda.memory_reserved()
        return torch.cuda.memory_reserved(device_idx)
    try:
        import torch_npu
        if torch.npu.is_available():
            if device_idx is None:
                return torch.npu.memory_reserved()
            return torch.npu.memory_reserved(device_idx)
    except Exception:
        pass
    return 0

def max_memory_reserved(device_idx=None):
    if torch.cuda.is_available():
        if device_idx is None:
            return torch.cuda.max_memory_reserved()
        return torch.cuda.max_memory_reserved(device_idx)
    try:
        import torch_npu
        if torch.npu.is_available():
            if device_idx is None:
                return torch.npu.max_memory_reserved()
            return torch.npu.max_memory_reserved(device_idx)
    except Exception:
        pass
    return 0

def synchronize(device=None):
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    try:
        import torch_npu
        if torch.npu.is_available():
            torch.npu.synchronize(device)
    except Exception:
        pass

def current_device():
    if torch.cuda.is_available():
        return torch.cuda.current_device()
    try:
        import torch_npu
        if torch.npu.is_available():
            return torch.npu.current_device()
    except Exception:
        pass
    return -1

def device_count():
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    try:
        import torch_npu
        if torch.npu.is_available():
            return torch.npu.device_count()
    except Exception:
        pass
    return 0

def get_arch_list():
    if torch.cuda.is_available():
        return torch.cuda.get_arch_list()
    try:
        import torch_npu
        if torch.npu.is_available():
            return ["npu"]
    except Exception:
        pass
    return []