from contextlib import contextmanager
from enum import Enum

class SDPBackend(Enum):
    MATH = 0
    FLASH_ATTENTION = 1
    EFFICIENT_ATTENTION = 2
    CUDNN_ATTENTION = 3

@contextmanager
def sdpa_kernel(*backends):
    yield