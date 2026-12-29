import torch  # noqa: F401
import torch_npu  # noqa: F401

from vllm.device_allocator import get_mem_allocator_instance
from vllm_omni.diffusion.worker.diffusion_worker import _get_mem_allocator_instance
from vllm_omni.platforms import current_omni_platform

print("platform", current_omni_platform.device_type)
allocator = _get_mem_allocator_instance()
print("selected", type(allocator), type(allocator).__module__, type(allocator).__name__)
try:
    generic = get_mem_allocator_instance()
    print("generic", type(generic), type(generic).__module__, type(generic).__name__)
except Exception as e:
    print("generic ERROR", type(e).__name__, e)
