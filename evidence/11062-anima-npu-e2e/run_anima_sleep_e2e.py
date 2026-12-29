import asyncio
import hashlib
import os
import sys
import time
import traceback

import torch
import torch_npu  # noqa: F401
from PIL import Image

from vllm_omni.diffusion.worker.diffusion_worker import _get_mem_allocator_instance
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform

MODEL = "/home/anima_tiny/anima.safetensors"
OUT = "/home/anima_e2e"


def digest_image(img: Image.Image) -> str:
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()[:16]


def print_npu_mem(tag: str) -> None:
    try:
        free, total = torch.npu.mem_get_info()
        print(f"NPU_MEM {tag}: free={free} total={total}", flush=True)
    except Exception as e:
        print(f"NPU_MEM {tag}: unavailable ({type(e).__name__}: {e})", flush=True)


async def generate(engine: AsyncOmni, tag: str):
    last = None
    async for item in engine.generate(
        "a tiny test image",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2, height=64, width=64, seed=42),
        request_id=f"anima-{tag}",
    ):
        last = item
    assert last is not None, f"{tag}: no output"
    assert last.images, f"{tag}: no images"
    img = last.images[0]
    path = os.path.join(OUT, f"{tag}.png")
    img.save(path)
    sha = digest_image(img)
    print(f"GENERATE {tag}: image={path} size={img.size} sha256_16={sha}", flush=True)
    return sha


async def main():
    os.makedirs(OUT, exist_ok=True)
    print(
        "ENV",
        {
            "device_type": current_omni_platform.device_type,
            "torch": __import__("torch").__version__,
            "torch_npu": getattr(__import__("torch_npu"), "__version__", "?"),
            "ascend_rt_visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "attention_backend": os.environ.get("DIFFUSION_ATTENTION_BACKEND"),
        },
        flush=True,
    )
    allocator = _get_mem_allocator_instance()
    print("ALLOCATOR selected", type(allocator).__module__, type(allocator).__name__, flush=True)
    try:
        __import__("vllm.device_allocator", fromlist=["get_mem_allocator_instance"]).get_mem_allocator_instance()
        print("GENERIC allocator unexpectedly available", flush=True)
    except Exception as e:
        print("GENERIC allocator unavailable:", type(e).__name__, e, flush=True)
    engine = None
    print_npu_mem("baseline")
    try:
        t0 = time.time()
        engine = AsyncOmni(
            model=MODEL,
            model_class_name="AnimaPipeline",
            enable_sleep_mode=True,
            tensor_parallel_size=1,
            enforce_eager=True,
            dtype="bfloat16",
            gpu_memory_utilization=0.5,
            stage_init_timeout=1200,
        )
        print(f"INIT ok in {time.time() - t0:.1f}s", flush=True)

        before = await generate(engine, "before")
        ack1 = await engine.sleep(level=1)
        print("SLEEP level=1", ack1, flush=True)
        await asyncio.sleep(1.0)
        await engine.wake_up()
        await engine.resume_generation()
        print("WAKE level=1 ok", flush=True)
        after1 = await generate(engine, "after_l1")

        ack2 = await engine.sleep(level=2)
        print("SLEEP level=2", ack2, flush=True)
        await asyncio.sleep(1.0)
        try:
            await engine.wake_up()
            await engine.resume_generation()
            print("WAKE level=2 ok", flush=True)
            after2 = await generate(engine, "after_l2")
        except NotImplementedError as e:
            print("WAKE level=2 unsupported:", e, flush=True)
            after2 = None

        print(
            "RESULT",
            {
                "before": before,
                "after_l1": after1,
                "after_l2": after2,
                "same_l1": before == after1,
                "same_l2": before == after2 if after2 is not None else None,
            },
            flush=True,
        )
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if engine is not None:
            try:
                engine.shutdown()
                print("SHUTDOWN ok", flush=True)
            except Exception:
                traceback.print_exc()
                print("SHUTDOWN failed", flush=True)
        time.sleep(5)
        try:
            torch.npu.empty_cache()
        except Exception:
            pass
        print_npu_mem("after_shutdown")


if __name__ == "__main__":
    asyncio.run(main())
