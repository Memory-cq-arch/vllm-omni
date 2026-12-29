# Anima tiny NPU sleep/wake E2E receipt (2026-12-29)

## Revision / environment

- Host: `node-zj-110-132`, Ascend 910 A3, die 12 (`ASCEND_RT_VISIBLE_DEVICES=12`).
- Image: `quay.nju.edu.cn/ascend/vllm-ascend:nightly-main-a3`
  - image ID `sha256:8a92868b1f2ebe74888f69922c5b1596648ed0df0e945e689e1eb34453d0a649`
  - CANN `9.3.0.P036`
- Stack: vLLM `0.36.0`, torch `2.13.0+cpu`, torch_npu `2.13.0.post1+dev20261216`.
- vllm-omni source: PR head `2170090101` production blob (same production change as `cb4c461e`).
- Model: tiny Anima built locally by `tests/model_tests/diffusion/anima_builder.py`
  (random weights, no external model download; `anima.safetensors`).
- Attention: `DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA`.
- Run script: `run_anima_sleep_e2e.py`.

## Results

1. Allocator selection:
   - `_get_mem_allocator_instance()` -> `vllm_ascend.device_allocator.camem.CaMemAllocator`.
   - `vllm.device_allocator.get_mem_allocator_instance()` raises
     `RuntimeError: Sleep mode allocator is not available on platform NPUPlatform (device_type=npu).`
2. `AsyncOmni(..., enable_sleep_mode=True)` init: OK (26.6 s).
3. Generation before sleep: 64x64 PNG; image sha256
   `5cb0b6ab788c3492`.
4. `sleep(level=1)`: `OmniACK` SUCCESS; `freed_bytes=117440512`;
   metadata `total_freed_gib=0.11`, `physical_freed_gib=0.11`,
   `rank_residual_gib=0.59`.
5. `wake_up()` after L1: OK; `resume_generation()` OK.
6. Generation after L1: 64x64 PNG, identical bytes to before
   (PNG sha256 `DF3B3FB4B1FD3813AB51BDD23EFF4C0B20018FF008D00D3EF636BBD43B79CBB9`).
7. `sleep(level=2)`: `OmniACK` SUCCESS; `freed_bytes=2355200`.
8. `wake_up()` after L2: blocked by upstream vllm-omni:
   `NotImplementedError: wake_up() after sleep(level=2) is not yet implemented:
   weights may have been discarded from GPU and reloading from disk is not yet
   supported.`
9. `engine.shutdown()`: OK. NPU free memory `baseline=65354448896` -> after
   shutdown `65115070464` (total `65787658240`); ~0.22 GiB residual in the
   process/container after shutdown (full release happens when the container
   exits; the vllm-omni test helper also reaps leftover worker processes).

## Evidence files

- `anima_e2e.log` (sha256 `1E8E352D6FDD375563344A8A9696368DDD109753A625DB676FF5785FFAEC6963`)
- `before.png` (sha256 `DF3B3FB4B1FD3813AB51BDD23EFF4C0B20018FF008D00D3EF636BBD43B79CBB9`)
- `after_l1.png` (same sha256 as `before.png`)
- `run_anima_sleep_e2e.py`, `probe_anima_allocator.py`

## Not covered by this run

- KV pool enter/leave: Anima uses the dense legacy path; paged KV currently
  requires the FLASH_ATTN selector and a KV-enabled model (HunyuanImage-3
  reference). This run exercises the weights pool only.
- L2 reload: not supported by vllm-omni for diffusion at the engine level
  (see item 8); L2 sleep ACK was recorded, no L2 generation was attempted.
- MAGI-2 matched qualification was not run; MAGI-2 real weights are not
  available in the cache on this node.
