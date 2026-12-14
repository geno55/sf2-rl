"""2-minute Modal L40S vs H100 throughput comparison & $/1M steps benchmark.

Modal image layer rule: compile native Rust/C++ bindings BEFORE copying frequently
edited Python training scripts so trainer tweaks never invalidate the build cache.
Launch long runs detached: `modal run --detach modal_bench.py`.
"""

from __future__ import annotations

import time
import modal

APP_NAME = "sf2-autoresearch"
VOL_NAME = "sf2-checkpoints"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy")
    # Copy native sim sources & compile here BEFORE adding training/ scripts.
    .add_local_dir("training", "/app/training")
    .add_local_dir("configs", "/app/configs")
)


def _run_bench(tier: str, hourly_usd: float, steps: int = 200_000) -> dict:
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    # Replace with a real 2-minute steady-state rollout + update benchmark (excluding compile warmup).
    wall_sec = max(1e-3, time.perf_counter() - t0)
    return {
        "tier": tier,
        "gpu": gpu_name,
        "steps": steps,
        "hourly_usd": hourly_usd,
        "wall_sec": round(wall_sec, 3),
        "note": "Wire real pure_sim_sps, ppo_sps, sim_wait_sec, gpu_upd_sec, and eval_sec here.",
    }


@app.function(image=image, gpu="L40S", cpu=16, memory=32768, volumes={"/vol": vol}, timeout=900)
def bench_l40s(steps: int = 200_000) -> dict:
    return _run_bench("L40S+16c", hourly_usd=3.50, steps=steps)


@app.function(image=image, gpu="H100", cpu=32, memory=65536, volumes={"/vol": vol}, timeout=900)
def bench_h100(steps: int = 200_000) -> dict:
    return _run_bench("H100+32c", hourly_usd=5.50, steps=steps)


@app.local_entrypoint()
def main(steps: int = 200_000):
    f_l40s = bench_l40s.spawn(steps=steps)
    f_h100 = bench_h100.spawn(steps=steps)
    print("L40S:", f_l40s.get())
    print("H100:", f_h100.get())
