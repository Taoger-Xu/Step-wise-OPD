"""Measure 8-GPU physical peak during an isolated full-length SOD memory probe."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import threading

from sod_autotrain import Supervisor

ROOT = Path(__file__).resolve().parents[1]


def sample_gpus(stop, peaks):
    while not stop.wait(0.5):
        try:
            output = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=True, timeout=5).stdout
            for index, line in enumerate(output.splitlines()):
                peaks[index] = max(peaks[index], int(line.strip()))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=("aggressive", "conservative"))
    options = parser.parse_args()
    profile = json.loads((ROOT / "examples/SOD/alternating_4090.json").read_text())["sod"][options.profile]
    profile = dict(name=options.profile, token_budget=profile["token_budget"],
                   sp=profile["sequence_parallel"], tp=profile["tensor_parallel"],
                   gpu_memory_utilization=profile["gpu_memory_utilization"],
                   max_num_seqs=profile["max_num_seqs"], prefill_tokens=profile["max_num_batched_tokens"],
                   activation_offload=profile["activation_offload"])
    cfg = json.loads((ROOT / "outputs/qwen3_0p6b/autotrain/config.json").read_text())
    cfg["profiles"] = [profile]
    control = ROOT / "outputs/qwen3_0p6b/profile_validation" / options.profile
    control.mkdir(parents=True, exist_ok=True)
    cfg_path = control / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    supervisor = Supervisor(cfg_path)
    source = ROOT / cfg["smoke_source"]
    output = control / "memory_probes" / "synthetic_only"
    args = supervisor.common_args(profile, output) + [
        "data.train_batch_size=4", "actor_rollout_ref.actor.ppo_mini_batch_size=4",
        "actor_rollout_ref.rollout.n=2", "actor_rollout_ref.rollout.agent.num_workers=2",
        "trainer.total_training_steps=1", "trainer.save_freq=-1", "trainer.test_freq=-1",
        "trainer.val_before_train=False", "trainer.resume_mode=disable", "trainer.logger=[console]",
        "custom_reward_function.path=scripts/sod_memory_probe.py",
        "custom_reward_function.name=compute_score"]
    env = {"OPEN_AGENT_RL": str(source / "rl_train.parquet"),
           "AIME_2024": str(source / "aime_val.parquet"),
           "AIME_2025": str(source / "aime_val.parquet"),
           "EXPERIMENT_NAME": "isolated_profile_validation",
           "SOD_ISOLATED_MEMORY_PROBE": "1", "SOD_TRAIN_ENTRYPOINT": "scripts.sod_memory_probe"}
    stop = threading.Event()
    peaks = [0] * 8
    sampler = threading.Thread(target=sample_gpus, args=(stop, peaks), daemon=True)
    sampler.start()
    try:
        rc, text, log = supervisor.run("memory_probe", ["bash", "examples/SOD/run_sod.sh", *args], env)
    finally:
        stop.set()
        sampler.join(timeout=5)
    result = {"profile": profile, "returncode": rc,
              "completed_step": "training/global_step:1" in text,
              "gpu_peak_mib": peaks, "max_gpu_peak_gib": max(peaks) / 1024,
              "reported_allocated_gib": max([float(v) for v in re.findall(r"perf/max_memory_allocated_gb:([0-9.]+)", text)] or [0]),
              "reported_reserved_gib": max([float(v) for v in re.findall(r"perf/max_memory_reserved_gb:([0-9.]+)", text)] or [0]),
              "log": str(log)}
    (control / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    if rc or not result["completed_step"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
