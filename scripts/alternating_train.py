"""Checkpoint-boundary aggressive/conservative training. Never starts without --execute."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import urllib.request

from sod_autotrain import atomic_json, complete_checkpoint, failure_kind

ROOT = Path(__file__).resolve().parents[1]


def latest_checkpoint(directory: Path, stage: str, rejected=()):
    try:
        committed = int((directory / "latest_checkpointed_iteration.txt").read_text())
    except (FileNotFoundError, ValueError):
        return None
    candidates = sorted(directory.glob("global_step_*"), key=lambda p: int(p.name[12:]) if p.name[12:].isdigit() else -1)
    valid = [p for p in candidates if p.name[12:].isdigit() and int(p.name[12:]) <= committed
             and str(p) not in rejected
             and complete_checkpoint(p, actor=(stage == "sod"))]
    return valid[-1] if valid else None


def command(stage: str, profile: dict, directory: Path, checkpoint: Path | None, stop_at: int | None):
    if stage == "sft":
        args = ["bash", "examples/SOD/run_sft_0p6b_4090.sh",
                f"data.micro_batch_size_per_gpu={profile['micro_batch_per_gpu']}",
                f"ulysses_sequence_parallel_size={profile['sequence_parallel']}",
                "trainer.save_freq=1", "trainer.max_ckpt_to_keep=3"]
    else:
        args = ["bash", "examples/SOD/run_sod.sh",
                f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={profile['token_budget']}",
                f"actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu={profile['token_budget']}",
                f"actor_rollout_ref.ref.log_prob_max_token_len_per_gpu={profile['token_budget']}",
                f"actor_rollout_ref.actor.ulysses_sequence_parallel_size={profile['sequence_parallel']}",
                f"actor_rollout_ref.ref.ulysses_sequence_parallel_size={profile['sequence_parallel']}",
                f"actor_rollout_ref.rollout.tensor_model_parallel_size={profile['tensor_parallel']}",
                f"actor_rollout_ref.rollout.gpu_memory_utilization={profile['gpu_memory_utilization']}",
                f"actor_rollout_ref.rollout.max_num_seqs={profile['max_num_seqs']}",
                f"actor_rollout_ref.rollout.max_num_batched_tokens={profile['max_num_batched_tokens']}",
                f"actor_rollout_ref.model.enable_activation_offload={str(profile['activation_offload'])}",
                "actor_rollout_ref.actor.fsdp_config.param_offload=True",
                "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
                "actor_rollout_ref.ref.fsdp_config.param_offload=True",
                "actor_rollout_ref.model.enable_gradient_checkpointing=True",
                "actor_rollout_ref.actor.entropy_from_logits_with_chunking=True",
                "actor_rollout_ref.actor.entropy_checkpointing=True",
                "actor_rollout_ref.rollout.enforce_eager=True",
                "actor_rollout_ref.rollout.free_cache_engine=True",
                "actor_rollout_ref.rollout.max_model_len=23040",
                "actor_rollout_ref.rollout.agent.num_workers=8",
                "actor_rollout_ref.rollout.val_kwargs.do_sample=True",
                "data.train_batch_size=64", "data.max_prompt_length=2560", "data.max_response_length=20480",
                "actor_rollout_ref.actor.ppo_mini_batch_size=16", "actor_rollout_ref.rollout.n=16",
                "actor_rollout_ref.rollout.multi_turn.max_user_turns=16",
                "actor_rollout_ref.rollout.multi_turn.max_assistant_turns=16",
                "actor_rollout_ref.rollout.val_kwargs.n=32",
                "ray_kwargs.ray_init.num_cpus=96",
                "+ray_kwargs.ray_init.object_store_memory=2147483648",
                "+ray_kwargs.ray_init._node_ip_address=127.0.0.1",
                "trainer.val_before_train=False", "trainer.save_freq=1",
                "trainer.max_actor_ckpt_to_keep=3", "trainer.del_local_ckpt_after_load=False"]
    args.append(f"trainer.default_local_dir={directory}")
    args.append(f"trainer.resume_mode={'resume_path' if checkpoint else 'disable'}")
    if checkpoint:
        args.append(f"trainer.resume_from_path={checkpoint}")
    if stop_at is not None:
        args.append(f"trainer.total_training_steps={stop_at}")
    return args


def gpu_over_cap(cap_gib: float):
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10, check=True)
        return max(int(line.strip()) for line in result.stdout.splitlines()) > cap_gib * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def stop_tree(process):
    try:
        import psutil
        children = psutil.Process(process.pid).children(recursive=True)
    except Exception:
        children = []
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for child in children:
        try:
            child.terminate()
        except Exception:
            pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for child in children:
        try:
            if child.is_running():
                child.kill()
        except Exception:
            pass


def cleanup_service_children():
    try:
        relative = next(line.split("::", 1)[1] for line in Path("/proc/self/cgroup").read_text().splitlines()
                        if line.startswith("0::"))
        if "sod-pipeline.service" not in relative:
            return
        pids = {int(pid) for pid in (Path("/sys/fs/cgroup") / relative.lstrip("/") / "cgroup.procs").read_text().split()}
    except (OSError, StopIteration):
        return
    pids.discard(os.getpid())
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    if pids:
        time.sleep(2)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_attempt(args, env, log, cap_gib, directory, stage, stop_after=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("wb") as stream:
        process = subprocess.Popen(args, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        reason = None
        started = time.monotonic()
        try:
            while process.poll() is None:
                time.sleep(2)
                if stop_after is not None:
                    checkpoint = latest_checkpoint(directory, stage)
                    if checkpoint and int(checkpoint.name[12:]) >= stop_after:
                        reason = "target_checkpoint_saved"
                        stop_tree(process)
                        break
                if gpu_over_cap(cap_gib):
                    reason = "memory_cap"
                    stop_tree(process)
                    break
                if time.monotonic() - started > 86400:
                    reason = "attempt_timeout"
                    stop_tree(process)
                    break
        except BaseException:
            stop_tree(process)
            raise
        rc = process.wait()
    content = log.read_text(errors="replace")
    cleanup_service_children()
    return rc, reason or ("success" if rc == 0 else failure_kind(content))


def ensure_sandbox():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open("http://127.0.0.1:8080/openapi.json", timeout=5) as response:
            if response.status == 200:
                return
    except Exception:
        pass
    subprocess.run(["systemctl", "--user", "restart", "sod-sandbox.service"], check=False)
    time.sleep(5)


def merge_sft(checkpoint, target, control, python):
    if (target / "MERGE_COMPLETE.json").exists():
        return
    partial = target.with_name(target.name + ".partial")
    if target.exists():
        raise RuntimeError(f"Refusing to overwrite model directory without completion marker: {target}")
    if partial.exists():
        shutil.rmtree(partial)
    log = control / "merge.log"
    with log.open("wb") as stream:
        result = subprocess.run([python, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                                 "--local_dir", str(checkpoint), "--target_dir", str(partial)],
                                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode or not (partial / "config.json").is_file() or not list(partial.glob("*.safetensors")):
        raise RuntimeError(f"SFT merge failed; see {log}")
    atomic_json(partial / "MERGE_COMPLETE.json", {"source": str(checkpoint)})
    partial.rename(target)


def run_stage(stage, config, execute):
    directory = ROOT / config["checkpoint_dir"]
    control = ROOT / "outputs/qwen3_0p6b/alternating" / stage
    control.mkdir(parents=True, exist_ok=True)
    state_path = control / "status.json"
    previous = json.loads(state_path.read_text()) if state_path.exists() else {}
    rejected = set(previous.get("rejected_checkpoints", []))
    checkpoint = latest_checkpoint(directory, stage, rejected)
    step = int(checkpoint.name[12:]) if checkpoint else 0
    print(json.dumps({"stage": stage, "starting_checkpoint": str(checkpoint) if checkpoint else None,
                      "total_steps": config["total_steps"], "aggressive": config["aggressive"],
                      "conservative": config["conservative"], "execute": execute}, indent=2), flush=True)
    if not execute:
        return
    if stage == "sft" and checkpoint is None:
        raise RuntimeError("SFT requires a complete starting checkpoint in this project")
    if stage == "sod" and checkpoint is None and not (ROOT / "models/qwen3_0p6b_sft_full_hf/MERGE_COMPLETE.json").exists():
        raise RuntimeError("SOD requires the fully merged SFT model")
    env = os.environ.copy()
    env.update(WANDB_MODE="offline", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               NCCL_P2P_DISABLE="1", NCCL_CUMEM_HOST_ENABLE="0", CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="2", VLLM_USE_V1="1",
               NO_PROXY="127.0.0.1,localhost,::1", no_proxy="127.0.0.1,localhost,::1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" if stage == "sft" else "expandable_segments:False")
    if stage == "sod":
        env.update(STUDENT_MODEL_PATH=str(ROOT / "models/qwen3_0p6b_sft_full_hf"),
                   TEACHER_MODEL_PATH=str(ROOT / "models/SOD-GRPO_teacher-4B"),
                   OPEN_AGENT_RL=str(ROOT / "dataset/Open-AgentRL-30K/Open-AgentRL-30K.parquet"),
                   AIME_2024=str(ROOT / "dataset/Open-AgentRL-Eval/aime2024/aime_2024_problems.parquet"),
                   AIME_2025=str(ROOT / "dataset/Open-AgentRL-Eval/aime2025/aime_2025_problems.parquet"),
                   TOOL_CONFIG_PATH=str(ROOT / "recipe/demystify/sandbox_fusion_tool_config.yaml"),
                   SOD_SANDBOX_FUSION_URL="http://127.0.0.1:8080/run_code",
                   EXPERIMENT_NAME="qwen3_0p6b_sod_alternating")
    else:
        env.update(EXPERIMENT_NAME="qwen3_0p6b_sft_alternating", SAVE_PATH=str(directory),
                   MAX_CKPT_TO_KEEP="3")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(name, None)
    fallback_step = previous.get("fallback_step")
    if fallback_step is not None and step >= fallback_step:
        fallback_step = None
    attempts = int(previous.get("attempts", 0))
    while step < config["total_steps"]:
        if shutil.disk_usage(ROOT).free < 50 * 1024**3:
            atomic_json(state_path, {"state": "waiting_for_disk", "step": step, "fallback_step": fallback_step,
                                     "attempts": attempts, "rejected_checkpoints": sorted(rejected)})
            time.sleep(300)
            continue
        if stage == "sod":
            ensure_sandbox()
        mode = "conservative" if fallback_step is not None else "aggressive"
        profile = config[mode]
        target = step + 1 if mode == "conservative" else None
        args = command(stage, profile, directory, checkpoint, None)
        log = control / f"{mode}_from_{step}_{int(time.time())}.log"
        atomic_json(state_path, {"state": "running", "mode": mode, "from_step": step,
                                 "fallback_step": fallback_step, "attempts": attempts,
                                 "rejected_checkpoints": sorted(rejected), "log": str(log)})
        rc, reason = run_attempt(args, env, log, profile["cuda_memory_cap_gib"], directory, stage, target)
        if reason == "corrupt_checkpoint" and checkpoint:
            rejected.add(str(checkpoint))
            checkpoint = latest_checkpoint(directory, stage, rejected)
            step = int(checkpoint.name[12:]) if checkpoint else 0
        new_checkpoint = latest_checkpoint(directory, stage, rejected)
        new_step = int(new_checkpoint.name[12:]) if new_checkpoint else 0
        progressed = new_step > step
        if progressed:
            step, checkpoint = new_step, new_checkpoint
            attempts = 0
        else:
            attempts += 1
        if mode == "aggressive" and (rc != 0 or not progressed):
            fallback_step = step + 1
        elif mode == "conservative" and fallback_step is not None and step >= fallback_step:
            fallback_step = None
        elif mode == "conservative" and attempts >= 3:
            # A repeated failure on the safe profile may be an external outage.
            # Keep the service alive and retry after a backoff; never silently advance.
            reason = "repeated_conservative_failure:" + reason
        atomic_json(state_path, {"state": "between_attempts", "mode": mode, "step": step,
                                 "fallback_step": fallback_step, "attempts": attempts,
                                 "reason": reason, "returncode": rc,
                                 "next_mode": "conservative" if fallback_step else "aggressive",
                                 "rejected_checkpoints": sorted(rejected), "log": str(log)})
        time.sleep(min(300, 10 * 2**min(attempts, 5)))
    atomic_json(state_path, {"state": "complete", "step": step, "rejected_checkpoints": sorted(rejected)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("sft", "sod", "pipeline"))
    parser.add_argument("--config", type=Path, default=ROOT / "examples/SOD/alternating_4090.json")
    parser.add_argument("--execute", action="store_true", help="Explicitly authorize actual training")
    options = parser.parse_args()
    all_config = json.loads(options.config.read_text())
    if options.stage != "pipeline":
        run_stage(options.stage, all_config[options.stage], options.execute)
        return
    if not options.execute:
        run_stage("sft", all_config["sft"], False)
        run_stage("sod", all_config["sod"], False)
        return
    lock_path = ROOT / "outputs/qwen3_0p6b/alternating/pipeline.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_stage("sft", all_config["sft"], True)
        sft_checkpoint = latest_checkpoint(ROOT / all_config["sft"]["checkpoint_dir"], "sft")
        if not sft_checkpoint or int(sft_checkpoint.name[12:]) < all_config["sft"]["total_steps"]:
            raise RuntimeError("SFT did not finish; refusing to merge or start SOD")
        control = ROOT / "outputs/qwen3_0p6b/alternating/merge"
        control.mkdir(parents=True, exist_ok=True)
        merge_sft(sft_checkpoint, ROOT / "models/qwen3_0p6b_sft_full_hf", control,
                  "/home/jk/miniconda3/envs/SOD/bin/python")
        run_stage("sod", all_config["sod"], True)


if __name__ == "__main__":
    main()
