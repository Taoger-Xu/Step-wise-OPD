"""Isolated full-length memory stress: synthetic trajectories, real SOD computation.

No samples from this entrypoint may be used as on-policy training results.
"""
import os
from pathlib import Path

def compute_score(data_source, solution_str, ground_truth, extra_info):
    return {'score': 0.0, 'acc': False, 'pred': ''}

def install_probe_patch():
    import torch
    from transformers import AutoTokenizer
    from verl.protocol import DataProto
    from verl.experimental.agent_loop.agent_loop import AgentLoopManager
    if os.environ.get('SOD_ISOLATED_MEMORY_PROBE') != '1':
        raise RuntimeError('This entrypoint is only for an explicitly isolated memory probe.')
    model = Path(os.environ['STUDENT_MODEL_PATH'])
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompt_len, response_len = 2560, 20480
    token = tokenizer.encode(' 1', add_special_tokens=False)[0]
    def synthetic_sequences(self, prompts):
        # Exercise vLLM wake/sleep, then release KV memory as in a real rollout.
        if self.config.actor_rollout_ref.rollout.free_cache_engine:
            self.wake_up()
            self.sleep()
        n = len(prompts)
        input_ids = torch.full((n, prompt_len + response_len), token, dtype=torch.long)
        input_ids[:, -1] = tokenizer.eos_token_id
        response_mask = torch.ones((n, response_len), dtype=torch.long)
        response_mask[:, 1024:1040] = 0  # Exercise two assistant segments and excluded observations.
        batch = {
            'prompts': input_ids[:, :prompt_len].clone(),
            'responses': input_ids[:, prompt_len:].clone(),
            'input_ids': input_ids,
            'attention_mask': torch.ones_like(input_ids),
            'position_ids': torch.arange(input_ids.shape[1]).expand(n, -1).clone(),
            'response_mask': response_mask,
        }
        print(f'ISOLATED MEMORY PROBE: {n} synthetic sequences of {input_ids.shape[1]} tokens; not policy samples.', flush=True)
        return DataProto.from_dict(tensors=batch, meta_info={'timing': {}})
    AgentLoopManager.generate_sequences = synthetic_sequences

def main():
    if os.environ.get('SOD_ISOLATED_MEMORY_PROBE') != '1':
        raise RuntimeError('Memory probe requires explicit isolation.')
    from verl.trainer import main_ppo
    main_ppo.main()

if __name__ == '__main__':
    main()
