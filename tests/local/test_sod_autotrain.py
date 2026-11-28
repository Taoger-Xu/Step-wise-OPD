import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('sod_guard', Path(__file__).resolve().parents[2]/'scripts/sod_autotrain.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

class RecoveryTests(unittest.TestCase):
    def test_partial_checkpoint_is_never_resumed(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/'global_step_2'
            actor = folder/'actor'
            (actor/'huggingface').mkdir(parents=True)
            (folder/'data.pt').write_bytes(b'data')
            (actor/'huggingface/config.json').write_text('{}')
            for kind in ('model','optim','extra_state'):
                for rank in range(8):
                    (actor/f'{kind}_world_size_8_rank_{rank}.pt').write_bytes(b'complete')
            self.assertTrue(guard.complete_checkpoint(folder, actor=True))
            (actor/'optim_world_size_8_rank_7.pt').unlink()
            self.assertFalse(guard.complete_checkpoint(folder, actor=True))

    def test_oom_uses_lower_profile_and_stays_at_floor(self):
        obj = guard.Supervisor.__new__(guard.Supervisor)
        obj.cfg = {'profiles':[{'name':'high'},{'name':'safe'}]}
        obj.state = {'profile_index':0}
        obj.save = lambda **kw: obj.state.update(kw)
        obj.event = lambda *args, **kwargs: None
        obj.lower_profile(guard.failure_kind('torch.OutOfMemoryError: CUDA out of memory'), 'failure.log')
        self.assertEqual(obj.state['profile_index'],1)
        obj.lower_profile('oom','failure.log')
        self.assertEqual(obj.state['profile_index'],1)

    def test_corruption_and_other_errors_are_distinct(self):
        self.assertEqual(guard.failure_kind('PytorchStreamReader failed finding central directory'),'corrupt_checkpoint')
        self.assertEqual(guard.failure_kind('NCCL timeout'),'process_failure')

if __name__ == '__main__':
    unittest.main()
