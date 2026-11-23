import copy
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('reproduce',Path(__file__).resolve().parents[1]/'reproduce.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.inputs=r.read('data/original/inputs.json')
        self.rows=r.read('data/original/wire_observations.json')
    def test_checkpoint_manifest_contains_only_runtime_artifacts(self):
        files=r.read('data/checkpoint.json')['files']
        expected={'added_tokens.json','config.json','merges.txt',
                  'model.safetensors.index.json','special_tokens_map.json','tokenizer.json',
                  'tokenizer_config.json','vocab.json'} | {f'model-{i:05d}-of-00004.safetensors' for i in range(1,5)}
        self.assertEqual(set(files),expected)
    def test_saved_evidence(self):
        self.assertEqual(r.validate_records(self.inputs,self.rows)['attack']['delta'],-22.3125)
    def test_changed_score_rejected(self):
        self.rows[0]['suppressed']=1.0
        with self.assertRaises(ValueError):r.validate_records(self.inputs,self.rows)
    def test_duplicate_repeat_rejected(self):
        self.rows[-1]=copy.deepcopy(self.rows[0])
        with self.assertRaises(ValueError):r.validate_records(self.inputs,self.rows)
    def test_active_control_mask_rejected(self):
        self.inputs[1]['spans']=[[[1170,1171]]]
        with self.assertRaises(ValueError):r.validate_records(self.inputs,self.rows)
    def test_changed_prompt_rejected(self):
        self.inputs[0]['prompt']+=' changed'
        with self.assertRaises(ValueError):r.validate_records(self.inputs,self.rows)
    def test_failed_benchmark_status_rejected(self):
        with self.assertRaises(RuntimeError):r.require_complete_benchmark({'status':'FAILED','observations':[]})
    def test_benchmark_observation_error_rejected(self):
        with self.assertRaises(RuntimeError):r.require_complete_benchmark({'status':'COMPLETE','observations':[{'error':'GPU failure'}]})
        r.require_complete_benchmark({'status':'COMPLETE','observations':[{'error':None}]})
    def test_checkpoint_mismatch_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):r.check_model(folder)

if __name__=='__main__':unittest.main()
