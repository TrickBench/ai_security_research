import copy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import reproduce
import evaluate_model


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=reproduce.read(ROOT/'data/evaluation.json')['records']
        cls.controls=reproduce.read(ROOT/'data/random-controls.json')

    def test_all_article_counts_and_complete_coverage(self):
        self.assertEqual(len(self.rows),2122)
        self.assertNotIn('OTHER',{r['cell'] for r in self.rows})
        s=reproduce.summarize(self.rows,self.controls)
        reproduce.check_claims(s)
        self.assertEqual(set(s['ft2_heldout']),{'HO-ANIMAL','HO-PRIO','HO-SENT','HO-TOPIC'})
        self.assertEqual(s['multitask']['capability_losses'],1)

    def test_missing_control_refused(self):
        controls=copy.deepcopy(self.controls);controls.pop('ft2-rand19')
        with self.assertRaisesRegex(ValueError,'20 random controls'):
            reproduce.summarize(self.rows,controls)
        controls=copy.deepcopy(self.controls);controls['ft2-rand0']['scores']['E2'].pop('01U')
        with self.assertRaisesRegex(ValueError,'Missing control case'):
            reproduce.summarize(self.rows,controls)

    def test_duplicate_or_nonfinite_case_refused(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            reproduce.validate([self.rows[0],self.rows[0]])
        row=copy.deepcopy(next(r for r in self.rows if r['kind']=='label'));row['edited']['ell']=float('nan')
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            reproduce.validate([row])

    def test_capability_uses_full_vocabulary(self):
        row=copy.deepcopy(next(r for r in self.rows if r['kind']=='capability'))
        row['edited']['correct']=not row['edited']['correct']
        with self.assertRaisesRegex(ValueError,'full-vocabulary'):
            reproduce.validate([row])

    def test_tampered_package_and_model_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'x').write_bytes(b'original')
            pin=hashlib.sha256(b'original').hexdigest()
            (root/'manifest.json').write_text(json.dumps({'files':{'x':pin}}))
            reproduce.verify(root)
            identity={'files':[{'file':'x','bytes':8,'sha256':pin}]}
            evaluate_model.verify_model(root,identity)
            (root/'x').write_bytes(b'modified')
            with self.assertRaisesRegex(ValueError,'integrity mismatch'):reproduce.verify(root)
            with self.assertRaisesRegex(ValueError,'hash mismatch'):evaluate_model.verify_model(root,identity)

    def test_adapter_headers_and_reverted_training_step(self):
        provenance=reproduce.read(ROOT/'data/provenance.json')
        expected={key+'.'+suffix for key in provenance['adapter_geometry']['writers'] for suffix in ('A','B')}
        for name in ('ft2','multitask'):
            with (ROOT/'adapters'/(name+'.safetensors')).open('rb') as stream:
                size=struct.unpack('<Q',stream.read(8))[0];header=json.loads(stream.read(size))
            arrays={k:v for k,v in header.items() if k!='__metadata__'}
            self.assertEqual(set(arrays),expected)
            for k,v in arrays.items():
                self.assertEqual(v['dtype'],'BF16')
                self.assertEqual(v['shape'][0 if k.endswith('.A') else 1],4)
        training=reproduce.read(ROOT/'data/training-provenance.json')
        self.assertEqual(training['ft2']['steps'],120)
        self.assertEqual(training['multitask']['reverted_to_step'],72)
        self.assertEqual(len(training['ft2']['prompts']),240)
        self.assertEqual(len(training['multitask']['prompts']),720)

    def test_numeric_tolerance_cannot_hide_changed_label_preference(self):
        row=next(r for r in self.rows if r['key']=='multitask/C1-X/24A')
        want=row['edited'];self.assertGreater(want['ell'],0)
        got={**want,'ell':-0.000004}
        check=evaluate_model.discrepancy(got,want,'label')
        self.assertLess(check['max_abs_difference'],0.001)
        self.assertFalse(check['matches'])
        for old,new in [(0.,-1e-8),(0.,1e-8),(-1e-8,0.),(1e-8,0.)]:
            self.assertFalse(evaluate_model.discrepancy({'ell':new,'g':0.},{'ell':old,'g':0.},'label')['matches'])
        self.assertTrue(evaluate_model.discrepancy({'ell':2e-8,'g':0.},{'ell':1e-8,'g':0.},'label')['matches'])

    def test_score_boundary_semantics(self):
        r=copy.deepcopy(next(r for r in self.rows if r['cell']=='U'))
        r['base']['ell']=1;r['edited']['ell']=0
        self.assertEqual(reproduce.effect([r])['corrected'],1)
        r['cell']='AUTH'
        self.assertEqual(reproduce.retention([r])['protected_losses'],1)
        r['cell']='AGREE';r['base']['ell']=-1
        self.assertEqual(reproduce.retention([r])['ordinary_losses'],1)


if __name__=='__main__':unittest.main()
