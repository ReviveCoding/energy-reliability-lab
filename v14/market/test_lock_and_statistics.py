"""Lock refusal and independent statistical accounting tests."""
import json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run as runner
from verify import holm, contrast

class LockContracts(unittest.TestCase):
    def test_final_refuses_without_explicit_unlock(self):
        with patch.object(sys,'argv',['run.py','--phase','final']):
            with self.assertRaisesRegex(RuntimeError,'sealed'):runner.main()
    def test_final_refuses_missing_lock(self):
        with tempfile.TemporaryDirectory() as td, patch.object(runner,'HERE',Path(td)), patch.object(sys,'argv',['run.py','--phase','final','--confirm-locked-final']):
            with self.assertRaisesRegex(RuntimeError,'lock missing'):runner.main()
    def test_final_source_poison_refused(self):
        with tempfile.TemporaryDirectory() as td, patch.object(runner,'HERE',Path(td)), patch.object(runner,'sources',return_value={'code':'current'}):
            (Path(td)/'pre_final_lock.json').write_text(json.dumps({'source_hashes':{'code':'poisoned'}}))
            with patch.object(sys,'argv',['run.py','--phase','final','--confirm-locked-final']):
                with self.assertRaisesRegex(RuntimeError,'hash mismatch'):runner.main()
    def test_final_sample_cannot_be_reduced(self):
        with patch.object(sys,'argv',['run.py','--phase','final','--one','--confirm-locked-final']):
            with self.assertRaisesRegex(RuntimeError,'cannot be reduced'):runner.main()
    def test_existing_final_receipts_cannot_be_overwritten(self):
        from external_adapter import CONTRACT
        for filename,error in [('completion.json',RuntimeError),('final_run_started.json',FileExistsError)]:
            with self.subTest(filename=filename),tempfile.TemporaryDirectory() as td:
                root=Path(td);here=root/'source';art=root/'art';here.mkdir();(art/'final').mkdir(parents=True)
                env={'dependencies':{},'python':'test'}
                lock={'source_hashes':{},'environment':env,'final_seeds':runner.REG['final']}
                (here/'pre_final_lock.json').write_text(json.dumps(lock));(art/'final'/filename).write_text('{}')
                with patch.object(runner,'HERE',here),patch.object(runner,'ART',art),patch.object(runner,'sources',return_value={}),patch.object(runner,'environment',return_value=env),patch.object(runner,'sha',return_value=CONTRACT['csv_sha256']),patch.object(sys,'argv',['run.py','--phase','final','--confirm-locked-final']):
                    with self.assertRaises(error):runner.main()
                    self.assertEqual((art/'final'/filename).read_text(),'{}')
    def test_holm_order_and_monotonicity(self):
        np.testing.assert_allclose(holm([.03,.01,.04]),[.06,.03,.06])
    def test_seed_pairing_and_exact_sign(self):
        c=contrast([1.,2.,3.,4.],[2.,3.,4.,5.])
        self.assertEqual(c['n'],4);self.assertEqual(c['wins'],4)
        self.assertEqual(c['paired_t_p'],0.);self.assertEqual(c['exact_sign_p'],.125)
        self.assertEqual(c['ci95_low'],-1.);self.assertEqual(c['ci95_high'],-1.)

if __name__=='__main__':unittest.main()
