"""Checks without a research checkpoint, participant or external encoder package."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from cortex.study import transformer_weights as weights,transformer_encoder as net


class Extra:
    pass


class TensorLoadTests(unittest.TestCase):
    def test_fingerprint_includes_every_tensor_and_excludes_order(self):
        spec=net.Dimensions(8,2,6,2,1,7)
        state={k:torch.ones(s) for k,s in net.schema(spec).items()}
        a=weights.identity(state,spec)
        self.assertEqual(a,weights.identity(dict(reversed(state.items())),spec))
        self.assertEqual(a['tensors'],16)
        state['blocks.0.mlp.linear2.bias'][2]+=1.
        self.assertNotEqual(a,weights.identity(state,spec))

    def test_tensor_only_roundtrip_restores_registry(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt'
            original=set(torch.serialization.get_safe_globals())
            torch.save({'w':torch.ones(5)},p)
            state=weights.restricted(p)
            self.assertTrue(torch.equal(state['w'],torch.ones(5)))
            self.assertEqual(set(torch.serialization.get_safe_globals()),original)

    def test_external_types_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.pt'
            torch.save({'object':Extra()},p)
            with torch.serialization.safe_globals([Extra]):
                with patch.object(torch,'load') as load:
                    with self.assertRaisesRegex(ValueError,'Custom globals'):
                        weights.restricted(p)
                    load.assert_not_called()
                self.assertIn(Extra,torch.serialization.get_safe_globals())

    def test_wrong_file_and_symbolic_link_cannot_load(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'pretrained.pt'
            p.write_bytes(b'wrong checkpoint')
            q=Path(d)/'random.pt'
            q.symlink_to(p)
            with patch.object(weights,'restricted') as load:
                with self.assertRaises(ValueError):
                    weights.release(p)
                with self.assertRaises(ValueError):
                    weights.checked_state(Path(d),'random',{'artifact':weights.digest(p)})
                with self.assertRaises(ValueError):
                    weights.checked_state(Path(d),'pretrained',{'artifact':'x'})
                with self.assertRaises(ValueError):
                    weights.checked_state(Path(d),'other',{})
                load.assert_not_called()

    def test_changed_state_or_incomplete_receipt_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'pretrained.pt'
            torch.save({'norm.weight':torch.ones(7)},p)
            with self.assertRaisesRegex(ValueError,'parameter names'):
                weights.checked_state(Path(d),'pretrained',{'artifact':weights.digest(p),'identity':{}})
            f=Path(d)/weights.FOLDER
            f.mkdir()
            (f/'index.json').write_text('{"method":{}}')
            with self.assertRaisesRegex(ValueError,'configuration'):
                weights.load(Path(d))
