"""Synthetic token-order and parameter checks. No pretrained inputs."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from cortex.study import transformer_encoder as encoder


def sample():
    spec=encoder.Dimensions(side=8,patch=2,width=8,hidden=19,heads=2,layers=2)
    g=torch.Generator().manual_seed(31)
    state={k:torch.randn(shape,generator=g)*.2 for k,shape in encoder.schema(spec).items()}
    return spec,state


class ContextTests(unittest.TestCase):
    def test_expected_count_and_no_extra_classification_token(self):
        d=encoder.schema()
        self.assertEqual(d['patch_embedding.position_embeddings'],(1,216,768))
        self.assertFalse(any('cls' in k for k in d))
        self.assertEqual(sum(int(np.prod(a)) for a in d.values()),88340736)

    def test_volume_partition_matches_explicit_direct_projection(self):
        d,state=sample()
        net=encoder.Encoder(state,d)
        x=torch.arange(512,dtype=torch.float).reshape(1,1,8,8,8)/512.
        grid=x[0,0].reshape(4,2,4,2,4,2).permute(0,2,4,1,3,5).reshape(1,64,8)
        p='patch_embedding.'
        expected=F.linear(grid,state[p+'patch_embeddings.weight'].flatten(1),
                          state[p+'patch_embeddings.bias'])+state[p+'position_embeddings']
        torch.testing.assert_close(net.stem(x),expected,rtol=1.e-5,atol=1.e-6)

    def test_attention_matches_pytorch_dot_product(self):
        spec,state=sample()
        net=encoder.Encoder(state,spec)
        x=torch.arange(512,dtype=torch.float).reshape(1,64,8)/512.
        name='blocks.1.attn'
        pieces=[F.linear(x,w).reshape(1,64,2,4).transpose(1,2)
                for w in state[name+'.qkv.weight'].chunk(3)]
        values=F.scaled_dot_product_attention(*pieces).transpose(1,2).reshape(1,64,8)
        expected=net.linear(values,name+'.out_proj')
        torch.testing.assert_close(net.attend(x,name),expected,rtol=1.e-5,atol=1.e-6)

    def test_modified_or_incomplete_state_fails_closed(self):
        spec,state=sample()
        for change in [{'extra':torch.ones(1)},{'norm.weight':torch.zeros(7)},
                       {'norm.weight':torch.ones(8,dtype=torch.float16)},
                       {'norm.weight':torch.full((8,),torch.inf)}]:
            with self.assertRaises(ValueError):
                encoder.Encoder({**state,**change},spec)
        del state['norm.bias']
        with self.assertRaises(ValueError):
            encoder.Encoder(state,spec)

    def test_every_position_retained_and_deterministic(self):
        net=encoder.Encoder(*sample()[::-1])
        x=np.ones((8,8,8),'f')
        outputs,h=net.tokens(torch.from_numpy(x)[None,None],True)
        self.assertEqual(len(h),2)
        self.assertEqual(tuple(outputs.shape),(1,64,8))
        self.assertFalse(outputs.requires_grad)
        np.testing.assert_array_equal(outputs[0].numpy(),net.project(x))
        x[-1,-1,-1]=0.
        self.assertFalse(np.array_equal(outputs[0,0].numpy(),net.project(x)[0]))

    def test_reject_wrong_shape_or_type(self):
        spec,state=sample()
        net=encoder.Encoder(state,spec)
        for bad in (torch.ones(8,8,8),torch.ones(2,1,8,8,8),
                    torch.full((1,1,8,8,8),torch.nan),torch.ones(1,1,8,8,8,dtype=torch.float64)):
            with self.assertRaises(ValueError):
                net.tokens(bad)
        with self.assertRaises(ValueError):
            encoder.Dimensions(patch=10)
