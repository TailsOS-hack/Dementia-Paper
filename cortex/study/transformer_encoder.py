"""WHV-T2. Functional CPU replay of the released non-classifying vision transformer.

This is an evaluation-only implementation. Its inputs are verified tensor dictionaries.
The research reference in MONAI is evaluated separately to check all contextual tokens.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from cortex.study.prepare import require


@dataclass(frozen=True)
class Dimensions:
    side:int=96
    patch:int=16
    width:int=768
    heads:int=12
    layers:int=12
    hidden:int=3072

    def __post_init__(self):
        require(min(self.side,self.patch,self.width,self.heads,self.layers,self.hidden)>0 and
                self.side%self.patch==0 and self.width%self.heads==0,'Invalid encoder dimensions')

    @property
    def tokens(self):
        return (self.side//self.patch)**3


FULL=Dimensions()


def schema(spec=FULL):
    d,h,k=spec.width,spec.hidden,spec.patch
    shapes={'patch_embedding.position_embeddings':(1,spec.tokens,d),
            'patch_embedding.patch_embeddings.weight':(d,1,k,k,k),
            'patch_embedding.patch_embeddings.bias':(d,),
            'norm.weight':(d,),'norm.bias':(d,)}
    for i in range(spec.layers):
        prefix=f'blocks.{i}.'
        for name in ('norm1','norm2'):
            for param in ('weight','bias'):
                shapes[prefix+name+'.'+param]=(d,)
        for name,b,a in [('mlp.linear1',h,d),('mlp.linear2',d,h),('attn.out_proj',d,d)]:
            shapes[prefix+name+'.weight']=(b,a)
            shapes[prefix+name+'.bias']=(b,)
        shapes[prefix+'attn.qkv.weight']=(3*d,d)
    return shapes


def validate(state,spec=FULL):
    shapes=schema(spec)
    require(isinstance(state,dict) and set(state)==set(shapes),'Wrong encoder parameter names')
    for key,shape in shapes.items():
        value=state[key]
        require(type(value)==torch.Tensor and tuple(value.shape)==shape and
                value.device.type=='cpu' and value.dtype==torch.float32 and
                value.layout==torch.strided and torch.isfinite(value).all().item(),
                'Invalid pretrained tensor')
    return sum(x.numel() for x in state.values())


class Encoder:
    def __init__(self,state,spec=FULL):
        self.size=validate(state,spec)
        self.p={k:v.detach() for k,v in state.items()}
        self.spec=spec

    def linear(self,x,key):
        return F.linear(x,self.p[key+'.weight'],self.p[key+'.bias'])

    def normalized(self,x,key):
        return F.layer_norm(x,(self.spec.width,),self.p[key+'.weight'],self.p[key+'.bias'])

    def stem(self,x):
        prefix='patch_embedding.'
        h=F.conv3d(x,self.p[prefix+'patch_embeddings.weight'],
                   self.p[prefix+'patch_embeddings.bias'],stride=self.spec.patch)
        return h.flatten(2).transpose(1,2)+self.p[prefix+'position_embeddings']

    def attend(self,x,prefix):
        batch,positions,width=x.shape
        heads=self.spec.heads
        split=width//heads
        packed=F.linear(x,self.p[prefix+'.qkv.weight'])
        q,k,v=packed.reshape(batch,positions,3,heads,split).permute(2,0,3,1,4).unbind(0)
        prob=(q @ k.transpose(-2,-1)*split**(-.5)).softmax(dim=-1)
        joined=(prob @ v).transpose(1,2).reshape(batch,positions,width)
        return self.linear(joined,prefix+'.out_proj')

    def step(self,x,i):
        name=f'blocks.{i}.'
        h=x+self.attend(self.normalized(x,name+'norm1'),name+'attn')
        z=F.gelu(self.linear(self.normalized(h,name+'norm2'),name+'mlp.linear1'))
        return h+self.linear(z,name+'mlp.linear2')

    @torch.no_grad()
    def tokens(self,x,intermediate=False):
        side=self.spec.side
        require(type(x)==torch.Tensor and x.dtype==torch.float32 and x.device.type=='cpu'
                and x.shape==(1,1,side,side,side) and torch.isfinite(x).all().item(),
                'Expected one finite full-volume input')
        current=self.stem(x)
        stages=[]
        for i in range(self.spec.layers):
            current=self.step(current,i)
            if intermediate:
                stages.append(current)
        out=self.normalized(current,'norm')
        require(out.shape==(1,self.spec.tokens,self.spec.width) and torch.isfinite(out).all().item(),
                'Unusable encoder output')
        return (out,stages) if intermediate else out

    def project(self,cube):
        require(cube.dtype==np.float32 and cube.flags.c_contiguous,'Expected float32 LAS array')
        return self.tokens(torch.from_numpy(cube)[None,None])[0].numpy().copy()
