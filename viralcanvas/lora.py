import math
import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(base, nn.Linear): raise TypeError('LoRA target must be an actual Linear projection')
        self.base=base.requires_grad_(False)
        # BF16 is a compute format; keep trainable master weights and Adam
        # moments in FP32 even when the frozen DiT weights are loaded in BF16.
        self.a=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.b=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
        self.scale=alpha/rank

    def forward(self,x):
        base=self.base(x)
        delta=(x.to(self.a.dtype)@self.a.t()@self.b.t())*self.scale
        if hasattr(self,'domain_a'):
            delta=delta+(x.to(self.domain_a.dtype)@self.domain_a.t()@self.domain_b.t())*self.domain_scale
        return base+delta.to(base.dtype)

    def add_domain_branch(self,rank=16,alpha=16):
        self.domain_a=nn.Parameter(torch.empty(rank,self.base.in_features,device=self.a.device,dtype=torch.float32))
        self.domain_b=nn.Parameter(torch.zeros(self.base.out_features,rank,device=self.a.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.domain_a,a=math.sqrt(5))
        self.domain_scale=alpha/rank


def install_lora(root, paths, rank, alpha):
    paths=list(paths)
    if not paths: raise ValueError('No existing attention projections found')
    for path in paths:
        parent,_,name=path.rpartition('.')
        module=root.get_submodule(parent) if parent else root
        layer=module.get_submodule(name)
        setattr(module,name,LoRALinear(layer,rank,alpha))
    return paths


def dit_targets(model):
    # SD3.5 dual attention includes both attn and attn2. Text add_q/k/v projections
    # are intentionally excluded; target only actual image attention projections.
    result=[]
    for name,layer in model.named_modules():
        if isinstance(layer,nn.Linear) and any(x in name for x in ('.attn.','.attn2.')) and any(name.endswith('.'+x) for x in ('to_q','to_k','to_v','to_out.0')):
            result.append(name)
    return result
