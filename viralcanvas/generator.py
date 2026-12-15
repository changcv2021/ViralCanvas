import math
import torch
from torch import nn
import torch.nn.functional as F
from .alignment import ConditionContext, WriteAlignment
from .image_models import DiTGenerator


class ImageGenerator(nn.Module):
    def __init__(self,dit_path,empty_prompt,v2=None):
        super().__init__()
        self.condition=ConditionContext()
        self.write=WriteAlignment()
        self.v2=v2 or {}
        if self.v2.get('enabled'):
            self.global_condition=nn.Sequential(nn.LayerNorm(2560),nn.Linear(2560,768),nn.GELU(),nn.Linear(768,768))
        self.generator=DiTGenerator(dit_path,empty_prompt,v2)
        self._adaptation_names={n for n,p in self.named_parameters() if p.requires_grad}

    def forward(self,hidden,cycle,noise,route_hidden=None):
        valid=torch.ones(hidden.shape[:2],device=hidden.device,dtype=torch.bool)
        bins,counts=self.condition(hidden,valid)
        route_bins=None
        if route_hidden is not None:
            if route_hidden.shape!=hidden.shape:raise ValueError('Shared routing requires identical coordinates')
            route_bins,_=self.condition(route_hidden,valid)
        condition,write=self.write(bins,counts,route_bins)
        if self.v2.get('enabled'):
            condition=condition+self.global_condition(hidden.float().mean(1))[:,None].to(condition.dtype)
        image=self.generator(condition,cycle,noise)
        return image,write


def restore_trainable(module,state):
    selected={n for n,p in module.named_parameters() if p.requires_grad}|getattr(module,'_adaptation_names',set())|{n for n,_ in module.named_buffers()}
    expected=set(module.state_dict()) & selected
    if set(state)!=expected:raise ValueError('Trainable parameter/buffer schema changed')
    module.load_state_dict(state,strict=False)
