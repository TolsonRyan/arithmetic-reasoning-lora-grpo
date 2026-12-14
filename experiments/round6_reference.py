"""Evaluate frozen split with its original LoRA tensors and the policy's identical frozen base."""
import torch
from safetensors.torch import load_file

from experiments.round6_data import START


class FrozenSplit:
    def __init__(self,policy):
        self.policy=policy
        disk=load_file(str(START/"adapter_model.safetensors"))
        self.weights={}
        for name,p in policy.named_parameters():
            if p.requires_grad:
                key=name.replace(".default.weight",".weight")
                self.weights[name]=disk.pop(key).to(device=p.device,dtype=p.dtype)
        assert not disk and sum(v.numel() for v in self.weights.values())==995328

    @torch.no_grad()
    def __call__(self,**kwargs):
        return torch.func.functional_call(self.policy,self.weights,(),kwargs,strict=False)
