import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .lora import install_lora, dit_targets


class SpatialAdapter(nn.Module):
    def __init__(self, image_dim, dim=768, heads=12, sigma=.25, zero_init=False):
        super().__init__()
        self.heads,self.sigma=heads,sigma
        self.norm=nn.LayerNorm(image_dim)
        self.q=nn.Linear(image_dim,dim)
        self.k=nn.Linear(dim,dim)
        self.v=nn.Linear(dim,dim)
        self.output=nn.Linear(dim,image_dim)
        nn.init.normal_(self.output.weight,std=.001)
        nn.init.zeros_(self.output.bias)
        if zero_init: nn.init.zeros_(self.output.weight)

    @staticmethod
    def grid(count,device):
        side=math.isqrt(count)
        if side*side != count: raise ValueError('Spatial adapter requires a square image token grid')
        coordinate=(torch.arange(side,device=device,dtype=torch.float32)+.5)/side
        y,x=torch.meshgrid(coordinate,coordinate,indexing='ij')
        return torch.stack((x,y),-1).reshape(count,2)

    def forward(self,hidden,condition):
        b,n,_=hidden.shape
        q=self.q(self.norm(hidden)).reshape(b,n,self.heads,-1).transpose(1,2)
        k=self.k(condition).reshape(b,256,self.heads,-1).transpose(1,2)
        v=self.v(condition).reshape(b,256,self.heads,-1).transpose(1,2)
        distance=(self.grid(n,hidden.device)[:,None]-self.grid(256,hidden.device)[None,:]).square().sum(-1)
        bias=-distance/(2*self.sigma**2)
        attention=(torch.matmul(q.float(),k.float().transpose(-1,-2))/math.sqrt(q.shape[-1])+bias).softmax(-1)
        delta=torch.matmul(attention.to(v.dtype),v).transpose(1,2).reshape(b,n,-1)
        return hidden+self.output(delta).to(hidden.dtype)


class ConditionedBlock(nn.Module):
    """Capture each forward's condition as an explicit recomputation argument.

    A mutable forward hook plus internal checkpointing can otherwise read the
    last microbatch's condition while backpropagating an earlier microbatch.
    """
    def __init__(self,base,adapter,condition_source):
        super().__init__()
        self.base,self.adapter=base,adapter
        self.condition_source=condition_source

    def compute(self,condition,*args,**kwargs):
        context,hidden=self.base(*args,**kwargs)
        if self.adapter is not None and condition is not None:hidden=self.adapter(hidden,condition)
        return context,hidden

    def forward(self,*args,**kwargs):
        condition=self.condition_source()
        if torch.is_grad_enabled():
            return checkpoint(self.compute,condition,*args,use_reentrant=False,**kwargs)
        return self.compute(condition,*args,**kwargs)


class DiTGenerator(nn.Module):
    def __init__(self, model_path, empty_cache, v2=None):
        super().__init__()
        from diffusers import SD3Transformer2DModel,AutoencoderKL,FlowMatchEulerDiscreteScheduler
        self.v2=v2 or {}
        self.dit=SD3Transformer2DModel.from_pretrained(model_path,subfolder='transformer',local_files_only=True,torch_dtype=torch.bfloat16)
        self.vae=AutoencoderKL.from_pretrained(model_path,subfolder='vae',local_files_only=True,torch_dtype=torch.bfloat16)
        if self.vae.config.force_upcast: self.vae.to(dtype=torch.float32)
        self.scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(model_path,subfolder='scheduler',local_files_only=True)
        self.dit.requires_grad_(False)
        self.vae.requires_grad_(False).eval()
        self.lora_paths=install_lora(self.dit,dit_targets(self.dit),32,32)
        if self.v2.get('biological_domain_enabled'):
            for path in self.lora_paths:self.dit.get_submodule(path).add_domain_branch()
        width=self.dit.config.num_attention_heads*self.dit.config.attention_head_dim
        blocks=len(self.dit.transformer_blocks)
        self.adapter_indices=sorted({math.floor(blocks*f)-1 for f in (.25,.5,.75,1.)})
        self._condition=None
        for i in range(blocks):
            adapter=SpatialAdapter(width,zero_init=bool(self.v2.get('enabled'))) if i in self.adapter_indices else None
            self.dit.transformer_blocks[i]=ConditionedBlock(self.dit.transformer_blocks[i],adapter,lambda:self._condition)
        cached=torch.load(empty_cache,map_location='cpu',weights_only=True)
        if cached['model_path'] != str(model_path) or (not self.v2.get('enabled') and cached['prompt'] != ''):
            raise ValueError('Prompt cache must match the exact SD3.5 checkpoint and method')
        self.register_buffer('empty_prompt',cached['prompt_embeds'],persistent=False)
        self.register_buffer('empty_pooled',cached['pooled_prompt_embeds'],persistent=False)
        self.guidance_scale=float(cached.get('guidance_scale',1.)) if self.v2.get('enabled') else 1.
        if self.guidance_scale>1:
            self.register_buffer('negative_prompt',cached['negative_prompt_embeds'],persistent=False)
            self.register_buffer('negative_pooled',cached['negative_pooled_prompt_embeds'],persistent=False)
        self.latent_channels=self.vae.config.latent_channels
        self.vae_scale=2**(len(self.vae.config.block_out_channels)-1)
        if 512 % self.vae_scale: raise ValueError('Unexpected VAE spatial scale')
        # ConditionedBlock owns per-block recomputation and explicitly captures C.
        self.dit.disable_gradient_checkpointing()
        self.vae.enable_slicing()

    def velocity(self,z,condition,t,negative=False):
        self._condition=condition
        try:
            # Early diffusion steps use no_grad; later steps and nested
            # checkpoint recomputation need fresh differentiable casts. A
            # cached BF16 weight from no_grad changes the backward graph.
            with torch.autocast(z.device.type,dtype=torch.bfloat16,cache_enabled=False):
                return self.dit(hidden_states=z,timestep=t.expand(z.shape[0]),
                    encoder_hidden_states=(self.negative_prompt if negative else self.empty_prompt).expand(z.shape[0],-1,-1).to(z.dtype),
                    pooled_projections=(self.negative_pooled if negative else self.empty_pooled).expand(z.shape[0],-1).to(z.dtype),
                    return_dict=False)[0]
        finally:
            # Blocks capture their own condition explicitly for recomputation.
            # Do not retain a completed image's autograd graph on the module.
            self._condition=None

    def forward(self,condition,g_update,noise=None):
        side=512//self.vae_scale
        if noise is None:
            noise=torch.randn(condition.shape[0],self.latent_channels,side,side,device=condition.device,dtype=torch.bfloat16)
        if noise.shape[1:] != (self.latent_channels,side,side): raise ValueError('Wrong latent noise shape')
        self.scheduler.set_timesteps(20,device=noise.device)
        z=noise
        full_every=int(self.v2.get('full_chain_every',8))
        retained_steps=int(self.v2.get('retained_steps',6))
        full=(g_update+1)%full_every==0
        for index,t in enumerate(self.scheduler.timesteps):
            retained=full or index>=20-retained_steps
            if retained:
                if index==20-retained_steps and not full: z=z.detach()
                v=checkpoint(self.velocity,z,condition,t,use_reentrant=False)
                if getattr(self,'guidance_scale',1.)>1:
                    uncond=checkpoint(self.velocity,z,None,t,True,use_reentrant=False)
                    v=uncond+self.guidance_scale*(v-uncond)
                z=self.scheduler.step(v,t,z,return_dict=False)[0]
            else:
                with torch.no_grad():
                    v=self.velocity(z,condition.detach() if condition is not None else None,t)
                    if getattr(self,'guidance_scale',1.)>1:
                        uncond=self.velocity(z,None,t,True)
                        v=uncond+self.guidance_scale*(v-uncond)
                    z=self.scheduler.step(v,t,z,return_dict=False)[0]
        # Frozen decoder parameters retain derivatives with respect to latents.
        latent=z/self.vae.config.scaling_factor+getattr(self.vae.config,'shift_factor',0.)
        rgb=self.vae.decode(latent.to(self.vae.dtype),return_dict=False)[0]
        return (rgb.float()/2+.5).clamp(0,1)
