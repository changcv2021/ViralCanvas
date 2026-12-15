import math
import torch
from torch import nn
import torch.nn.functional as F


def fourier(x, frequencies=16):
    f = (2. ** torch.arange(frequencies, device=x.device, dtype=torch.float32)) * math.pi
    phase = x.float().unsqueeze(-1)*f
    return torch.cat((phase.sin(),phase.cos()),-1).flatten(-2)


def transformer(dim=768, heads=12, layers=2):
    block = nn.TransformerEncoderLayer(dim,heads,dim*4,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
    return nn.TransformerEncoder(block,layers,enable_nested_tensor=False)


class ConditionContext(nn.Module):
    def __init__(self, sequence_dim=2560, dim=768):
        super().__init__()
        self.projection = nn.Linear(sequence_dim,dim)
        self.position = nn.Linear(32,dim)
        self.input_norm = nn.LayerNorm(dim)
        self.context = transformer(dim)

    def forward(self, hidden, valid):
        b, length, _ = hidden.shape
        # Pool real nucleotides only; partial final bins use their true length.
        extra = (-length) % 32
        h = F.pad(self.projection(hidden),(0,0,0,extra))
        mask = F.pad(valid,(0,extra)).to(h.dtype)
        count = mask.reshape(b,-1,32).sum(-1)
        h = (h*mask[:,:,None]).reshape(b,-1,32,h.shape[-1]).sum(2)/count.clamp_min(1)[:,:,None]
        coordinate = torch.arange(count.shape[1],device=h.device)[None,:]/(count>0).sum(-1,keepdim=True).clamp_min(1)
        h = self.input_norm(h + self.position(fourier(coordinate[:,:,None]).to(h.dtype)))
        h = self.context(h,src_key_padding_mask=count==0)
        return h.masked_fill((count==0)[:,:,None],0),count


class WriteAlignment(nn.Module):
    def __init__(self, dim=768, grid=16):
        super().__init__()
        self.grid=grid
        self.query = nn.Parameter(torch.randn(grid*grid,dim)*.02)
        self.xy = nn.Linear(64,dim)
        self.key,self.value = nn.Linear(dim,dim),nn.Linear(dim,dim)
        self.query_projection = nn.Linear(dim,dim)
        self.norm = nn.LayerNorm(dim)
        self.spatial = transformer(dim)
        points = (torch.arange(grid,dtype=torch.float32)+.5)/grid
        y,x=torch.meshgrid(points,points,indexing='ij')
        self.register_buffer('positions',torch.stack((x,y),-1).reshape(-1,2),persistent=False)

    def routing(self, bins, valid_counts):
        q = self.query + self.xy(fourier(self.positions).to(self.query.dtype))
        score = torch.einsum('bnd,pd->bnp',self.key(bins),self.query_projection(q))/math.sqrt(bins.shape[-1])
        # Every sequence bin distributes mass over spatial positions (last axis).
        write = F.softmax(score.float(),dim=-1)
        write = write * (valid_counts>0)[:,:,None]
        return write

    def inject(self, bins, write):
        q = self.query + self.xy(fourier(self.positions).to(self.query.dtype))
        numerator=torch.einsum('bnp,bnd->bpd',write.to(bins.dtype),self.value(bins))
        c=self.norm(q[None]+numerator/(write.sum(1).to(bins.dtype)[:,:,None]+1e-6))
        return self.spatial(c)

    def forward(self, bins, valid_counts, route_bins=None):
        # Only routing keys may be shared. Values always come from this branch.
        write=self.routing(bins if route_bins is None else route_bins,valid_counts)
        return self.inject(bins,write),write

    @staticmethod
    def region(write, bin_intervals, intervals):
        # intervals [batch, regions, 2]; union/compound callers combine by valid nt.
        overlap=(torch.minimum(intervals[:,:,None,1],bin_intervals[:,None,:,1])-
                 torch.maximum(intervals[:,:,None,0],bin_intervals[:,None,:,0])).clamp_min(0)
        mass=torch.einsum('brn,bnp->brp',overlap.float(),write.float())
        return mass/mass.sum(-1,keepdim=True).clamp_min(1e-6)
