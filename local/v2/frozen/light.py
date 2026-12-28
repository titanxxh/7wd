"""Policy reference and two-tensor export. Inputs are actor-visible features only."""
from typing import Dict, List, Tuple
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from pointer import Block

Pack = Dict[str, Tensor]


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(384), nn.Linear(384,384),
                                    nn.ReLU(), nn.Linear(384,384))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(x)


def safe_pool(x: Tensor, ok: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    mask = ok.unsqueeze(-1)
    total = x.masked_fill(~mask, 0.).sum(1)
    maximum = x.masked_fill(~mask, -torch.inf).max(1).values
    count = ok.sum(1, keepdim=True)
    return total, maximum.masked_fill(count == 0, 0.), total/count.clamp_min(1)


def messages(x: Tensor, valid: Tensor, edge: Tensor) -> Tensor:
    # edge[u,v] sends from v into u. Never add a reverse relation implicitly.
    b = valid.size(0)
    d = x.size(-1)
    active = ((edge >= 1) & (edge <= 4)) | ((edge >= 6) & (edge <= 9))
    ids = torch.nonzero(active & valid.unsqueeze(2) & valid.unsqueeze(1))
    row = ids[:, 0]*64 + ids[:, 1]
    src = ids[:, 0]*64 + ids[:, 2]
    kind = edge.flatten().index_select(0, row*64 + ids[:, 2])
    ch = (kind != 3).long() + (kind >= 6).long()
    index = row*3 + ch
    y = x.new_zeros((b*64*3, d))
    y.index_add_(0, index, x.reshape(-1,d).index_select(0,src))
    count = x.new_zeros(b*64*3)
    count.index_add_(0,index,(ch != 0).to(x.dtype))
    return (y/count.clamp_min(1.).unsqueeze(1)).view(b,64,3*d)


class Light(nn.Module):
    __constants__ = ["d", "interaction"]
    def __init__(self, static: Tensor, d: int, interaction: bool):
        super().__init__()
        assert d in (64,96) and static.shape == (184,24)
        self.d = d
        self.interaction = interaction
        self.register_buffer("static", static)
        self.register_buffer("types", torch.repeat_interleave(
            torch.arange(8), torch.tensor([25,6,6,8,5,8,4,2])))
        self.register_buffer("mid", torch.arange(184).repeat_interleave(14), persistent=False)
        self.register_buffer("ctx", torch.arange(14).repeat(184), persistent=False)
        self.material = nn.Embedding(184,32,padding_idx=0)
        self.decree = nn.Embedding(17,16,padding_idx=0)
        self.entity = nn.Linear(48,d)
        self.slot = nn.Embedding(8,d)
        self.identity = nn.Linear(48,d,bias=False)
        self.enter = nn.LayerNorm(d)
        self.message = nn.Linear(3*d,d)
        self.finish = nn.LayerNorm(d)
        self.hall = nn.Linear(d,32)
        self.categories = nn.ModuleList(nn.Embedding(n,8) for n in (49,50,50,50,50,4,10,5))
        self.global_net = nn.Sequential(nn.Linear(10*d+192+220,384),nn.LayerNorm(384),
                        nn.ReLU(),Residual(),Residual(),Residual(),nn.LayerNorm(384))
        self.inject = nn.Linear(384,d)
        self.null = nn.Parameter(torch.randn(d)*.02)
        self.context = nn.Embedding(14,16,padding_idx=0)
        self.fallback = nn.Sequential(nn.Linear(72,d),nn.SiLU(),nn.LayerNorm(d))
        self.kind = nn.Embedding(42,32)
        self.param = nn.Embedding(46,16)
        self.wg = nn.Linear(384,128,bias=False)
        self.wx = nn.Linear(2*d+72,128)
        self.action_norm = nn.LayerNorm(128)
        self.candidates = Block(128,4,256,False) if interaction else None
        self.hidden = None if interaction else nn.Linear(128,128)
        self.score = nn.Linear(128,1)
        nn.init.normal_(self.score.weight,std=.01)
        nn.init.zeros_(self.score.bias)

    def table(self) -> Tensor:
        x = torch.cat([self.material(self.mid),self.static.index_select(0,self.mid),
                       self.context(self.ctx)],dim=-1)
        return self.fallback(x)

    def pool(self, z: Pack, h: Tensor) -> Tensor:
        valid = z['entity_valid']
        features = z['entity_feats']
        take = features[:,:25,7] == 1
        total, maximum, _ = safe_pool(h[:,:25], valid[:,:25] & take)
        _, _, blocked = safe_pool(h[:,:25], valid[:,:25] & ~take)
        halls = self.hall(h[:,25:31]).masked_fill(~valid[:,25:31,None],0.).flatten(1)
        pt, pm, _ = safe_pool(h[:,31:37],valid[:,31:37])
        own = (features[:,37:45,2] == 1) & valid[:,37:45]
        other = (features[:,37:45,3] == 1) & valid[:,37:45]
        a = h[:,37:45].masked_fill(~own.unsqueeze(2),0.).sum(1)
        b = h[:,37:45].masked_fill(~other.unsqueeze(2),0.).sum(1)
        parts = torch.jit.annotate(List[Tensor], [total,maximum,blocked,halls,pt,pm,a,b])
        for first, stop in [(45,50),(50,58),(58,62)]:
            parts.append(h[:,first:stop].masked_fill(~valid[:,first:stop,None],0.).sum(1))
        parts.append(z['global_cont'])
        for i,emb in enumerate(self.categories):
            parts.append(emb(z['global_cat'][:,i].long()))
        return torch.cat(parts,dim=1)

    def graph_state(self, z: Pack) -> Tuple[Tensor,Tensor]:
        valid = z['entity_valid']
        n = valid.size(0)
        d = self.d
        ix = torch.nonzero(valid.flatten()).flatten()
        mat = z['material_ids'].flatten().index_select(0,ix).long()
        laws = z['decree_ids'].reshape(-1,2).index_select(0,ix).long()
        ids = torch.cat([self.material(mat),self.decree(laws).sum(1)],-1)
        slots = self.slot(self.types.index_select(0,ix%64))
        feats = z['entity_feats'].reshape(-1,48).index_select(0,ix)
        e = self.enter(F.silu(self.entity(feats) + slots + self.identity(ids)))
        spread = e.new_zeros((n*64,d)).index_copy_(0,ix,e).view(n,64,d)
        msg = messages(spread,valid,z['edge_type']).view(-1,3*d).index_select(0,ix)
        result = self.finish(e + self.message(msg))
        h = e.new_zeros((n*64,d)).index_copy_(0,ix,result).view(n,64,d)
        g = self.global_net(self.pool(z,h))
        return (h+self.inject(g).unsqueeze(1)).masked_fill(~valid.unsqueeze(2),0.),g

    def ref(self, h: Tensor, row: Tensor, ref: Tensor, ctx: Tensor, tab: Tensor) -> Tensor:
        index = row*64 + ref.clamp(0,63)
        present = h.reshape(-1,self.d).index_select(0,index)
        back = tab.index_select(0,(ref-63).clamp_min(0)*14+ctx)
        return torch.where((ref<0).unsqueeze(1),self.null,
                           torch.where((ref<64).unsqueeze(1),present,back))

    def fuse(self, z: Pack, h: Tensor, g: Tensor, row: Tensor, tab: Tensor) -> Tensor:
        a = self.ref(h,row,z['arg1_ref'].long(),z['arg1_ctx'].long(),tab)
        b = self.ref(h,row,z['arg2_ref'].long(),z['arg2_ctx'].long(),tab)
        xx = torch.cat([self.kind(z['kind'].long()),a,b,self.param(z['param_code'].long()),
                        z['action_feats']],dim=-1)
        return self.action_norm(F.silu(self.wx(xx)+self.wg(g).index_select(0,row)))

    def packed_scores(self, u: Tensor, sizes: Tensor, ids: Tensor) -> Tensor:
        if self.candidates is None:
            assert self.hidden is not None
            return self.score(F.silu(self.hidden(u))).squeeze(1)
        else:
            start = sizes.cumsum(0)-sizes
            logits = u.new_zeros(len(u))
            last = 0
            for bound in [16,32,64,128,ids.shape[1]]:
                if bound <= last:
                    continue
                selected = torch.nonzero((sizes>last)&(sizes<=bound)).flatten()
                last = bound
                if selected.numel() == 0:
                    continue
                col = torch.arange(bound,device=u.device).unsqueeze(0)
                valid = col<sizes.index_select(0,selected).unsqueeze(1)
                index = (start.index_select(0,selected).unsqueeze(1)+col).masked_fill(~valid,0)
                packed = u.index_select(0,index.flatten()).view(-1,bound,128)
                packed = packed.masked_fill(~valid.unsqueeze(2),0.)
                attended = self.candidates(packed,valid,ids)
                scores = self.score(attended).squeeze(2)
                logits.index_copy_(0,index[valid],scores[valid])
            return logits

    def by_action(self,z: Pack,h: Tensor,g: Tensor) -> Tensor:
        ids = z['legal_ids']
        valid = ids>=0
        order = ids.long().masked_fill(~valid,4512).argsort(1)
        keep = torch.nonzero(valid.gather(1,order))
        row = keep[:,0]
        position = row*ids.size(1)+order.flatten().index_select(0,row*ids.size(1)+keep[:,1])
        csr = torch.jit.annotate(Dict[str,Tensor],{})
        for key in ['kind','arg1_ref','arg2_ref','arg1_ctx','arg2_ctx','param_code','action_feats']:
            csr[key] = z[key].flatten(0,1).index_select(0,position)
        u = self.fuse(csr,h,g,row,self.table())
        scores = self.packed_scores(u,valid.sum(1),ids)
        return scores.new_full((ids.numel(),),-1.e9).scatter_(0,position,scores).view_as(ids)

    @torch.jit.export
    def compact(self, z: Pack) -> Tensor:
        h,g = self.graph_state(z)
        return self.by_action(z,h,g)

    @torch.jit.export
    def log_probs(self, z: Pack) -> Tensor:
        return F.log_softmax(self.compact(z),dim=1)

    def forward(self, info: Tensor, legal_mask: Tensor) -> Tensor:
        z = torch.ops.duel_arch0.pack(info,legal_mask)
        ids = z['legal_ids'].long()
        logits = self.compact(z)
        out = logits.new_full((info.size(0),4513),-1.e9)
        out.scatter_(1,ids.masked_fill(ids<0,4512),logits)
        return out[:,:4512].contiguous()
