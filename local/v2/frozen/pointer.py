"""Phase 0a only. Frozen random forward, no optimizer, fitting, loss or teacher."""

from typing import Dict, List
import torch
from torch import Tensor, nn
from torch.nn import functional as F

Pack = Dict[str, Tensor]


class Block(nn.Module):
    """Pre-norm block. Keys are masked, queries are cleared after each residual."""

    def __init__(self, width: int, heads: int, ff: int, relations: bool):
        super().__init__()
        assert width == heads * 32
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.bias = nn.Embedding(12, heads) if relations else None
        self.feed = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, ff),
            nn.GELU() if relations else nn.SiLU(),
            nn.Linear(ff, width),
        )

    def forward(self, x: Tensor, valid: Tensor, edges: Tensor) -> Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, 32).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        logits = torch.matmul(q, k.transpose(-2, -1)) * 0.1767766952966369
        if self.bias is not None:
            logits = logits + self.bias(edges.long()).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~valid[:, None, None, :], -torch.inf)
        value = torch.matmul(logits.softmax(-1), v).transpose(1, 2).reshape(b, n, d)
        inactive = ~valid.unsqueeze(-1)
        x = (x + self.project(value)).masked_fill(inactive, 0.0)
        return (x + self.feed(x)).masked_fill(inactive, 0.0)


class Pointer(nn.Module):
    """The compact and two-tensor paths share one set of parameters."""

    def __init__(self, static: Tensor):
        super().__init__()
        assert tuple(static.shape) == (184, 24)
        self.register_buffer("static", static)
        self.register_buffer(
            "types", torch.repeat_interleave(torch.arange(8), torch.tensor([25, 6, 6, 8, 5, 8, 4, 2]))
        )
        self.register_buffer("hub", (torch.arange(64) >= 62).float().view(1, 64, 1))
        self.categories = nn.ModuleList([nn.Embedding(n, 8) for n in (49, 50, 50, 50, 50, 4, 10, 5)])
        self.global_in = nn.Sequential(nn.Linear(156 + 8 * 8, 192), nn.SiLU(), nn.LayerNorm(192))
        self.material = nn.Embedding(184, 32, padding_idx=0)
        self.decree = nn.Embedding(17, 16, padding_idx=0)
        self.entity = nn.Linear(48, 192)
        self.identity = nn.Linear(32 + 16, 192, bias=False)
        self.slot = nn.Embedding(8, 192)
        self.condition = nn.Linear(192, 192)
        self.graph = nn.ModuleList([Block(192, 6, 512, True) for _ in range(3)])
        self.pool = nn.Sequential(nn.Linear(4 * 192, 192), nn.SiLU(), nn.LayerNorm(192))
        self.null = nn.Parameter(torch.randn(192) * 0.02)
        self.context = nn.Embedding(14, 16, padding_idx=0)
        self.fallback = nn.Sequential(nn.Linear(32 + 24 + 16, 192), nn.SiLU(), nn.LayerNorm(192))
        self.kind = nn.Embedding(42, 32)
        self.param = nn.Embedding(46, 16)
        self.fuse = nn.Sequential(nn.Linear(192 + 456, 128), nn.SiLU(), nn.LayerNorm(128))
        self.candidates = Block(128, 4, 256, False)
        self.score = nn.Linear(128, 1)
        nn.init.normal_(self.score.weight, std=0.01)
        nn.init.zeros_(self.score.bias)

    def graph_state(self, z: Pack):
        x = torch.jit.annotate(List[Tensor], [z["global_cont"]])
        for j, emb in enumerate(self.categories):
            x.append(emb(z["global_cat"][:, j].long()))
        g = self.global_in(torch.cat(x, -1))
        valid = z["entity_valid"]
        pair = self.decree(z["decree_ids"].long()).sum(dim=2)
        key = torch.cat((self.material(z["material_ids"].long()), pair), dim=-1)
        h = self.entity(z["entity_feats"]) + self.slot(self.types) + self.identity(key)
        h = h + self.condition(g).unsqueeze(1) + g.unsqueeze(1) * self.hub
        h = h.masked_fill(~valid.unsqueeze(-1), 0.0)
        for block in self.graph:
            h = block(h, valid, z["edge_type"])
        mean = h.sum(1) / valid.sum(1, keepdim=True)
        state = self.pool(torch.cat([h[:, 62], h[:, 63], mean, g], -1))
        return h, state

    def reference(self, ref: Tensor, ctx: Tensor, h: Tensor) -> Tensor:
        active = torch.gather(h, 1, ref.long().clamp(0, 63).unsqueeze(-1).expand(-1, -1, 192))
        mat = (ref.long() - 63).clamp_min(0)
        off = self.fallback(
            torch.cat((self.material(mat), self.static[mat], self.context(ctx.long())), dim=-1)
        )
        return torch.where(
            (ref < 0).unsqueeze(-1), self.null, torch.where((ref < 64).unsqueeze(-1), active, off)
        )

    def by_action(self, z: Pack, h: Tensor, state: Tensor) -> Tensor:
        valid = z["legal_ids"] >= 0
        a = self.reference(z["arg1_ref"], z["arg1_ctx"], h)
        b = self.reference(z["arg2_ref"], z["arg2_ctx"], h)
        u = self.fuse(
            torch.cat(
                [
                    state.unsqueeze(1).expand(-1, a.size(1), -1),
                    self.kind(z["kind"].long()),
                    a,
                    b,
                    self.param(z["param_code"].long()),
                    z["action_feats"],
                ],
                dim=-1,
            )
        )
        u = u.masked_fill(~valid.unsqueeze(-1), 0.0)
        out = self.candidates(u, valid, z["edge_type"])
        return self.score(out).squeeze(-1).masked_fill(~valid, -1e9)

    @torch.jit.export
    def compact(self, z: Pack) -> Tensor:
        h, state = self.graph_state(z)
        return self.by_action(z, h, state)

    @torch.jit.export
    def log_probs(self, z: Pack) -> Tensor:
        return F.log_softmax(self.compact(z), dim=-1)

    def forward(self, info: Tensor, legal_mask: Tensor) -> Tensor:
        z = torch.ops.duel_arch0.pack(info, legal_mask)
        numbers = z["legal_ids"].long()
        logits = self.compact(z)
        # Reserve a throwaway column for padding. Never alias a valid action.
        dense = logits.new_full((info.size(0), 4513), -1e9)
        dense.scatter_(1, numbers.masked_fill(numbers < 0, 4512), logits)
        return dense[:, :4512].contiguous()
