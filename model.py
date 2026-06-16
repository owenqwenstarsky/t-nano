"""Small sparse MoE language model.

Default config targets the requested sparse budget:
- 1k default context length
- 20 routed experts total
- ~5.0M parameters per expert (SwiGLU, d_model=256, hidden=6528)
- top-4 routing, so ~20M expert parameters are active per token
- ~100M total expert parameters, with a small dense transformer overhead
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MoELMConfig:
    vocab_size: int = 8000
    block_size: int = 1024
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 256
    n_experts: int = 20
    expert_hidden_size: int = 6528  # 3 * 256 * 6528 = 5,013,504 params/expert
    top_k: int = 4
    dropout: float = 0.0
    rope_theta: float = 10000.0
    aux_loss_coef: float = 0.01
    router_z_loss_coef: float = 0.001
    tie_embeddings: bool = True

    @classmethod
    def from_dict(cls, data: Dict) -> "MoELMConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in valid})

    def to_dict(self) -> Dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


def rotate_half_interleaved(x: torch.Tensor) -> torch.Tensor:
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., ::2] = -x_odd
    out[..., 1::2] = x_even
    return out


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_position: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_position, dtype=torch.float)
        freqs = torch.outer(t, inv_freq)
        cos = torch.repeat_interleave(freqs.cos(), 2, dim=-1)[None, None, :, :]
        sin = torch.repeat_interleave(freqs.sin(), 2, dim=-1)[None, None, :, :]
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(-2)
        cos = self.cos[:, :, start_pos : start_pos + seq_len].to(dtype=q.dtype, device=q.device)
        sin = self.sin[:, :, start_pos : start_pos + seq_len].to(dtype=q.dtype, device=q.device)
        return (q * cos) + (rotate_half_interleaved(q) * sin), (k * cos) + (rotate_half_interleaved(k) * sin)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: MoELMConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, config.block_size, config.rope_theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.proj(y)


class SwiGLUExpert(nn.Module):
    def __init__(self, config: MoELMConfig):
        super().__init__()
        self.w_gate = nn.Linear(config.n_embd, config.expert_hidden_size, bias=False)
        self.w_up = nn.Linear(config.n_embd, config.expert_hidden_size, bias=False)
        self.w_down = nn.Linear(config.expert_hidden_size, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ExpertPool(nn.Module):
    def __init__(self, config: MoELMConfig):
        super().__init__()
        self.experts = nn.ModuleList([SwiGLUExpert(config) for _ in range(config.n_experts)])

    @property
    def params_per_expert(self) -> int:
        return sum(p.numel() for p in self.experts[0].parameters())


class RoutedMoE(nn.Module):
    def __init__(self, config: MoELMConfig):
        super().__init__()
        self.n_experts = config.n_experts
        self.top_k = config.top_k
        self.router = nn.Linear(config.n_embd, config.n_experts, bias=False)

    def forward(self, x: torch.Tensor, pool: ExpertPool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        flat_x = x.reshape(-1, orig_shape[-1])
        router_logits = self.router(flat_x.float())
        top_logits, top_idx = torch.topk(router_logits, k=self.top_k, dim=-1)
        top_weights = F.softmax(top_logits, dim=-1).to(dtype=flat_x.dtype)

        out = torch.zeros_like(flat_x)
        for expert_id, expert in enumerate(pool.experts):
            mask = top_idx == expert_id
            if not mask.any():
                continue
            token_idx, slot_idx = mask.nonzero(as_tuple=True)
            expert_out = expert(flat_x[token_idx])
            out.index_add_(0, token_idx, expert_out * top_weights[token_idx, slot_idx].unsqueeze(-1))

        router_probs = F.softmax(router_logits, dim=-1)
        assignment = F.one_hot(top_idx, num_classes=self.n_experts).float().sum(dim=1) / self.top_k
        tokens_per_expert = assignment.mean(dim=0)
        prob_per_expert = router_probs.mean(dim=0)
        aux_loss = self.n_experts * torch.sum(tokens_per_expert * prob_per_expert)
        z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()
        return out.view(orig_shape), aux_loss, z_loss


class Block(nn.Module):
    def __init__(self, config: MoELMConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.moe_norm = RMSNorm(config.n_embd)
        self.moe = RoutedMoE(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, pool: ExpertPool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.dropout(self.attn(self.attn_norm(x)))
        moe_out, aux_loss, z_loss = self.moe(self.moe_norm(x), pool)
        x = x + self.dropout(moe_out)
        return x, aux_loss, z_loss


class MoELanguageModel(nn.Module):
    def __init__(self, config: MoELMConfig):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.expert_pool = ExpertPool(config)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.norm = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        _, seq_len = input_ids.shape
        if seq_len > self.config.block_size:
            raise ValueError(f"sequence length {seq_len} exceeds block_size {self.config.block_size}")

        x = self.drop(self.tok_embeddings(input_ids))
        aux_losses = []
        z_losses = []
        for block in self.blocks:
            x, aux, z = block(x, self.expert_pool)
            aux_losses.append(aux)
            z_losses.append(z)
        x = self.norm(x)
        logits = self.lm_head(x)

        out: Dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(labels)
            if loss_mask is not None:
                mask = loss_mask.to(per_token.dtype)
                lm_loss = (per_token * mask).sum() / mask.sum().clamp_min(1.0)
            else:
                valid = (labels != -100).to(per_token.dtype)
                lm_loss = (per_token * valid).sum() / valid.sum().clamp_min(1.0)
            aux_loss = torch.stack(aux_losses).mean()
            z_loss = torch.stack(z_losses).mean()
            loss = lm_loss + (self.config.aux_loss_coef * aux_loss) + (self.config.router_z_loss_coef * z_loss)
            out.update({"loss": loss, "lm_loss": lm_loss, "aux_loss": aux_loss, "z_loss": z_loss})
        return out

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: Optional[int] = None,
        temperature: float = 0.8,
        top_k: Optional[int] = 50,
        top_p: float = 0.95,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx = input_ids[:, -self.config.block_size :]
            logits = self(idx)["logits"][:, -1, :]
            if temperature <= 0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                if top_p is not None and top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum = torch.cumsum(probs, dim=-1)
                    remove = cum > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf"))
                    logits.scatter_(1, sorted_idx, sorted_logits)
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_id], dim=1)
            if eos_token_id is not None and torch.all(next_id == eos_token_id):
                break
        return input_ids


def parameter_report(model: MoELanguageModel) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    expert_total = sum(p.numel() for p in model.expert_pool.parameters())
    per_expert = model.expert_pool.params_per_expert
    dense = total - expert_total
    active_approx = dense + (model.config.top_k * per_expert)
    return {
        "total_parameters": total,
        "dense_shared_parameters": dense,
        "expert_parameters_total": expert_total,
        "parameters_per_expert": per_expert,
        "active_parameters_approx": active_approx,
    }
