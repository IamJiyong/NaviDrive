import torch
import torch.nn as nn


class StatusAttentionEncoder(nn.Module):
    """PlanTF State Dropout Encoder (Cheng et al., ICRA 2024) without the dropout.

    Each ego-status scalar becomes its own token and a single learnable query pools them by
    cross-attention (one attention op: no FFN, no LayerNorm, no residual). `group_dim` leading
    inputs are encoded as ONE token. A learnable `anchor` token stands in for PlanTF's always-visible
    pose tokens (the status carries no pose).
    """

    def __init__(self, num_channels: int, dim: int, num_heads: int = 4, group_dim: int = 0):
        super().__init__()
        self.num_channels = num_channels
        self.group_dim = int(group_dim)
        self.in_dim = self.group_dim + num_channels

        self.linears = nn.ModuleList([nn.Linear(1, dim) for _ in range(num_channels)])
        self.group_linear = nn.Linear(self.group_dim, dim) if self.group_dim > 0 else None
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        num_tokens = num_channels + (1 if self.group_dim > 0 else 0)
        self.pos_embed = nn.Parameter(torch.empty(1, num_tokens, dim))
        self.anchor = nn.Parameter(torch.empty(1, 1, dim))
        self.query = nn.Parameter(torch.empty(1, 1, dim))
        for p in (self.pos_embed, self.anchor, self.query):
            nn.init.normal_(p, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, group_dim + num_channels) -> (N, dim)."""
        if x.shape[-1] != self.in_dim:
            raise ValueError(f"expected {self.in_dim} status channels, got {x.shape[-1]}")
        N = x.shape[0]
        scalars = x[:, self.group_dim:]
        tokens = [lin(scalars[:, i, None]) for i, lin in enumerate(self.linears)]
        if self.group_linear is not None:
            tokens.insert(0, self.group_linear(x[:, :self.group_dim]))
        tokens = torch.stack(tokens, dim=1) + self.pos_embed
        keys = torch.cat([self.anchor.expand(N, -1, -1), tokens], dim=1)

        pooled = self.attn(self.query.expand(N, -1, -1), keys, keys, need_weights=False)[0]
        return pooled[:, 0]
