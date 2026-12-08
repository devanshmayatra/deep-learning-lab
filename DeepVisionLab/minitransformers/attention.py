import torch
from torch import nn

class SelfAttention(nn.Module):
    def __init__(self, embed_dim, head_dim, causal=False):
        super().__init__()
        
        self.q_proj = nn.Linear(embed_dim, head_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, head_dim, bias=False)
        
        self.scale = head_dim ** -0.5
        self.causal = causal
    
    def forward(self, x):
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        scores = (Q @ K.transpose(-2, -1)) * self.scale

        if self.causal:
            T = x.shape[1]
            allowed = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            scores = scores.masked_fill(~allowed, -torch.inf)

        weights = scores.softmax(dim=-1)
        return weights @ V



class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, causal=False):
        super().__init__()
        if num_heads < 1 or embed_dim % num_heads != 0:
            raise ValueError("num_heads must be a positive divisor of embed_dim")

        head_dim = embed_dim // num_heads
        self.heads = nn.ModuleList(
            SelfAttention(embed_dim, head_dim, causal=causal)
            for _ in range(num_heads)
        )
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x):
        head_outputs = []
        for head in self.heads:
            head_outputs.append(head(x))

        combined = torch.cat(head_outputs, dim=-1)
        return self.out_proj(combined)