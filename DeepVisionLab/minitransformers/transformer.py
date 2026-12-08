from torch import nn
from .attention import MultiHeadSelfAttention
import torch

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, causal=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, causal=causal)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )        
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))
    
class CharacterTransformerBlock(nn.Module):
    def __init__(self, vocab_size, embed_dim, max_seq_len, num_heads, causal=False):
        super().__init__()
        
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        self.block = TransformerBlock(embed_dim, num_heads, causal=causal)
        self.lm_head = nn.Linear(embed_dim, vocab_size)
        
    def forward(self, token_ids):
        positions = torch.arange(token_ids.size(1), device=token_ids.device)
        
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        out = self.block(x)
        logits = self.lm_head(out)
        
        return logits