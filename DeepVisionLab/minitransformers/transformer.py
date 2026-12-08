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


class VisionTransformer(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4, num_classes=10, patch_size=8, depth=1):
        super().__init__()
        self.patch_size = patch_size
        if patch_size <= 0 or 32 % patch_size != 0:
            raise ValueError("patch_size must be a positive divisor of 32")
        
        num_patches = (32 // patch_size) ** 2
        self.unfold = nn.Unfold(kernel_size=patch_size, stride=patch_size)
        self.patch_proj = nn.Linear(3 * patch_size**2, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position_embedding = nn.Embedding(num_patches + 1, embed_dim)
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads, causal=False)
            for _ in range(depth)
        ])
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, images):
        
        patches = self.unfold(images).transpose(1, 2)
        tokens = self.patch_proj(patches)
        batch_size, num_patches, embed_dim = tokens.shape
        cls = self.cls_token.expand(batch_size, -1, -1)
        sequence = torch.cat([cls, tokens], dim=1)

        positions = torch.arange(sequence.size(1), device=tokens.device)
        x = sequence + self.position_embedding(positions)
        
        encoded = self.blocks(x)
        cls_output = encoded[:, 0, :]
        logits = self.classifier(cls_output)
        
        return logits