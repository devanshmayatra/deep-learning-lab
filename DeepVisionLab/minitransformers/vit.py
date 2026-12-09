import torch
from torch import nn
from .transformer import TransformerBlock

class VisionTransformer(nn.Module):
    def __init__(
        self, embed_dim=64, num_heads=4, num_classes=10,
        patch_size=8, depth=1, *, image_size=32,
    ):
        super().__init__()
        if image_size <= 0 or patch_size <= 0 or image_size % patch_size != 0:
            raise ValueError("patch_size must be a positive divisor of image_size")

        self.image_size = image_size
        self.patch_size = patch_size
        num_patches = (image_size // patch_size) ** 2
        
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
        
        expected_size = (self.image_size, self.image_size)
        if images.shape[-2:] != expected_size:
            raise ValueError(
                f"Expected image size {expected_size}, got {tuple(images.shape[-2:])}"
            )
        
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