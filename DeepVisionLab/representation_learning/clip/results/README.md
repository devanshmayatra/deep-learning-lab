# Toy CLIP results

[Download results.json](results.json) · [Notebook](../clip_from_scratch.ipynb)

## Synthetic data and encoders

Four programmatically drawn 32 × 32 images pair red and blue squares and circles with two-token captions. The image encoder is a small CNN. The text encoder averages 32-dimensional token embeddings. Training uses symmetric contrastive cross-entropy over normalized image and caption embeddings. The augmentation samples integer translations from −6 to +6 pixels on both axes, excluding the four held-out axial offsets.

## Retrieval results

The original model retrieved all four training pairs in both directions. Global average pooling after max pooling replaced the flatten-based spatial head in the third experiment. Each shifted-image measurement uses four shapes at four held-out translations.

| Model and training | Shifted-image caption accuracy |
| --- | --- |
| Flatten head, centered training | 43.8% |
| Flatten head, random translations | 56.2% |
| Global average pooling, random translations | 100.0% |

## Held-out combination

A separate run omitted the blue-circle training pair. With all four captions available at evaluation, it retrieved blue circle on all four translated blue-circle images. This is a single synthetic combination check.
