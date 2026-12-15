# Toy VQA results

[Download results.json](results.json) · [Notebook](../toy_vqa.ipynb)

## 1. Color, shape, and captioning

Start with four synthetic 32 × 32 RGB scenes containing red or blue squares and circles. A CNN with global average pooling makes one image token, followed by question tokens in a width-32 causal transformer with four heads. Train on answers and end tokens, then generate autoregressively. Test translations of ±6 pixels horizontally and vertically. The first model got **32/32** answers plus EOS. The joint VQA and captioning model got **32/32** answers plus EOS and **16/16** exact captions plus EOS.

## 2. Position and counting

Replace the global token with a 2 × 2 grid of CNN tokens for left/right questions. Train on 24 examples with vertical offsets −3, 0, and +3, and test on 16 examples at −6 and +6. The model got **16/16** sides plus EOS. For counting, generate non-overlapping red squares with random sides of 4–10 pixels and random positions, using 1,024 training and 256 test examples. A 4 × 4 grid alone did not improve accuracy. Add 128 equal-area one-vs-two pairs with random translations, 90° rotations, gaps, and quadrant placement. The augmented 4 × 4 run reached **91.8%** and passed all four equal-area probe pairs. This run also trained longer.

| Counting model | Test count accuracy | Equal-area probe pairs correct |
| --- | --- | --- |
| 2 × 2 grid | 80.1% | 0 |
| 4 × 4 grid | 78.1% | 1 |
| 4 × 4 grid + matched pairs | 91.8% | 4 |

## 3. Color-specific counts and spatial relations

Generate non-overlapping red and blue squares at random positions and sizes, and ask both color-count questions per scene. The 4 × 4 model got **306/320** answers plus EOS, **116/128** unequal-count pairs correct, and **109/128** correct both before and after swapping colors. For spatial relations, hold out horizontal position pairs, randomize vertical positions and swap color order. Oversampling same-half training layouts improved held-out answers from **193/240 to 217/240** and fully correct same-half layouts from **0/18 to 16/18**.

## 4. Two-turn dialogue

Generate square/circle scenes with varied colors, object order, and vertical positions on the held-out layout split. The first turn asks for a color and the second asks where that object is. Both models answered the first turn correctly on 544/544 examples. The one-layer model got **272/544** full dialogues and **0/136** paired same-color follow-ups. The two-layer causal model got **544/544** full dialogues and **136/136** paired follow-ups.

## 5. Compositional counting and sweep tests

Ask how many red squares lie on either side of a blue circle in five-object scenes with distractors. Hold out horizontal layouts and vary render positions. The original 4 × 4 model scored **69.9%** on the 512 general count questions. Adding controlled sweeps to training, with the reference circle crossing three square positions, raised that score to **75.8%**. On the separate held-out sweep set, the original and sweep-trained models produced **201/512** and **300/512** exact answers plus EOS, respectively. The latter completed **4/64** sweeps. Flag supervision supplies one yes/no target per square. Coordinate channels, finer pooling, and transformer object tokens did not solve the crossing test.

| Sweep model | Exact count + EOS (of 512) | Correct crossings (of 192) | Complete sweeps (of 64) |
| --- | --- | --- | --- |
| Original compositional model | 201 | 12 | 0 |
| Original + sweep training | 300 | 51 | 4 |
| Direct sweep model | 177 | 0 | 0 |
| Flag supervision | 281 | 55 | 5 |
| Flags + coordinate channels | 269 | 29 | 1 |
| Flags + 8 × 8 grid | 167 | 8 | 0 |
| Object-token transformer | 244 | 0 | 0 |
| Binary-color object-token transformer | 264 | 4 | 0 |

## 6. Detect objects, compare coordinates, and count

First train a small MLP on ground-truth object tokens. It predicts a side flag from square x, circle x, and the question direction. Sum the flags to obtain the answer. Then train a two-convolution strip detector to predict the class and horizontal center from 4 × 32 RGB strips. At evaluation, feed predicted classes and centers into the same comparator. The detector got **100%** strip classification, **0.070 px** center MAE on occupied strips, and exactly one blue circle in **256/256** scenes. The final pipeline assumes the synthetic generator’s strip layout and evaluates only held-out synthetic sweeps.

| Comparator input | Correct counts (of 512) | Correct crossings (of 192) | Complete sweeps (of 64) |
| --- | --- | --- | --- |
| Ground-truth object coordinates | 512 | 192 | 64 |
| Predicted classes and centers | 512 | 192 | 64 |
