# ImageNet training-step results

Each cell trains on the batches an input path delivers and reports images per second over 150 batches. Every recipe
starts with RandomResizedCrop and HorizontalFlip. Ranges are exact order-statistic intervals over 5 seeds; they
cover the median with 93.75% probability. *Of ceiling* divides each cell's rate by the model-only rate measured in
the same process. *vs AX* is the ratio of medians with an exact 95% interval; *tied* means the interval includes
1.00.

## ResNet-18, batch 256

Model-only ceiling: 1,705 images/s (range 1,677–1,757 over 140 cells).

### Crop and flip only

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 1,733 (1,727–1,749) | 99% (99–100) | reference | 0% | 4,842 |
| TorchVision CPU | 1,700 (1,686–1,714) | 98% (97–98) | 0.98× slower | 0% | 4,844 |
| Pillow | 1,699 (1,676–1,727) | 98% (98–98) | 0.98× slower | 0% | 4,844 |
| Pillow-AllSIMD | 1,697 (1,651–1,717) | 98% (98–99) | 0.98× slower | 0% | 4,844 |
| DALI | 1,654 (1,645–1,656) | 97% (97–97) | 0.95× slower | 80% | 6,400 |
| Kornia GPU | 1,423 (1,409–1,450) | 83% (82–85) | 0.82× slower | 39% | 4,848 |
| Kornia CPU | 1,410 (1,377–1,422) | 82% (80–83) | 0.81× slower | 40% | 4,842 |
| TorchVision GPU | 1,031 (1,028–1,049) | 60% (60–61) | 0.59× slower | 0% | 5,530 |

### ColorJitter

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 1,709 (1,703–1,733) | 99% (99–100) | reference | 0% | 4,844 |
| DALI | 1,566 (1,559–1,573) | 92% (92–93) | 0.92× slower | 81% | 6,974 |
| TorchVision CPU | 984 (974–1,001) | 57% (57–58) | 0.58× slower | 47% | 4,842 |
| Kornia CPU | 674 (666–676) | 40% (39–40) | 0.39× slower | 71% | 4,844 |
| TorchVision GPU | 439 (431–445) | 26% (25–26) | 0.26× slower | 0% | 5,534 |
| Kornia GPU | 286 (284–287) | 17% (17–17) | 0.17× slower | 0% | 4,930 |

### ColorJitter+Erasing

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 1,701 (1,695–1,719) | 100% (100–101) | reference | 0% | 4,842 |
| DALI | 1,553 (1,551–1,564) | 91% (91–92) | 0.91× slower | 80% | 6,848 |
| TorchVision CPU | 960 (947–970) | 56% (56–57) | 0.56× slower | 50% | 4,844 |
| Kornia CPU | 626 (617–634) | 37% (36–38) | 0.37× slower | 76% | 4,842 |
| TorchVision GPU | 376 (372–380) | 22% (22–22) | 0.22× slower | 0% | 5,534 |
| Kornia GPU | 283 (281–285) | 17% (17–17) | 0.17× slower | 0% | 4,930 |

### RandAugment

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 1,705 (1,702–1,707) | 100% (100–100) | reference | 0% | 4,844 |
| Pillow-AllSIMD | 1,691 (1,670–1,706) | 99% (98–100) | 0.99× tied | 0% | 4,842 |
| DALI | 1,625 (1,613–1,630) | 95% (95–96) | 0.95× slower | 79% | 6,590 |
| TorchVision CPU | 1,521 (1,465–1,534) | 90% (86–90) | 0.89× slower | 17% | 4,842 |
| Pillow | 1,381 (1,368–1,392) | 80% (79–83) | 0.81× slower | 40% | 4,842 |
| Kornia CPU | 784 (775–800) | 46% (45–47) | 0.46× slower | 65% | 4,844 |
| TorchVision GPU | 576 (566–582) | 33% (33–34) | 0.34× slower | 0% | 5,540 |
| Kornia GPU | 253 (249–255) | 15% (15–15) | 0.15× slower | 0% | 5,016 |

## ResNet-50, batch 128

Model-only ceiling: 530 images/s (range 524–542 over 140 cells).

### Crop and flip only

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 535 (533–539) | 99% (99–99) | reference | 0% | 7,542 |
| Pillow | 533 (532–534) | 99% (99–100) | 1.00× tied | 0% | 7,542 |
| TorchVision CPU | 530 (526–533) | 99% (99–99) | 0.99× slower | 0% | 7,542 |
| Pillow-AllSIMD | 526 (523–527) | 99% (99–99) | 0.98× slower | 0% | 7,542 |
| DALI | 524 (521–529) | 99% (99–99) | 0.98× slower | 49% | 8,714 |
| Kornia CPU | 524 (521–529) | 98% (98–99) | 0.98× slower | 0% | 7,542 |
| Kornia GPU | 524 (520–526) | 98% (98–99) | 0.98× slower | 0% | 7,546 |
| TorchVision GPU | 440 (438–442) | 83% (82–83) | 0.82× slower | 0% | 8,034 |

### ColorJitter

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 530 (525–533) | 100% (99–100) | reference | 0% | 7,542 |
| Kornia CPU | 526 (522–530) | 99% (99–99) | 0.99× tied | 0% | 7,542 |
| TorchVision CPU | 524 (520–529) | 99% (99–99) | 0.99× tied | 0% | 7,542 |
| DALI | 517 (514–521) | 98% (97–98) | 0.98× slower | 58% | 8,906 |
| TorchVision GPU | 279 (276–280) | 53% (52–53) | 0.53× slower | 0% | 8,036 |
| Kornia GPU | 206 (202–209) | 39% (38–40) | 0.39× slower | 0% | 7,570 |

### ColorJitter+Erasing

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 529 (527–534) | 100% (100–100) | reference | 0% | 7,542 |
| Kornia CPU | 526 (522–530) | 99% (99–99) | 0.99× tied | 0% | 7,542 |
| TorchVision CPU | 526 (523–529) | 99% (99–100) | 0.99× tied | 0% | 7,542 |
| DALI | 516 (514–519) | 97% (97–98) | 0.98× slower | 56% | 8,842 |
| TorchVision GPU | 253 (251–254) | 48% (48–48) | 0.48× slower | 0% | 8,038 |
| Kornia GPU | 204 (201–208) | 38% (38–40) | 0.38× slower | 0% | 7,570 |

### RandAugment

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 528 (525–534) | 100% (100–100) | reference | 0% | 7,542 |
| Pillow-AllSIMD | 528 (525–528) | 100% (100–100) | 1.00× tied | 0% | 7,542 |
| Pillow | 526 (525–530) | 99% (99–99) | 1.00× tied | 0% | 7,542 |
| Kornia CPU | 525 (522–529) | 99% (99–99) | 0.99× tied | 0% | 7,542 |
| TorchVision CPU | 525 (521–529) | 99% (99–99) | 0.99× tied | 0% | 7,542 |
| DALI | 522 (520–526) | 98% (98–99) | 0.99× slower | 53% | 8,778 |
| TorchVision GPU | 329 (327–332) | 62% (62–63) | 0.62× slower | 0% | 8,040 |
| Kornia GPU | 189 (186–193) | 36% (35–37) | 0.36× slower | 0% | 7,616 |

Loader wait is the share of the window the training loop spent pulling the next batch. GPU work that a path
runs after the batch arrives (Kornia GPU, TorchVision GPU) belongs to the step, and DALI's wait includes
its own GPU work for that batch.
