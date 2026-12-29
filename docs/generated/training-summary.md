# ImageNet training-step results

Each cell trains on the batches an input path delivers and reports images per second over 150 batches. Every recipe
starts with RandomResizedCrop and HorizontalFlip. Ranges are exact order-statistic intervals over 5 seeds; they
cover the median with 93.75% probability. *Of ceiling* divides each cell's rate by the model-only rate measured in
the same process. *vs AX* is the ratio of medians with an exact 95% interval; *tied* means the interval includes
1.00.

## ResNet-18, batch 256

Model-only ceiling: 1,714 images/s (range 1,666–1,770 over 160 cells).

### Crop and flip only

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 1,740 (1,724–1,745) | 99% (99–100) | reference | 0% | 4,842 |
| Pillow | 1,719 (1,715–1,735) | 98% (98–98) | 0.99× tied | 0% | 4,842 |
| TorchVision CPU | 1,717 (1,692–1,728) | 98% (97–98) | 0.99× slower | 0% | 4,844 |
| DALI | 1,680 (1,669–1,703) | 97% (97–98) | 0.97× slower | 80% | 6,400 |
| Pillow-AllSIMD | 1,674 (1,653–1,706) | 98% (98–98) | 0.96× slower | 0% | 4,842 |
| Kornia CPU | 1,409 (1,338–1,429) | 82% (78–82) | 0.81× slower | 46% | 4,842 |
| Kornia GPU | 1,406 (1,369–1,431) | 82% (80–84) | 0.81× slower | 37% | 4,848 |
| TorchVision GPU | 1,039 (1,026–1,047) | 61% (60–61) | 0.60× slower | 0% | 5,530 |

### ColorJitter

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 1,724 (1,700–1,728) | 100% (100–100) | reference | 0% | 4,844 |
| DALI | 1,571 (1,558–1,588) | 92% (91–92) | 0.91× slower | 81% | 6,910 |
| Pillow-AllSIMD | 1,561 (1,545–1,564) | 92% (89–93) | 0.91× slower | 29% | 4,844 |
| Pillow | 1,086 (1,077–1,100) | 62% (62–63) | 0.63× slower | 55% | 4,844 |
| TorchVision CPU | 854 (841–860) | 49% (49–50) | 0.50× slower | 56% | 4,842 |
| Kornia CPU | 668 (654–676) | 39% (38–39) | 0.39× slower | 75% | 4,844 |
| TorchVision GPU | 438 (428–441) | 26% (25–26) | 0.25× slower | 0% | 5,534 |
| Kornia GPU | 279 (278–284) | 16% (16–17) | 0.16× slower | 0% | 4,930 |

### ColorJitter+Erasing

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 1,706 (1,683–1,712) | 100% (100–100) | reference | 0% | 4,842 |
| DALI | 1,568 (1,561–1,581) | 91% (91–92) | 0.92× slower | 81% | 6,848 |
| Pillow-AllSIMD | 1,563 (1,528–1,574) | 92% (89–93) | 0.92× slower | 28% | 4,842 |
| Pillow | 1,092 (1,080–1,096) | 63% (63–65) | 0.64× slower | 53% | 4,842 |
| TorchVision CPU | 837 (831–847) | 48% (48–50) | 0.49× slower | 58% | 4,844 |
| Kornia CPU | 611 (602–625) | 36% (36–37) | 0.36× slower | 78% | 4,842 |
| TorchVision GPU | 378 (370–380) | 22% (22–23) | 0.22× slower | 0% | 5,534 |
| Kornia GPU | 279 (275–282) | 16% (16–17) | 0.16× slower | 0% | 4,930 |

### RandAugment

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 1,687 (1,682–1,691) | 100% (100–100) | reference | 0% | 4,844 |
| Pillow-AllSIMD | 1,674 (1,665–1,695) | 99% (98–99) | 0.99× tied | 0% | 4,844 |
| DALI | 1,633 (1,615–1,641) | 95% (95–96) | 0.97× slower | 78% | 6,526 |
| TorchVision CPU | 1,468 (1,439–1,481) | 84% (84–88) | 0.87× slower | 20% | 4,842 |
| Pillow | 1,383 (1,361–1,396) | 81% (80–82) | 0.82× slower | 39% | 4,844 |
| Kornia CPU | 787 (768–796) | 46% (45–48) | 0.47× slower | 69% | 4,844 |
| TorchVision GPU | 575 (562–576) | 34% (33–34) | 0.34× slower | 0% | 5,540 |
| Kornia GPU | 248 (246–251) | 15% (14–15) | 0.15× slower | 0% | 5,016 |

## ResNet-50, batch 128

Model-only ceiling: 531 images/s (range 522–543 over 160 cells).

### Crop and flip only

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 535 (533–538) | 99% (99–100) | reference | 0% | 7,542 |
| Pillow | 533 (532–538) | 99% (99–99) | 1.00× tied | 0% | 7,542 |
| TorchVision CPU | 532 (520–533) | 99% (98–99) | 1.00× slower | 0% | 7,542 |
| Pillow-AllSIMD | 527 (521–528) | 99% (99–100) | 0.99× slower | 0% | 7,542 |
| DALI | 525 (524–532) | 99% (99–99) | 0.98× slower | 53% | 8,714 |
| Kornia GPU | 524 (524–533) | 98% (98–99) | 0.98× slower | 0% | 7,546 |
| Kornia CPU | 523 (520–528) | 99% (98–99) | 0.98× slower | 0% | 7,542 |
| TorchVision GPU | 443 (442–448) | 82% (82–83) | 0.83× slower | 0% | 8,034 |

### ColorJitter

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pillow | 531 (526–534) | 99% (99–100) | 1.00× tied | 0% | 7,542 |
| AlbumentationsX | 530 (526–536) | 99% (99–100) | reference | 0% | 7,542 |
| Pillow-AllSIMD | 528 (525–530) | 100% (100–100) | 1.00× tied | 0% | 7,542 |
| TorchVision CPU | 526 (521–528) | 99% (99–100) | 0.99× slower | 0% | 7,542 |
| Kornia CPU | 526 (521–526) | 99% (99–99) | 0.99× slower | 0% | 7,542 |
| DALI | 517 (507–520) | 97% (97–98) | 0.98× slower | 57% | 8,970 |
| TorchVision GPU | 278 (277–281) | 53% (52–53) | 0.52× slower | 0% | 8,036 |
| Kornia GPU | 206 (205–207) | 39% (38–39) | 0.39× slower | 0% | 7,570 |

### ColorJitter+Erasing

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 529 (526–534) | 100% (100–100) | reference | 0% | 7,542 |
| Pillow | 529 (526–531) | 100% (99–100) | 1.00× tied | 0% | 7,542 |
| Pillow-AllSIMD | 528 (525–530) | 100% (100–100) | 1.00× tied | 0% | 7,542 |
| Kornia CPU | 524 (522–526) | 99% (99–99) | 0.99× slower | 0% | 7,542 |
| TorchVision CPU | 523 (520–526) | 99% (99–100) | 0.99× slower | 0% | 7,542 |
| DALI | 516 (510–518) | 97% (97–98) | 0.97× slower | 54% | 8,778 |
| TorchVision GPU | 253 (252–255) | 48% (47–48) | 0.48× slower | 0% | 8,038 |
| Kornia GPU | 205 (204–206) | 38% (38–39) | 0.39× slower | 0% | 7,570 |

### RandAugment

| Path | Images/s | Of ceiling | vs AX | Loader wait | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlbumentationsX | 529 (525–533) | 100% (100–100) | reference | 0% | 7,542 |
| Pillow | 527 (526–530) | 99% (99–100) | 1.00× tied | 0% | 7,542 |
| Pillow-AllSIMD | 527 (525–529) | 100% (100–100) | 1.00× tied | 0% | 7,542 |
| Kornia CPU | 523 (521–526) | 99% (99–99) | 0.99× slower | 0% | 7,542 |
| TorchVision CPU | 523 (521–525) | 99% (99–99) | 0.99× slower | 0% | 7,542 |
| DALI | 522 (515–524) | 99% (98–99) | 0.99× slower | 54% | 8,778 |
| TorchVision GPU | 327 (325–330) | 62% (62–63) | 0.62× slower | 0% | 8,040 |
| Kornia GPU | 190 (188–192) | 36% (35–36) | 0.36× slower | 0% | 7,616 |

Loader wait is the share of the window the training loop spent pulling the next batch. GPU work that a path
runs after the batch arrives (Kornia GPU, TorchVision GPU) belongs to the step, and DALI's wait includes
its own GPU work for that batch.
