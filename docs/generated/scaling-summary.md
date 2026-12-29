# Training on a faster GPU and with fewer CPU cores

Hours are the time of the training steps for 100 million images at the measured rate. *Limit* is the same
model on one batch already in GPU memory, and *of limit* divides each cell's rate by the limit measured
in the same process. Medians over five seeds. The A100 and the L4 with 12 vCPUs use batch 256.

## L4, 12 vCPUs: ResNet-18

Limit 1,731 images/s, 16.1 h.

| Recipe | Path | Images/s | Of limit | Hours | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| + ColorJitter + Erasing | AlbumentationsX | 1,667 | 95% | 16.7 | 4,844 |
| + ColorJitter + Erasing | DALI | 1,596 | 92% | 17.4 | 6,846 |
| + ColorJitter + Erasing | TorchVision CPU | 654 | 38% | 42.5 | 4,842 |
| + RandAugment | AlbumentationsX | 1,707 | 99% | 16.3 | 4,842 |
| + RandAugment | DALI | 1,650 | 96% | 16.8 | 6,656 |
| + RandAugment | TorchVision CPU | 1,150 | 67% | 24.1 | 4,844 |

## A100, 12 vCPUs: ResNet-18

Limit 7,181 images/s, 3.9 h.

| Recipe | Path | Images/s | Of limit | Hours | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| + ColorJitter + Erasing | DALI | 4,043 | 56% | 6.9 | 6,994 |
| + ColorJitter + Erasing | AlbumentationsX | 1,792 | 25% | 15.5 | 5,118 |
| + ColorJitter + Erasing | Pillow-AllSIMD | 1,192 | 17% | 23.3 | 5,118 |
| + ColorJitter + Erasing | TorchVision CPU | 651 | 9% | 42.7 | 5,118 |
| + RandAugment | DALI | 4,020 | 56% | 6.9 | 6,802 |
| + RandAugment | AlbumentationsX | 2,080 | 29% | 13.4 | 5,118 |
| + RandAugment | Pillow-AllSIMD | 1,813 | 25% | 15.3 | 5,118 |
| + RandAugment | TorchVision CPU | 1,146 | 16% | 24.2 | 5,118 |

## A100, 12 vCPUs: ResNet-34

Limit 4,652 images/s, 6.0 h.

| Recipe | Path | Images/s | Of limit | Hours | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| + ColorJitter + Erasing | DALI | 3,626 | 78% | 7.7 | 8,296 |
| + ColorJitter + Erasing | AlbumentationsX | 1,772 | 38% | 15.7 | 6,484 |
| + ColorJitter + Erasing | TorchVision CPU | 661 | 14% | 42.0 | 6,484 |
| + RandAugment | DALI | 3,584 | 77% | 7.8 | 8,278 |
| + RandAugment | AlbumentationsX | 2,044 | 44% | 13.6 | 6,466 |
| + RandAugment | TorchVision CPU | 1,171 | 25% | 23.7 | 6,466 |

## A100, 12 vCPUs: ResNet-50

Limit 2,570 images/s, 10.8 h.

| Recipe | Path | Images/s | Of limit | Hours | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| + ColorJitter + Erasing | DALI | 2,469 | 96% | 11.2 | 16,626 |
| + ColorJitter + Erasing | AlbumentationsX | 1,738 | 68% | 16.0 | 14,676 |
| + ColorJitter + Erasing | TorchVision CPU | 662 | 26% | 41.9 | 14,674 |
| + RandAugment | DALI | 2,508 | 98% | 11.1 | 16,434 |
| + RandAugment | AlbumentationsX | 1,971 | 77% | 14.1 | 14,674 |
| + RandAugment | TorchVision CPU | 1,152 | 45% | 24.1 | 14,674 |

## A100, 12 vCPUs: ResNet-101

Limit 1,681 images/s, 16.5 h.

| Recipe | Path | Images/s | Of limit | Hours | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| + ColorJitter + Erasing | AlbumentationsX | 1,656 | 99% | 16.8 | 19,990 |
| + ColorJitter + Erasing | DALI | 1,650 | 98% | 16.8 | 21,802 |
| + ColorJitter + Erasing | TorchVision CPU | 658 | 39% | 42.2 | 19,990 |
| + RandAugment | DALI | 1,664 | 99% | 16.7 | 21,610 |
| + RandAugment | AlbumentationsX | 1,657 | 99% | 16.8 | 19,990 |
| + RandAugment | TorchVision CPU | 1,141 | 68% | 24.3 | 19,990 |

## ResNet-18 with ColorJitter and Erasing, hours for 100 million images

| Path | L4, 16 vCPUs | L4, 12 vCPUs | A100, 12 vCPUs |
| --- | ---: | ---: | ---: |
| TorchVision CPU | 33.2 | 42.5 | 42.7 |
| AlbumentationsX | 16.3 | 16.7 | 15.5 |
| DALI | 17.7 | 17.4 | 6.9 |

## ResNet-18 with ColorJitter and Erasing, dollars for 100 million images

| Path | L4, 16 vCPUs, $1.15/h | A100, 12 vCPUs, $3.67/h |
| --- | ---: | ---: |
| TorchVision CPU | $38.1 | $156.6 |
| Pillow-AllSIMD | $20.4 | $85.5 |
| DALI | $20.4 | $25.2 |
| AlbumentationsX | $18.7 | $56.9 |

## Images/s per vCPU, measured where the CPU limits ResNet-18 on the A100

| Path | ColorJitter + Erasing | RandAugment |
| --- | ---: | ---: |
| AlbumentationsX | 149 | 173 |
| Pillow-AllSIMD | 99 | 151 |
| TorchVision CPU | 54 | 95 |

Prices are Google Cloud on-demand rates for the whole VM in us-central1 on 29 December 2026.
