# Augmentation input-pipeline benchmark

The fastest augmentation library does not always give the fastest training. This benchmark measures eight ways to turn ImageNet JPEG files into a normalized batch on an NVIDIA GPU. For each path it records how many images per second reach the GPU, how much GPU memory the process holds, and how fast a ResNet trains when that path feeds it on an L4 and an A100. The paths are AlbumentationsX, Pillow, Pillow-AllSIMD, TorchVision and Kornia on the CPU and on the GPU, and NVIDIA DALI.

The author maintains AlbumentationsX. Every setting is fixed in the [execution contract](docs/benchmark_execution_contract.md) before a run, and the code, run manifests, and per-seed results are public. The [preprint](paper/main.tex) describes the method and results in full.

![When a batch arrives late, the GPU sits idle and completes fewer steps in the same time.](docs/generated/batch-wait.png)

The data loader prepares the next batch while the GPU trains on the current one. If the GPU finishes first, it waits. How long it waits depends on the JPEG decoder, the augmentations, where they run, and how many CPU cores prepare batches. Timing single operators cannot answer that, so this benchmark times the whole path, from files on disk to a batch the model can use.

<!-- BEGIN GENERATED RESULTS -->

## Results

- **Input pipeline alone.** DALI delivers the most images per second: 6,335, the median over the 34 recipes all paths share, while holding 944 MiB of GPU memory. The CPU paths deliver 1,286 to 3,174 images/s and hold 300 to 440 MiB. DALI decodes only the crop window when a recipe starts with a crop: 6,413 images/s on 24 recipes, against 5,357 on the 10 that need the whole image.
- **ResNet-18 training step (1,714 images/s without input).** AlbumentationsX keeps the step at 95% or more of that rate on every recipe. On their heaviest recipe the others reach 15% (Kornia GPU), 22% (TorchVision GPU), 36% (Kornia CPU), 48% (TorchVision CPU), 62% (Pillow), 91% (DALI) and 92% (Pillow-AllSIMD).
- **ResNet-50 training step (531 images/s without input).** AlbumentationsX, Pillow, TorchVision CPU, Kornia CPU, DALI and Pillow-AllSIMD keep the step at 95% or more of that rate on every recipe. On their heaviest recipe the others reach 36% (Kornia GPU) and 48% (TorchVision GPU).
- **A100 with 12 vCPUs.** With ColorJitter and Erasing, DALI's training speed against AlbumentationsX is 2.3× on ResNet-18, 2.0× on ResNet-34, 1.4× on ResNet-50 and 1.0× on ResNet-101.

2,135 input-pipeline measurements cover 427 path–recipe pairs with 5 seeds each. Every measurement records throughput and peak process GPU memory in the same pass. [Per-seed results](docs/generated/results.json) · [training-step results](docs/generated/training-summary.md)

### Input pipeline alone

The timer runs from JPEG files on local disk to a normalized CUDA `float16` batch of 256×3×224×224. Each path uses its own decoder and places its work on the CPU or the GPU.

![Images per second on the 34 recipes all paths share: one dot per recipe, the bar marks the median. Right: peak process GPU memory.](docs/generated/common-summary.png)

Medians over the 34 recipes that all eight paths support:

| Path | Version | Images/s | Slowest to fastest recipe | Peak GPU memory (MiB) |
| --- | --- | ---: | ---: | ---: |
| DALI | 2.5.0 | 6,335 | 4,338–6,639 | 944 |
| AlbumentationsX | 2.7.7 | 3,174 | 2,450–3,473 | 300 |
| Pillow-AllSIMD | 13.0.0.post4 | 2,782 | 1,690–3,135 | 330 |
| TorchVision CPU | 0.29.2 | 2,610 | 895–3,121 | 330 |
| Pillow | 13.0.0 | 2,239 | 592–3,075 | 330 |
| TorchVision GPU | 0.29.2 | 2,204 | 613–4,468 | 1,276 |
| Kornia GPU | 0.10.0 | 1,556 | 334–1,772 | 568 |
| Kornia CPU | 0.10.0 | 1,286 | 504–1,819 | 440 |

### Each path against AlbumentationsX

The author maintains AlbumentationsX (AX), and AX transforms define the reference effect of each recipe. This section therefore compares every path with AX on the recipes both support. A recipe counts as faster or slower only when the exact 95% interval over seeds excludes equal throughput; the rest are tied.

![Each path's throughput divided by AX's on every recipe both support. Marks show whether the exact 95% interval over seeds excludes equal throughput.](docs/generated/ax-pairs.png)

| Path | Shared recipes | Path faster | Tied | AX faster | Median ratio, path / AX |
| --- | ---: | ---: | ---: | ---: | ---: |
| DALI | 51 | 51 | 0 | 0 | 1.91 |
| Pillow-AllSIMD | 49 | 1 | 1 | 47 | 0.89 |
| TorchVision CPU | 42 | 0 | 0 | 42 | 0.84 |
| TorchVision GPU | 42 | 1 | 2 | 39 | 0.71 |
| Pillow | 49 | 1 | 0 | 48 | 0.70 |
| Kornia GPU | 61 | 0 | 0 | 61 | 0.49 |
| Kornia CPU | 61 | 0 | 0 | 61 | 0.37 |

### Feeding a training step

Here every delivered batch feeds one training step of an untrained torchvision ResNet: `torch.compile`, bfloat16 autocast, SGD, on the same L4. The *ceiling* is the same step on a batch already in GPU memory, measured in the same process before the loader starts. A path at 100% keeps the model fully fed; below that, the model waits for input or shares the GPU with the path's own work.

![Training-step throughput as a share of the model-only ceiling, per path and recipe](docs/generated/training.png)

**ResNet-18, batch 256.** Ceiling 1,714 images/s. Each cell is the share of the ceiling, with images/s in parentheses.

| Path | Crop + flip | + ColorJitter | + ColorJitter + Erasing | + RandAugment |
| --- | ---: | ---: | ---: | ---: |
| AlbumentationsX | 99% (1,740) | 100% (1,724) | 100% (1,706) | 100% (1,687) |
| Pillow-AllSIMD | 98% (1,674) | 92% (1,561) | 92% (1,563) | 99% (1,674) |
| DALI | 97% (1,680) | 92% (1,571) | 91% (1,568) | 95% (1,633) |
| Pillow | 98% (1,719) | 62% (1,086) | 63% (1,092) | 81% (1,383) |
| TorchVision CPU | 98% (1,717) | 49% (854) | 48% (837) | 84% (1,468) |
| Kornia CPU | 82% (1,409) | 39% (668) | 36% (611) | 46% (787) |
| TorchVision GPU | 61% (1,039) | 26% (438) | 22% (378) | 34% (575) |
| Kornia GPU | 82% (1,406) | 16% (279) | 16% (279) | 15% (248) |

**ResNet-50, batch 128.** Ceiling 531 images/s. Each cell is the share of the ceiling, with images/s in parentheses.

| Path | Crop + flip | + ColorJitter | + ColorJitter + Erasing | + RandAugment |
| --- | ---: | ---: | ---: | ---: |
| Pillow-AllSIMD | 99% (527) | 100% (528) | 100% (528) | 100% (527) |
| AlbumentationsX | 99% (535) | 99% (530) | 100% (529) | 100% (529) |
| Pillow | 99% (533) | 99% (531) | 100% (529) | 99% (527) |
| Kornia CPU | 99% (523) | 99% (526) | 99% (524) | 99% (523) |
| TorchVision CPU | 99% (532) | 99% (526) | 99% (523) | 99% (523) |
| DALI | 99% (525) | 97% (517) | 97% (516) | 99% (522) |
| TorchVision GPU | 82% (443) | 53% (278) | 48% (253) | 62% (327) |
| Kornia GPU | 98% (524) | 39% (206) | 38% (205) | 36% (190) |

A dash means the path has no implementation of that recipe. Kornia GPU and TorchVision GPU augment on the GPU inside the training loop, so their work takes GPU time from the step.

### Faster GPU, fewer CPU cores

The fastest path depends on the model, the GPU, and the number of CPU cores. The figures and tables give the training steps for 100 million images. The dashed line is the same model on a batch that is always ready. [All results](docs/generated/scaling-summary.md)

![Hours for 100 million images on the L4 with ColorJitter and Erasing](docs/generated/hours-l4.png)

![Hours for 100 million images on the A100, four ResNet depths and two recipes](docs/generated/hours-a100.png)

**ResNet-18 with ColorJitter and Erasing, hours for 100 million images.**

| Path | L4, 16 vCPUs | L4, 12 vCPUs | A100, 12 vCPUs |
| --- | ---: | ---: | ---: |
| TorchVision CPU | 33.2 | 42.5 | 42.7 |
| AlbumentationsX | 16.3 | 16.7 | 15.5 |
| DALI | 17.7 | 17.4 | 6.9 |

**ResNet-18 with ColorJitter and Erasing, dollars for 100 million images.**

| Path | L4, 16 vCPUs, $1.15/h | A100, 12 vCPUs, $3.67/h |
| --- | ---: | ---: |
| TorchVision CPU | $38.1 | $156.6 |
| Pillow-AllSIMD | $20.4 | $85.5 |
| DALI | $20.4 | $25.2 |
| AlbumentationsX | $18.7 | $56.9 |

**Images/s per vCPU, measured where the CPU limits ResNet-18 on the A100.**

| Path | ColorJitter + Erasing | RandAugment |
| --- | ---: | ---: |
| AlbumentationsX | 149 | 173 |
| Pillow-AllSIMD | 99 | 151 |
| TorchVision CPU | 54 | 95 |

Prices are Google Cloud on-demand rates for the whole VM in us-central1 on 29 December 2026.

### Measurement settings

One Standard `g2-standard-16` VM with one `nvidia-l4` per job. Input pipeline: 49,999 sorted ImageNet validation JPEGs (all but one CMYK file), 30 warm-up batches and 165 measured batches (42,240 images). Training step: the same files, 10 warm-up and 150 measured batches. Seeds: 137, 138, 139, 140, 141; every path reads the same file order for a given seed. DataLoader paths use 15 workers with prefetch factor 2; DALI uses the same number of threads.

NVML samples the process's GPU memory every 50 ms from before pipeline construction to the end of the cell. Short peaks between samples can be missed. CPU memory is not measured. Training runs: `3606c60e789e` (ResNet-18), `a6a4b6aacbe4` (ResNet-50). Input-pipeline run: `2caced998e81`; `e3b9ea97f9d9` replaces its TorchVision CPU cells.

<!-- END GENERATED RESULTS -->

## How to read the results

- **Units.** Throughput is images per second. Each path–recipe pair is the median over five seeds. Each seed ran as a separate job, usually on a different VM, so the spread includes machine-to-machine variation.
- **Ties.** A path counts as faster or slower than another on a recipe only when the exact 95% interval of their throughput ratio over seeds excludes 1. Tied means the seeds cannot separate the two; it does not prove they are equal. The intervals assume independent seeds and paths that differ by a scale factor; the preprint's section *Reading the numbers* states the assumptions.
- **Same effect, different pixels.** AlbumentationsX transforms define what each recipe should do. The other paths use their own operators with parameters set toward that effect, so crop rounding, interpolation arithmetic, and samplers still differ. The [contract](docs/benchmark_execution_contract.md#rgb-workload-and-reference-implementations) lists the differences.
- **Training ceiling.** In the training-step results, 100% is the rate of the same compiled step on a batch already in GPU memory, measured in the same process. Below 100%, the model waits for input or shares the GPU with the path's own work.
- **Operating points.** The input pipeline runs on one L4 with 16 vCPUs, 15 workers, and files in the page cache. Training also runs on an L4 and an A100 with 12 vCPUs. Cold storage or larger images change the work itself. The benchmark measures speed and memory, not accuracy.

## What is measured

| Path | JPEG decoder | Before the copy to the GPU | On the GPU |
| --- | --- | --- | --- |
| AlbumentationsX | SimpleJPEG | Augment `uint8`, `ToTensorV2`, copy `uint8` | Normalize |
| Pillow, Pillow-AllSIMD | Pillow (the AllSIMD build for the second) | Augment, copy `uint8` | Normalize |
| TorchVision CPU | TorchCodec (CPU) | Augment `uint8`, copy | Normalize |
| TorchVision GPU | TorchCodec, hardware nvJPEG | Read JPEG bytes | Decode, augment each image, normalize |
| Kornia CPU | Kornia Rust reader | Augment `float32`, copy `float16` | Normalize |
| Kornia GPU | Kornia Rust reader | Decode, crop | Augment, normalize |
| DALI | Mixed CPU/GPU decoder | Read | Augment and normalize in the DALI graph |

The input-pipeline workload uses 49,999 ImageNet validation JPEGs (all but one CMYK file) and the 72 recipes in the [RGB catalog](catalog/recipes/rgb.yaml). Most recipes add one augmentation to a crop or resize, so each result isolates that augmentation's cost. The training-step workload uses the same files and a [ladder of training recipes](catalog/recipes/imagenet_train.yaml): random resized crop and flip, then ColorJitter, then random erasing, and RandAugment.

A [transformation census](catalog/operations.yaml) records which AlbumentationsX operations each other library can express, whether or not the benchmark times them.

## Reproduce

Read the [execution contract](docs/benchmark_execution_contract.md) before changing or launching a run. With `uv` and an authenticated `gcloud`, from a clean checkout:

```bash
uv run augbench launch --config configs/families/rgb.yaml
```

```bash
uv run augbench launch --config configs/families/train-resnet18.yaml
```

```bash
uv run augbench launch --config configs/families/train-resnet50.yaml
```

Each command freezes the code, data, and package lock into a run identity, provisions up to 20 L4 VMs, and runs only the cells that are still missing. Running it again resumes the same run. The [report instructions](paper/README.md) rebuild the tables, figures, this section, and the preprint from the stored cells.

## Repository layout

```text
catalog/       recipe catalogs and the transformation census
configs/       workload, model, and GCP configuration
environments/  locked benchmark environment
infra/gcp/     VM bootstrap
src/augbench/  runner, adapters, and fleet controller
paper/         preprint, report generators, generated tables
docs/          execution contract, FAQ, generated figures and results
```

## Citing

If you use this benchmark, its results, or its method, please cite the preprint:

```bibtex
@misc{iglovikov2026rgbinputpipelines,
  title={From JPEG to Training Step: Measuring RGB Input Pipelines on an NVIDIA L4},
  author={Vladimir Iglovikov},
  year={2026},
  eprint={2609.06635},
  archivePrefix={arXiv},
  primaryClass={cs.PF},
  url={https://arxiv.org/abs/2609.06635}
}
```
