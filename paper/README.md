# Preprint and report generators

[*From JPEG to Training Step*](main.tex) is version 3 of [arXiv:2609.06635](https://arxiv.org/abs/2609.06635). It shows when a faster input pipeline speeds up training: eight paths alone, the same paths feeding ResNet-18 and ResNet-50 on an L4, and the main paths feeding four ResNets on an A100. Every number in it comes from the generated files in [`generated/`](generated/), which four scripts build from the stored cells.

## Build the PDF

With a LaTeX distribution, `latexmk`, and PGFPlots installed:

```bash
cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The output is `paper/build/main.pdf`. The generated inputs are checked in, so the PDF builds without access to the cells.

## Regenerate the results

The report combines the immutable runs below. All are under `gs://imagenet_validation/augmentation-benchmark/runs/<run_id>/`, each with a `run.json` manifest and a `cells/` directory. A run's source archive is `code/<code_archive_sha256>/source.tar.gz` under the same root; the source revision is in parentheses. All runs share the package lock `environments/rgb/lock.txt` (PyTorch 2.16.0). A replacement run measures the TorchVision CPU cells with TorchCodec, and the generators use it in place of the original cells.

| Workload | Run | TorchVision CPU replacement |
| --- | --- | --- |
| Input pipeline, L4 | `2caced998e81b0494a023b98fcc65ee8a8d0c55000129196f5467ce9f5c37f2f` (`d9a560b`) | `e3b9ea97f9d91e39923e88a2a861ba56c02f8f0b126ac5bf30d0fad87bcf6fa3` (`5bf5a9c`) |
| ResNet-18, L4, 16 vCPUs | `3606c60e789ea90024360087ddbe50b1340fb13b34a6e47d3020bb681f2e2424` (`706df93`) | `7d4726fb41c74ed90a75a8d0500bb87298c85ceff2a24ee8939fc4b98450b0b1` (`5bf5a9c`) |
| ResNet-50, L4, 16 vCPUs | `a6a4b6aacbe40648d4bd5629337d9f49bde5fff8fb45bed31e3bc98c6f97402d` (`706df93`) | `9fba17a35cda358a2f428331293fb41ad8f7e591f8b818bb3fc999a975c95306` (`5bf5a9c`) |
| ResNet-18, L4, 12 vCPUs | `3ac6a43a4aeb0b5d994ec813ab4db04227c334c099b61318da3a4bc1508680ea` (`9bfc97f`) | `ecdf30ff070e551508f69fc331e3f06829ff73f9fcb094d5a3081980c669a800` (`5bf5a9c`) |
| ResNet-18, A100 | `b3ff2f16377d672c9d31a8bbfab1fffc33cc603c45cfc82da6470a72695a863a` (`d9a560b`) | `323f3106c483280eb1e7dd3d36944b680393ec6b3d33efb938ea1335a6a1f7d2` (`5bf5a9c`) |
| ResNet-34, A100 | `d4785983024ae0efbf494bc096ddef746f65cc49b3ce44d1179b18cb4e002ec2` (`b49b0a3`) | `fc09b863c79a052b727c38100489b82c73b7ef2d73275358600a65ba42e798dd` (`5bf5a9c`) |
| ResNet-50, A100 | `22486bb6d4c457db1e469305bba62561fc9ab0a04cf7c1107ba5b149c3a904ff` (`b16ca65`) | `c6fa74aa4867cdcb136db6d34e141b3a54abd9bc404a7531534a57b03361324b` (`5bf5a9c`) |
| ResNet-101, A100 | `c1f558aa519c70535fa276f2f50f73430db5bcda6952f767023b52b4ea26aafc` (`b16ca65`) | `faf486dfdad6b9125ffb1fe9a6a40fb11b0e4f0e3831bba49b626a30654898b4` (`5bf5a9c`) |
| ResNet-18, A100, Pillow-AllSIMD | `9c84f2579020e71963a1af78494121e736a30628928e5bb4b675af4323025574` (`f8869ad`) | none |
| DALI crop control, L4 | `7d5997b016420a8ed397627ef4c7d696eaf50bac8fe14b378707a3615a5fdd91` (`9e6974a`) | none |

Download each run into `runs/<first 12 characters of the run ID>/`. Then, from the repository root:

```bash
imagenet=catalog/recipes/imagenet_train.yaml
rgb=(--run runs/2caced998e81/run.json --cells runs/2caced998e81/cells)
rgb+=(--torchvision-cpu-run runs/e3b9ea97f9d9/run.json runs/e3b9ea97f9d9/cells catalog/recipes/rgb.yaml)
l4=()
for id in 3606c60e789e a6a4b6aacbe4; do l4+=(--run runs/$id/run.json runs/$id/cells $imagenet); done
for id in 7d4726fb41c7 9fba17a35cda; do l4+=(--torchvision-cpu-run runs/$id/run.json runs/$id/cells $imagenet); done
more=()
for id in 3ac6a43a4aeb b3ff2f16377d 9c84f2579020 d4785983024a 22486bb6d4c4 c1f558aa519c; do
  more+=(--run runs/$id/run.json runs/$id/cells $imagenet)
done
for id in ecdf30ff070e 323f3106c483 fc09b863c79a c6fa74aa4867 faf486dfdad6; do
  more+=(--torchvision-cpu-run runs/$id/run.json runs/$id/cells $imagenet)
done
crop=(runs/7d5997b01642/run.json runs/7d5997b01642/cells catalog/recipes/rgb-dali-crop-control.yaml)

uv run python -m paper.generate_results "${rgb[@]}"
uv run python -m paper.generate_training "${l4[@]}"
uv run python -m paper.generate_scaling "${l4[@]}" "${more[@]}" --crop-control "${crop[@]}"
uv run python -m paper.generate_readme "${rgb[@]}"
```

Run them in this order: `generate_training` and `generate_scaling` write the figures and exports that `generate_readme` reads.

| Script | Writes |
| --- | --- |
| `generate_results` | `paper/generated/`: metrics, recipe and result tables, coverage, versions, figure sources, and the per-seed CSV with intervals |
| `generate_training` | `paper/generated/` training figure, macros, and table; `docs/generated/training-results.{csv,json}` and `training-summary.md` |
| `generate_scaling` | `paper/generated/` hour figures, macros, and tables for the A100, the L4 with 12 vCPUs, cost, and rate per vCPU; `docs/generated/scaling-results.{csv,json}` and `scaling-summary.md` |
| `generate_readme` | The generated section of the repository README, the PNG figures, and `docs/generated/results.json` |

Throughput ratios and verdicts use the exact intervals in [`intervals.py`](intervals.py): an order-statistic interval for one cell's median, and a Hodges–Lehmann interval from the exact Mann–Whitney distribution for a ratio between two paths.
