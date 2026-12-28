# Preprint and report generators

[*From JPEG to Training Step*](main.tex) is version 3 of [arXiv:2609.06635](https://arxiv.org/abs/2609.06635). It reports the input-pipeline benchmark for eight paths and the training-step benchmark for ResNet-18 and ResNet-50. Every number in it comes from the generated files in [`generated/`](generated/), which three scripts build from the stored cells.

## Build the PDF

With a LaTeX distribution, `latexmk`, and PGFPlots installed:

```bash
cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The output is `paper/build/main.pdf`. The generated inputs are checked in, so the PDF builds without access to the cells.

## Regenerate the results

The report combines three immutable runs. All are under `gs://imagenet_validation/augmentation-benchmark/runs/<run_id>/`, each with a `run.json` manifest and a `cells/` directory. A run's source archive is `code/<code_archive_sha256>/source.tar.gz` under the same root; the recipe catalog comes from it (or from the listed Git revision). All three share the package lock `environments/rgb/lock.txt` (PyTorch 2.16.0).

| Run | Run ID | Source revision |
| --- | --- | --- |
| Input pipeline, all eight paths | `2caced998e81b0494a023b98fcc65ee8a8d0c55000129196f5467ce9f5c37f2f` | `d9a560b` |
| Training step, ResNet-18 | `3606c60e789ea90024360087ddbe50b1340fb13b34a6e47d3020bb681f2e2424` | `d9a560b` |
| Training step, ResNet-50 | `a6a4b6aacbe40648d4bd5629337d9f49bde5fff8fb45bed31e3bc98c6f97402d` | `d9a560b` |

Put each run in its own directory: `run.json`, `cells/`, and the run's recipe catalog (`catalog/recipes/rgb.yaml` or `imagenet_train.yaml`). Then, from the repository root:

```bash
rgb_args=(--run rgb/run.json --cells rgb/cells --recipes rgb/rgb.yaml)
uv run python -m paper.generate_results "${rgb_args[@]}"
uv run python -m paper.generate_training \
  --run resnet18/run.json resnet18/cells resnet18/imagenet_train.yaml \
  --run resnet50/run.json resnet50/cells resnet50/imagenet_train.yaml
uv run python -m paper.generate_readme "${rgb_args[@]}"
```

Run them in this order: `generate_training` writes the training figure and summary that `generate_readme` reads.

| Script | Writes |
| --- | --- |
| `generate_results` | `paper/generated/`: metrics, recipe and result tables, coverage, versions, figure sources, and the per-seed CSV with intervals |
| `generate_training` | `paper/generated/` training figure, macros, and table; `docs/generated/training-results.{csv,json}` and `training-summary.md` |
| `generate_readme` | The generated section of the repository README, the PNG figures, and `docs/generated/results.json` |

Throughput ratios and verdicts use the exact intervals in [`intervals.py`](intervals.py): an order-statistic interval for one cell's median, and a Hodges–Lehmann interval from the exact Mann–Whitney distribution for a ratio between two paths.
