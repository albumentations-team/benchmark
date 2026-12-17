# Preprint and report generators

[*From JPEG to Training Step*](main.tex) is version 3 of [arXiv:2609.06635](https://arxiv.org/abs/2609.06635). It reports the input-pipeline benchmark for eight paths and the training-step benchmark for ResNet-18 and ResNet-50. Every number in it comes from the generated files in [`generated/`](generated/), which three scripts build from the stored cells.

## Build the PDF

With a LaTeX distribution, `latexmk`, and PGFPlots installed:

```bash
cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The output is `paper/build/main.pdf`. The generated inputs are checked in, so the PDF builds without access to the cells.

## Regenerate the results

The report combines four immutable runs. All four are under `gs://imagenet_validation/augmentation-benchmark/runs/<run_id>/`, each with a `run.json` manifest and a `cells/` directory. A run's source archive is `code/<code_archive_sha256>/source.tar.gz` under the same root; the recipe catalog and package lock below come from it (or from the listed Git revision).

| Run | Run ID | Source revision |
| --- | --- | --- |
| Input pipeline, all eight paths | `7550787c334603d79e6d0210a761a92b0251cbfa24b25efdc99fe863af4bd363` | `8bc9a2f` |
| Input pipeline, AlbumentationsX 2.7.6 replaces the AlbumentationsX cells | `f6d2996e6bfae6c0ae5602a40fb63bbe3c53e49f77960fe26f087286d1bab92d` | `60830eb` |
| Training step, ResNet-18 | `eab67a74bba315e5190bd139b4801219549cf6e96afa7074ed584ca065740748` | `3d8cd5f` |
| Training step, ResNet-50 | `feee92205cd592989c13659307f24f13961f986d14bf6b7426d75b93583ef2d7` | `3d8cd5f` |

Put each run in its own directory: `run.json`, `cells/`, and the run's recipe catalog (`catalog/recipes/rgb.yaml` or `imagenet_train.yaml` at the source revision). The AlbumentationsX run needs the RGB package locks of both input-pipeline runs, `environments/rgb/lock.txt` at `8bc9a2f` and at `60830eb`; the generator accepts them only if AlbumentationsX and Albucore are the sole differences. Then, from the repository root:

```bash
rgb_args=(--run rgb/run.json --cells rgb/cells --recipes rgb/rgb.yaml
  --ax-run rgb-ax/run.json rgb-ax/cells rgb-ax/rgb.yaml rgb/rgb.lock rgb-ax/rgb.lock)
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
