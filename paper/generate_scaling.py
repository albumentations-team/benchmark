# ruff: noqa: INP001
"""Compare training on the L4 and the A100: hours, cost, and CPU cores per path.

Every input is one complete training run or its TorchVision CPU replacement. The generator pairs a replacement with
the run that has the same model and machine, then writes the paper's figures, tables, and macros plus a CSV, a JSON
export, and a Markdown summary.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from augbench.run_records import RunRecord
from paper import figures
from paper.generate_results import (
    AX,
    PILLOW_ALLSIMD,
    TORCHVISION_CPU,
    _command,
    _run_catalog,
    _tex,
    load_run_results,
)
from paper.generate_training import (
    Row,
    TrainingRun,
    _latex_row,
    load_training_run,
    model_name,
    recipe_label,
    summarize,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

IMAGES = 100_000_000
DALI = "dali_gpu"
ALLSIMD = PILLOW_ALLSIMD[0]
HEAVY = "RandomResizedCrop+HorizontalFlip+ColorJitter+Erasing"
COLOR_JITTER = "RandomResizedCrop+HorizontalFlip+ColorJitter"
RANDAUGMENT = "RandomResizedCrop+HorizontalFlip+RandAugment"
FULL_DECODE, CROP_WINDOW = "RandomCrop224FullDecode", "RandomCrop224"
_ORDER = (TORCHVISION_CPU, ALLSIMD, DALI, AX)


@dataclass(frozen=True)
class Machine:
    title: str
    command: str
    vcpus: int
    dollars_per_hour: float | None = None


# Google Cloud on-demand price of the whole VM in us-central1 on 29 December 2026:
# https://cloud.google.com/products/compute/pricing/accelerator-optimized?region=us-central1
MACHINES = {
    "g2-standard-16": Machine("L4, 16 vCPUs", "LFour", 16, 1.15),
    "g2-standard-12": Machine("L4, 12 vCPUs", "LFourTwelve", 12),
    "a2-highgpu-1g": Machine("A100, 12 vCPUs", "AHundred", 12, 3.67),
}
_L4, _L4_12, _A100 = MACHINES
_MODELS = {
    "resnet18": "Eighteen",
    "resnet34": "ThirtyFour",
    "resnet50": "Fifty",
    "resnet101": "OneHundredOne",
}


@dataclass(frozen=True)
class Scaling:
    runs: tuple[TrainingRun, ...]
    records: tuple[RunRecord, ...]
    rows: dict[tuple[str, str, str, str], Row]
    limits: dict[tuple[str, str], float]

    def row(self, machine: str, model: str, path: str, recipe: str = HEAVY) -> Row:
        return self.rows[machine, model, path, recipe]

    def hours(self, machine: str, model: str, path: str, recipe: str = HEAVY) -> float:
        return hours(self.row(machine, model, path, recipe).images_per_second_median)

    def cost(self, machine: str, path: str) -> float:
        price = MACHINES[machine].dollars_per_hour
        if price is None:
            raise ValueError(f"no price for {machine}")
        return price * self.hours(machine, "resnet18", path)

    def per_vcpu(self, path: str, recipe: str) -> float:
        """Images/s per vCPU of a path that the CPU limits: ResNet-18 on the A100."""
        return self.row(_A100, "resnet18", path, recipe).images_per_second_median / MACHINES[_A100].vcpus


def hours(images_per_second: float) -> float:
    return IMAGES / images_per_second / 3600


def _identity(run: RunRecord) -> tuple[str, str]:
    return run.hardware["machine_type"], run.family_config["training"]["model"]


def load(runs: Sequence[Sequence[Path]], replacements: Sequence[Sequence[Path]]) -> Scaling:
    by_identity = {_identity(RunRecord.model_validate_json(inputs[0].read_bytes())): inputs for inputs in replacements}
    if len(by_identity) != len(replacements):
        raise ValueError("two TorchVision CPU replacements measure the same model and machine")
    loaded = []
    records = []
    for manifest, cells, catalog in runs:
        record = RunRecord.model_validate_json(manifest.read_bytes())
        measures_torchvision = TORCHVISION_CPU in record.family_config["implementations"]
        replacement = by_identity.pop(_identity(record)) if measures_torchvision else None
        records.append(record)
        if replacement:
            records.append(RunRecord.model_validate_json(replacement[0].read_bytes()))
        loaded.append(load_training_run(manifest, cells, catalog, torchvision_cpu=replacement))
    if by_identity:
        raise ValueError(f"replacements without a run: {sorted(by_identity)}")
    rows: dict[tuple[str, str, str, str], Row] = {}
    ceilings: dict[tuple[str, str], list[float]] = {}
    for training in loaded:
        machine, model = _identity(training.run)
        for row in summarize(training):
            key = (machine, model, row.implementation, row.recipe_id)
            if key in rows:
                raise ValueError(f"two runs measure {key}")
            rows[key] = row
        ceilings.setdefault((machine, model), []).extend(
            record.training.ceiling_images_per_second
            for group in training.groups.values()
            for record in group
            if record.training is not None
        )
    return Scaling(tuple(loaded), tuple(records), rows, {key: median(values) for key, values in ceilings.items()})


def crop_control(manifest: Path, cells: Path, catalog: Path) -> dict[str, tuple[float, float]]:
    """Median images/s and peak MiB of DALI with a full decode and with a decode of the crop window only."""
    run = RunRecord.model_validate_json(manifest.read_bytes())
    records = load_run_results(cells, run, _run_catalog(run, catalog))
    return {
        recipe: (
            median(record.throughput.value for record in records if record.cell.recipe_id == recipe),
            median(record.gpu_memory.peak_mib for record in records if record.cell.recipe_id == recipe),
        )
        for recipe in (FULL_DECODE, CROP_WINDOW)
    }


def _time_saved(scaling: Scaling, model: str) -> list[float]:
    """How much less time AX needs than DALI for the same images on the L4 with 16 vCPUs, per recipe."""
    recipes = dict.fromkeys(key[3] for key in scaling.rows if key[:2] == (_L4, model))
    return [
        1
        - scaling.row(_L4, model, DALI, recipe).images_per_second_median
        / scaling.row(_L4, model, AX, recipe).images_per_second_median
        for recipe in recipes
    ]


def _cell_metrics(scaling: Scaling) -> dict[str, str]:
    values = {}
    for (machine, model), limit in scaling.limits.items():
        suffix = MACHINES[machine].command + _MODELS[model]
        values[f"Limit{suffix}"] = f"{limit:,.0f}"
        values[f"LimitHours{suffix}"] = f"{hours(limit):.1f}"
    for (machine, model, path, recipe), row in scaling.rows.items():
        if recipe not in {HEAVY, RANDAUGMENT}:
            continue
        kind = "" if recipe == HEAVY else "RandAugment"
        suffix = MACHINES[machine].command + _MODELS[model] + _command(path) + kind
        values[f"Rate{suffix}"] = f"{row.images_per_second_median:,.0f}"
        values[f"Hours{suffix}"] = f"{hours(row.images_per_second_median):.1f}"
        values[f"Share{suffix}"] = f"{100 * row.of_ceiling_median:.0f}"
        values[f"Memory{suffix}"] = f"{row.gpu_peak_mib_median:,.0f}"
    return values


def _dali_metrics(scaling: Scaling) -> dict[str, str]:
    """DALI against AX: speed on the A100, time and memory on the L4, and the time it adds to a training step."""
    values = {}
    for model, name in _MODELS.items():
        speed = {path: scaling.row(_A100, model, path).images_per_second_median for path in (DALI, AX)}
        values[f"DALIOverAX{name}"] = f"{speed[DALI] / speed[AX]:.1f}"
    for model in ("resnet18", "resnet50"):
        saved = _time_saved(scaling, model)
        values[f"AXTimeSavedLow{_MODELS[model]}"] = f"{100 * min(saved):.1f}"
        values[f"AXTimeSavedHigh{_MODELS[model]}"] = f"{100 * max(saved):.1f}"
    extra_gib = [
        (row.gpu_peak_mib_median - scaling.row(_L4, model, AX, recipe).gpu_peak_mib_median) / 1024
        for (machine, model, path, recipe), row in scaling.rows.items()
        if machine == _L4 and path == DALI
    ]
    values["DALIExtraMemoryLow"] = f"{min(extra_gib):.1f}"
    values["DALIExtraMemoryHigh"] = f"{max(extra_gib):.1f}"
    for model in ("resnet18", "resnet50"):
        row = scaling.row(_L4, model, DALI, COLOR_JITTER)
        extra = 1 / row.images_per_second_median - 1 / row.ceiling_median
        values[f"DALIExtraMs{_MODELS[model]}"] = f"{1000 * extra:.2f}"
    return values


def _resource_metrics(scaling: Scaling) -> dict[str, str]:
    """What the CPU cores and the price of the machine change."""
    slow, fast = (scaling.hours(machine, "resnet18", TORCHVISION_CPU) for machine in (_L4_12, _L4))
    saved_hours = fast - scaling.hours(_L4, "resnet18", DALI)
    values = {
        "TorchVisionTwelveSpeedLoss": f"{100 * (1 - fast / slow):.0f}",
        "DALIOverTorchVisionPercent": f"{100 * saved_hours / fast:.0f}",
    }
    for machine in (_L4, _A100):
        values[f"Price{MACHINES[machine].command}"] = f"{MACHINES[machine].dollars_per_hour:.2f}"
        for path in _ORDER:
            values[f"Cost{MACHINES[machine].command}{_command(path)}"] = f"{scaling.cost(machine, path):.1f}"
    for path in (AX, ALLSIMD, TORCHVISION_CPU):
        rate = scaling.per_vcpu(path, HEAVY)
        for machine, model in ((_L4, "resnet18"), (_A100, "resnet50")):
            needed = scaling.limits[machine, model] / rate
            values[f"Cores{MACHINES[machine].command}{_MODELS[model]}{_command(path)}"] = str(ceil(needed))
    values["PredictedLFourTorchVisionCPU"] = f"{scaling.per_vcpu(TORCHVISION_CPU, HEAVY) * MACHINES[_L4].vcpus:,.0f}"
    return values


def _crop_metrics(control: dict[str, tuple[float, float]]) -> dict[str, str]:
    (full_speed, full_memory), (crop_speed, crop_memory) = control[FULL_DECODE], control[CROP_WINDOW]
    return {
        "CropFullSpeed": f"{full_speed:,.0f}",
        "CropFullMemory": f"{full_memory:,.0f}",
        "CropWindowSpeed": f"{crop_speed:,.0f}",
        "CropWindowMemory": f"{crop_memory:,.0f}",
        "CropSpeedGain": f"{100 * (crop_speed / full_speed - 1):.0f}",
        "CropMemorySaved": f"{full_memory - crop_memory:,.0f}",
    }


def metrics(scaling: Scaling, control: dict[str, tuple[float, float]]) -> dict[str, str]:
    return _cell_metrics(scaling) | _dali_metrics(scaling) | _resource_metrics(scaling) | _crop_metrics(control)


def _hour_panel(scaling: Scaling, machine: str, model: str, paths: Sequence[str], recipe: str) -> figures.HourPanel:
    return figures.HourPanel(
        title=model_name(model),
        limit=hours(scaling.limits[machine, model]),
        hours={path: scaling.hours(machine, model, path, recipe) for path in paths},
    )


def write_figures(output: Path, scaling: Scaling) -> None:
    l4 = [
        _hour_panel(scaling, _L4, "resnet18", _ORDER, HEAVY),
        _hour_panel(scaling, _L4, "resnet50", _ORDER, HEAVY),
    ]
    (output / "fig-hours-l4.tex").write_text(figures.training_hours([("", l4)], panel_width=6.4))
    paths = (TORCHVISION_CPU, DALI, AX)
    a100 = [
        (title, [_hour_panel(scaling, _A100, model, paths, recipe) for model in _MODELS])
        for recipe, title in (
            (HEAVY, "Crop, flip, ColorJitter, and Erasing"),
            (RANDAUGMENT, "Crop, flip, and RandAugment"),
        )
    ]
    (output / "fig-hours-a100.tex").write_text(figures.training_hours(a100, panel_width=3.05))


def _tables(scaling: Scaling) -> dict[str, list[list[str]]]:
    def label(path: str) -> str:
        return figures.LABELS[path]

    return {
        "scaling-cores": [
            [label(path), *(f"{scaling.hours(machine, 'resnet18', path):.1f}" for machine in (_L4, _L4_12, _A100))]
            for path in (TORCHVISION_CPU, AX, DALI)
        ],
        "scaling-cost": [
            [label(path), *(f"${scaling.cost(machine, path):.1f}" for machine in (_L4, _A100))] for path in _ORDER
        ],
        "scaling-per-vcpu": [
            [label(path), *(f"{scaling.per_vcpu(path, recipe):.0f}" for recipe in (HEAVY, RANDAUGMENT))]
            for path in (AX, ALLSIMD, TORCHVISION_CPU)
        ],
    }


_TABLE_TITLES = {
    "scaling-cores": (
        "ResNet-18 with ColorJitter and Erasing, hours for 100 million images",
        ["Path", *(MACHINES[machine].title for machine in (_L4, _L4_12, _A100))],
    ),
    "scaling-cost": (
        "ResNet-18 with ColorJitter and Erasing, dollars for 100 million images",
        [
            "Path",
            *(f"{MACHINES[machine].title}, ${MACHINES[machine].dollars_per_hour:.2f}/h" for machine in (_L4, _A100)),
        ],
    ),
    "scaling-per-vcpu": (
        "Images/s per vCPU, measured where the CPU limits ResNet-18 on the A100",
        ["Path", "ColorJitter + Erasing", "RandAugment"],
    ),
}


def markdown_table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "| --- |" + " ---: |" * (len(header) - 1),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def markdown(scaling: Scaling) -> str:
    lines = [
        "# Training on a faster GPU and with fewer CPU cores",
        "",
        "Hours are the time of the training steps for 100 million images at the measured rate. *Limit* is the same",
        "model on one batch already in GPU memory, and *of limit* divides each cell's rate by the limit measured",
        "in the same process. Medians over five seeds. The A100 and the L4 with 12 vCPUs use batch 256.",
    ]
    for (machine, model), limit in scaling.limits.items():
        if machine == _L4:
            continue
        rows = [row for key, row in scaling.rows.items() if key[:2] == (machine, model)]
        lines += [
            "",
            f"## {MACHINES[machine].title}: {model_name(model)}",
            "",
            f"Limit {limit:,.0f} images/s, {hours(limit):.1f} h.",
            "",
            *markdown_table(
                ("Recipe", "Path", "Images/s", "Of limit", "Hours", "Peak VRAM (MiB)"),
                (
                    (
                        recipe_label(row.recipe_id),
                        figures.LABELS[row.implementation],
                        f"{row.images_per_second_median:,.0f}",
                        f"{100 * row.of_ceiling_median:.0f}%",
                        f"{hours(row.images_per_second_median):.1f}",
                        f"{row.gpu_peak_mib_median:,.0f}",
                    )
                    for row in sorted(rows, key=lambda row: (row.recipe_id, -row.images_per_second_median))
                ),
            ),
        ]
    for name, rows in _tables(scaling).items():
        title, header = _TABLE_TITLES[name]
        lines += ["", f"## {title}", "", *markdown_table(header, rows)]
    lines += [
        "",
        "Prices are Google Cloud on-demand rates for the whole VM in us-central1 on 29 December 2026.",
    ]
    return "\n".join(lines) + "\n"


def write_paper_outputs(output: Path, scaling: Scaling, control: dict[str, tuple[float, float]]) -> None:
    header = "% Generated by paper/generate_scaling.py. Do not edit by hand.\n"
    macros = (rf"\newcommand{{\{name}}}{{{value}}}" for name, value in metrics(scaling, control).items())
    (output / "scaling-metrics.tex").write_text(header + "\n".join(macros) + "\n")
    write_figures(output, scaling)
    for name, rows in _tables(scaling).items():
        lines = (" & ".join(_tex(cell).replace("$", r"\$") for cell in row) + r" \\" for row in rows)
        (output / f"{name}.tex").write_text(header + "\n".join(lines) + "\n")
    lines = []
    for machine, model in scaling.limits:
        if machine == _L4:
            continue
        lines.append(
            rf"\multicolumn{{6}}{{l}}{{\textbf{{{MACHINES[machine].title}, {model_name(model)}}}}} \\ \midrule"
        )
        rows = [row for key, row in scaling.rows.items() if key[:2] == (machine, model)]
        rows.sort(key=lambda row: (row.recipe_id, -row.images_per_second_median))
        lines.extend(_latex_row(row.recipe_id, row) for row in rows)
        lines.append(r"\midrule")
    runs = (
        rf"{MACHINES[record.hardware['machine_type']].title} & "
        rf"{model_name(record.family_config['training']['model'])} & "
        rf"{', '.join(figures.LABELS[path] for path in record.family_config['implementations'])} & "
        rf"\texttt{{{record.run_id[:12]}}} & \texttt{{{record.inputs.git_commit[:7]}}} \\"
        for record in scaling.records
    )
    (output / "scaling-runs.tex").write_text(header + "\n".join(runs) + "\n")
    (output / "scaling-results.tex").write_text(header + "\n".join(lines[:-1]) + "\n")


def write_exports(output: Path, scaling: Scaling) -> None:
    rows = [{"machine_type": key[0], **asdict(row)} for key, row in scaling.rows.items() if key[0] != _L4]
    with (output / "scaling-results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    export = {
        "runs": [
            {
                "run_id": record.run_id,
                "machine_type": record.hardware["machine_type"],
                "model": record.family_config["training"]["model"],
                "implementations": record.family_config["implementations"],
            }
            for record in scaling.records
        ],
        "tables": {
            name: {"title": _TABLE_TITLES[name][0], "header": _TABLE_TITLES[name][1], "rows": table}
            for name, table in _tables(scaling).items()
        },
        "results": rows,
    }
    (output / "scaling-results.json").write_text(json.dumps(export, indent=2) + "\n")
    (output / "scaling-summary.md").write_text(markdown(scaling))


def main() -> None:
    root = Path(__file__).parents[1]
    inputs = {"nargs": 3, "type": Path, "metavar": ("MANIFEST", "CELLS", "RECIPES")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="one complete training run", **inputs)
    parser.add_argument("--torchvision-cpu-run", action="append", default=[], help="TorchCodec replacement", **inputs)
    parser.add_argument("--crop-control", required=True, help="the DALI crop control run", **inputs)
    parser.add_argument("--output", type=Path, default=root / "docs/generated")
    parser.add_argument("--paper-output", type=Path, default=root / "paper/generated")
    args = parser.parse_args()
    scaling = load(args.run, args.torchvision_cpu_run)
    write_paper_outputs(args.paper_output, scaling, crop_control(*args.crop_control))
    write_exports(args.output, scaling)


if __name__ == "__main__":
    main()
