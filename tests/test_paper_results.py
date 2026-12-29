import csv
import hashlib
from argparse import Namespace
from pathlib import Path

import pytest
from PIL import Image

from augbench.recipes.load import load_recipe_catalog
from augbench.result_store import encode_result
from augbench.run_config import load_family_config
from augbench.run_records import (
    CellKey,
    GpuMemory,
    OutputObservation,
    ResultRecord,
    RunInputs,
    RunRecord,
    Throughput,
    build_run_record,
)
from paper import generate_readme as readme
from paper import generate_results as paper


@pytest.fixture
def selected_run() -> RunRecord:
    config = load_family_config(Path(__file__).parents[1] / "configs/families/rgb.yaml")
    config = config.model_copy(update={"execution": config.execution.model_copy(update={"seeds": (137, 138, 139)})})
    return build_run_record(
        family_config=config.model_dump(mode="json"),
        inputs=RunInputs(
            git_commit="a" * 40,
            code_archive_sha256="b" * 64,
            dataset_archive_sha256=config.dataset.archive_sha256,
            recipe_catalog_sha256="c" * 64,
            environment_lock_sha256={"rgb": "d" * 64},
        ),
        hardware={"machine_type": "g2-standard-16", "accelerator": "nvidia-l4"},
    )


@pytest.fixture
def paper_data(selected_run: RunRecord) -> paper._PaperData:
    catalog = load_recipe_catalog(Path(__file__).parents[1] / "catalog/recipes/rgb.yaml")
    recipes = (*catalog.recipes[:2], next(recipe for recipe in catalog.recipes if recipe.augmentation_id == "Shear"))
    observations = {
        paper.AX: ((100, 100, 100), (200, 200, 200), (1000, 1000, 1000)),
        "kornia_cpu": ((90, 100, 110), (95, 100, 105), (300, 300, 300)),
        "kornia_gpu": ((190, 200, 210), (1, 99, 99999), (300, 300, 300)),
    }
    memories = {
        paper.AX: (1000, 2000, 3000),
        "kornia_cpu": (100, 5000, 2900),
        "kornia_gpu": (1200, 100, 100),
    }
    measured_items = (
        selected_run.family_config["execution"]["batch_size"]
        * selected_run.family_config["execution"]["measured_batches"]
    )
    records = []
    for implementation, _ in (*paper.IMPLEMENTATIONS, paper.PILLOW_ALLSIMD):
        for index, recipe in enumerate(recipes):
            speeds = observations.get(implementation, ((100, 100, 100),) * 3)[index]
            memory = memories.get(implementation, (100, 100, 100))[index]
            for seed, speed in zip((137, 138, 139), speeds, strict=True):
                cell = CellKey(
                    run_id=paper.RUN_ID,
                    family="rgb",
                    implementation=implementation,
                    recipe_id=recipe.recipe_id,
                    seed=seed,
                )
                records.append(
                    ResultRecord(
                        run_id=paper.RUN_ID,
                        cell=cell,
                        status="ok",
                        throughput=Throughput(completed_items=measured_items, duration_seconds=measured_items / speed),
                        gpu_memory=GpuMemory(peak_mib=memory, poll_interval_ms=50, valid_samples=10),
                        output=OutputObservation(shape=(256, 3, 224, 224)),
                        runtime={"library_version": "test"},
                    )
                )
    return paper._prepare(list(reversed(records)), recipes)


def test_metrics_count_seed_verdicts_against_ax_and_report_neutral_medians(
    tmp_path: Path, paper_data: paper._PaperData, selected_run: RunRecord
) -> None:
    output = tmp_path / "metrics.tex"
    paper._write_metrics(output, paper_data, selected_run)

    metrics = output.read_text()
    assert r"\newcommand{\MedianRatioKorniaCPU}{0.50}" in metrics
    assert r"\newcommand{\FasterKorniaCPU}{0}" in metrics
    assert r"\newcommand{\TiedKorniaCPU}{1}" in metrics
    assert r"\newcommand{\SlowerKorniaCPU}{2}" in metrics
    assert r"\newcommand{\SharedKorniaCPU}{3}" in metrics
    assert r"\newcommand{\CommonSpeedAlbumentationsX}{200}" in metrics
    assert r"\newcommand{\SeedCount}{3}" in metrics
    assert r"\newcommand{\WarmupBatches}{30}" in metrics
    assert r"\newcommand{\MeasuredBatches}{165}" in metrics
    assert r"\newcommand{\DatasetFiles}{49,999}" in metrics


def test_common_mean_averages_recipe_ratios_with_equal_weight(paper_data: paper._PaperData) -> None:
    means = paper._mean_ratios(paper_data, [implementation for implementation, _ in paper.IMPLEMENTATIONS])

    assert means[paper.AX] == 1
    assert means["kornia_cpu"] == pytest.approx(0.60)
    assert means["kornia_gpu"] == pytest.approx(0.9316666667)


def test_mean_uses_the_same_supported_recipes_for_cpu_and_gpu(paper_data: paper._PaperData) -> None:
    paper_data.speed.pop(("kornia_cpu", paper_data.recipes[2].recipe_id))

    means = paper._mean_ratios(paper_data, [paper.AX, "kornia_cpu", "kornia_gpu"])

    assert means == pytest.approx({paper.AX: 1, "kornia_cpu": 0.75, "kornia_gpu": 1.2475})


def test_csv_retains_seed_observations_and_intervals(
    tmp_path: Path,
    paper_data: paper._PaperData,
) -> None:
    output = tmp_path / "results.csv"
    paper._write_csv(output, paper_data)
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    second = next(row for row in rows if row["implementation"] == "kornia_gpu" and row["recipe_key"] == "R02")
    selected = next(row for row in rows if row["implementation"] == "kornia_cpu" and row["recipe_key"] == "R02")

    assert len(rows) == 24
    assert float(second["throughput_interval_low_images_s"]) == pytest.approx(1)
    assert second["ratio_to_ax_verdict"] == "indistinguishable"
    assert [float(second[f"throughput_images_s_{seed}"]) for seed in (137, 138, 139)] == pytest.approx([1, 99, 99999])
    assert float(second["throughput_median_images_s"]) == pytest.approx(99)
    assert float(selected["gpu_memory_median_mib"]) == 5000


_TRAINING = {
    "runs": [
        {
            "model": "resnet18",
            "batch_size": 256,
            "run_id": "f" * 64,
            "warmup_batches": 10,
            "measured_batches": 150,
            "ceiling_median": 1700.0,
        }
    ],
    "results": [
        {
            "model": "resnet18",
            "recipe_id": "RandomResizedCrop+HorizontalFlip",
            "implementation": implementation,
            "ceiling_median": 1700.0,
            "of_ceiling_median": share,
            "images_per_second_median": 1700.0 * share,
        }
        for implementation, share in (("albumentationsx_cpu", 0.99), ("kornia_gpu", 0.5), ("torchvision_gpu", 0.6))
    ],
}


_SCALING = {
    "tables": {"scaling-cost": {"title": "Cost", "header": ["Path", "L4"], "rows": [["DALI", "$20.4"]]}},
    "results": [
        {
            "model": "resnet18",
            "machine_type": "a2-highgpu-1g",
            "recipe_id": "RandomResizedCrop+HorizontalFlip+ColorJitter+Erasing",
            "implementation": implementation,
            "images_per_second_median": speed,
        }
        for implementation, speed in (("albumentationsx_cpu", 1800.0), ("dali_gpu", 4050.0))
    ],
}


def test_readme_updates_results_without_replacing_manual_text(
    paper_data: paper._PaperData,
    selected_run: RunRecord,
) -> None:
    template = "Cite this work.\n<!-- BEGIN GENERATED RESULTS -->\nstale\n<!-- END GENERATED RESULTS -->\nInstructions."
    before = readme.replace_results(template, readme.readme_results(paper_data, selected_run, _TRAINING, _SCALING))
    records = [
        record.model_copy(update={"throughput": Throughput(completed_items=8192, duration_seconds=8192 / 200)})
        if record.cell.implementation == "pillow_cpu"
        else record
        for group in paper_data.groups.values()
        for record in group
    ]
    changed = paper._prepare(records, paper_data.recipes)
    after = readme.replace_results(before, readme.readme_results(changed, selected_run, _TRAINING, _SCALING))

    assert "| Pillow | test | 100 |" in before
    assert "| Pillow | test | 200 |" in after
    assert "| Kornia CPU | 3 | 0 | 1 | 2 | 0.50 |" in after
    assert "| Kornia GPU | 50% (850) |" in after
    assert "(docs/generated/ax-pairs.png)" in after
    assert "AlbumentationsX keeps the step at 95% or more of that rate on every recipe." in after
    assert "the others reach 50% (Kornia GPU) and 60% (TorchVision GPU)." in after
    assert "against AlbumentationsX is 2.2\N{MULTIPLICATION SIGN} on ResNet-18." in after
    assert "| DALI | $20.4 |" in after
    assert after.startswith("Cite this work.\n")
    assert after.endswith("\nInstructions.")
    assert readme.replace_results(after, readme.readme_results(changed, selected_run, _TRAINING, _SCALING)) == after


def _write_observation(directory: Path, run: RunRecord, record: ResultRecord) -> None:
    cell = record.cell.model_copy(update={"run_id": run.run_id})
    updated = record.model_copy(update={"run_id": run.run_id, "cell": cell})
    (directory / f"{cell.cell_id}.json").write_bytes(encode_result(updated))


def test_full_report_rejects_measurement_selection(tmp_path: Path, selected_run: RunRecord) -> None:
    config = {**selected_run.family_config, "measurements": {"Resize224": [paper.AX]}}
    run = build_run_record(family_config=config, inputs=selected_run.inputs, hardware=selected_run.hardware)
    manifest = tmp_path / "run.json"
    manifest.write_text(run.model_dump_json())

    with pytest.raises(ValueError, match="complete RGB run"):
        paper.load_report(Namespace(run=manifest), tmp_path)


@pytest.mark.parametrize("change_torch", [False, True])
def test_torchvision_gpu_replacement_allows_only_addition_of_torchcodec(
    tmp_path: Path, selected_run: RunRecord, *, change_torch: bool
) -> None:
    old_lock = tmp_path / "rgb.lock"
    new_lock = tmp_path / "decoder.lock"
    old_lock.write_bytes(b"torch==2.15.0\ntorchvision==0.29.2\n")
    torch_version = "2.14.0" if change_torch else "2.15.0"
    new_lock.write_bytes(f"torch=={torch_version}\ntorchcodec==0.17.0\ntorchvision==0.29.2\n".encode())
    runs = [
        selected_run.model_copy(
            update={
                "inputs": selected_run.inputs.model_copy(
                    update={"environment_lock_sha256": {"rgb": hashlib.sha256(lock.read_bytes()).hexdigest()}}
                )
            }
        )
        for lock in (old_lock, new_lock)
    ]
    if change_torch:
        with pytest.raises(ValueError, match="sole change"):
            paper._torchcodec_lock_version(*runs, old_lock, new_lock)
    else:
        assert paper._torchcodec_lock_version(*runs, old_lock, new_lock) == "0.17.0"


_AX_LOCK = b"""albucore==0.3.16 \\
    --hash=sha256:aa
    # via
    #   -r environments/rgb/requirements.in
    #   albumentationsx
albumentationsx==2.7.5 \\
    --hash=sha256:bb
    # via -r environments/rgb/requirements.in
torch==2.15.0 \\
    --hash=sha256:cc
"""


def _lock_runs(tmp_path: Path, selected_run: RunRecord, new_lock: bytes) -> tuple[list[RunRecord], Path, Path]:
    old_path, new_path = tmp_path / "rgb.lock", tmp_path / "ax.lock"
    old_path.write_bytes(_AX_LOCK)
    new_path.write_bytes(new_lock)
    runs = [
        selected_run.model_copy(
            update={
                "inputs": selected_run.inputs.model_copy(
                    update={"environment_lock_sha256": {"rgb": hashlib.sha256(path.read_bytes()).hexdigest()}}
                )
            }
        )
        for path in (old_path, new_path)
    ]
    return runs, old_path, new_path


def test_ax_replacement_allows_only_albumentationsx_and_albucore_to_change(
    tmp_path: Path, selected_run: RunRecord
) -> None:
    newer = _AX_LOCK.replace(b"0.3.16", b"0.3.17").replace(b"2.7.5", b"2.7.6").replace(b"sha256:aa", b"sha256:dd")
    runs, old_path, new_path = _lock_runs(tmp_path, selected_run, newer)

    assert paper._ax_lock_version(*runs, old_path, new_path) == "2.7.6"


def test_ax_replacement_rejects_any_other_lock_change(tmp_path: Path, selected_run: RunRecord) -> None:
    newer = _AX_LOCK.replace(b"2.7.5", b"2.7.6").replace(b"torch==2.15.0", b"torch==2.14.0")
    runs, old_path, new_path = _lock_runs(tmp_path, selected_run, newer)

    with pytest.raises(ValueError, match="sole changes"):
        paper._ax_lock_version(*runs, old_path, new_path)


def test_published_export_flag_marks_the_published_run(paper_data: paper._PaperData, selected_run: RunRecord) -> None:
    published = selected_run.model_copy(update={"run_id": paper.RUN_ID})
    replacement = selected_run.model_copy(update={"run_id": paper.TORCHVISION_CPU_RUN_ID})

    assert readme.export_results(paper_data, published, (replacement,))["is_published_run"] is True
    assert readme.export_results(paper_data, published)["is_published_run"] is False
    assert readme.export_results(paper_data, selected_run, (replacement,))["is_published_run"] is False


def test_selected_run_rejects_missing_foreign_or_tampered_results(
    tmp_path: Path,
    paper_data: paper._PaperData,
    selected_run: RunRecord,
) -> None:
    catalog = load_recipe_catalog(Path(__file__).parents[1] / "catalog/recipes/rgb.yaml")
    catalog = catalog.model_copy(update={"recipes": paper_data.recipes})
    records = [
        record.model_copy(
            update={
                "run_id": selected_run.run_id,
                "cell": record.cell.model_copy(update={"run_id": selected_run.run_id}),
            },
        )
        for group in paper_data.groups.values()
        for record in group
    ]
    for record in records:
        (tmp_path / f"{record.cell_id}.json").write_bytes(encode_result(record))
    loaded = paper.load_run_results(tmp_path, selected_run, catalog)
    assert {record.cell_id: record for record in loaded} == {record.cell_id: record for record in records}

    missing = tmp_path / f"{records[0].cell_id}.json"
    missing.unlink()
    with pytest.raises(ValueError, match="complete selected run matrix"):
        paper.load_run_results(tmp_path, selected_run, catalog)

    missing.write_bytes(encode_result(records[0]))
    foreign = next(iter(paper_data.groups.values()))[0]
    (tmp_path / f"{foreign.cell_id}.json").write_bytes(encode_result(foreign))
    with pytest.raises(ValueError, match="complete selected run matrix"):
        paper.load_run_results(tmp_path, selected_run, catalog)

    tampered = selected_run.model_copy(update={"hardware": {"machine_type": "different"}})
    with pytest.raises(ValueError, match="immutable identity"):
        paper.load_run_results(tmp_path, tampered, catalog)


def test_machine_export_uses_selected_run_and_the_readme_aggregates(
    paper_data: paper._PaperData,
    selected_run: RunRecord,
) -> None:
    records = [
        record.model_copy(
            update={
                "run_id": selected_run.run_id,
                "cell": record.cell.model_copy(update={"run_id": selected_run.run_id}),
            },
        )
        for group in paper_data.groups.values()
        for record in group
    ]
    data = paper._prepare(records, paper_data.recipes)
    result = readme.export_results(data, selected_run)

    assert result["run"]["run_id"] == selected_run.run_id
    assert result["is_published_run"] is False
    assert result["measurement_count"] == 72
    assert result["gpu_memory_poll_ms"] == 50
    second = result["recipes"][1]["results"]["kornia_gpu"]
    assert {key: second["throughput"][key] for key in ("median", "min", "max")} == pytest.approx(
        {"median": 99, "min": 1, "max": 99999}
    )
    assert second["throughput"]["interval"] == pytest.approx({"low": 1, "high": 99999, "confidence": 0.75})
    assert second["ratio_to_ax"]["verdict"] == "indistinguishable"
    assert "ratio_to_ax" not in result["recipes"][1]["results"][paper.AX]
    assert {entry["id"] for entry in result["ax_verdicts"]} == {
        implementation for implementation, _ in data.implementations if implementation != paper.AX
    }
    assert second["gpu_memory"] == {"median": 100, "min": 100, "max": 100}
    assert [observation["seed"] for observation in second["observations"]] == [137, 138, 139]
    assert second["observations"][0]["cell_id"] == data.groups[("kornia_gpu", data.recipes[1].recipe_id)][0].cell_id
    common = result["summaries"][0]
    means = {path["id"]: path["mean_relative_throughput"] for path in common["paths"]}
    assert means == paper._mean_ratios(data, [implementation for implementation, _ in data.implementations])
    assert len(common["recipe_ids"]) == 3
    pillow = next(summary for summary in result["summaries"] if summary["id"] == "pillow")
    assert [path["id"] for path in pillow["paths"]] == [paper.AX, "pillow_cpu", "pillow_allsimd_cpu"]
    assert {library["label"] for library in result["libraries"]} >= {"Pillow CPU", "Pillow-AllSIMD CPU (fast)"}


def test_figure_export_records_exact_generated_image_bytes_and_dimensions(tmp_path: Path) -> None:
    path = tmp_path / "common-summary.png"
    captions = {"common-summary": "Throughput and peak GPU memory"}
    Image.new("RGB", (120, 80), "white").save(path)

    figures = readme.export_figures(tmp_path, captions)

    assert figures == {
        "common-summary": {
            "caption": captions["common-summary"],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "width": 120,
            "height": 80,
        }
    }
    Image.new("RGB", (120, 80), "black").save(path)
    assert readme.export_figures(tmp_path, captions)["common-summary"]["sha256"] != figures["common-summary"]["sha256"]


def _replacement(
    tmp_path: Path, paper_data: paper._PaperData, primary: RunRecord, inputs: dict[str, object]
) -> list[Path]:
    """Write a TorchVision CPU run that measures the fixture's recipes at a new speed."""
    config = {
        **primary.family_config,
        "implementations": [paper.TORCHVISION_CPU],
        "measurements": {recipe.recipe_id: [paper.TORCHVISION_CPU] for recipe in paper_data.recipes},
    }
    run = build_run_record(
        family_config=config, inputs=primary.inputs.model_copy(update=inputs), hardware=primary.hardware
    )
    cells = tmp_path / "cells"
    cells.mkdir()
    for recipe in paper_data.recipes:
        for record in paper_data.groups[paper.TORCHVISION_CPU, recipe.recipe_id]:
            measured = record.model_copy(
                update={
                    "run_id": run.run_id,
                    "cell": record.cell.model_copy(update={"run_id": run.run_id}),
                    "gpu_memory": record.gpu_memory.model_copy(update={"peak_mib": 777.0}),
                    "runtime": {"jpeg_decoder_version": "1.0.0"},
                }
            )
            (cells / f"{measured.cell_id}.json").write_bytes(encode_result(measured))
    manifest = tmp_path / "run.json"
    manifest.write_text(run.model_dump_json())
    return [manifest, cells, Path(__file__).parents[1] / "catalog/recipes/rgb.yaml"]


def test_torchcodec_run_replaces_only_the_torchvision_cpu_cells(
    tmp_path: Path, paper_data: paper._PaperData, selected_run: RunRecord
) -> None:
    records = [record for group in paper_data.groups.values() for record in group]
    catalog = Path(__file__).parents[1] / "catalog/recipes/rgb.yaml"
    checksum = {"recipe_catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest()}
    selected_run = selected_run.model_copy(update={"inputs": selected_run.inputs.model_copy(update=checksum)})
    inputs = _replacement(tmp_path, paper_data, selected_run, {})

    _, merged = paper.replace_torchvision_cpu(records, selected_run, inputs)

    assert len(merged) == len(records)
    assert {r.cell.implementation for r in merged if r.gpu_memory.peak_mib == 777} == {paper.TORCHVISION_CPU}
    assert sum(r.gpu_memory.peak_mib == 777 for r in merged) == 3 * len(paper_data.recipes)


def test_torchcodec_run_on_another_lock_is_rejected(
    tmp_path: Path, paper_data: paper._PaperData, selected_run: RunRecord
) -> None:
    inputs = _replacement(tmp_path, paper_data, selected_run, {"environment_lock_sha256": {"rgb": "f" * 64}})

    with pytest.raises(ValueError, match="same workload, hardware, recipes, and locks"):
        paper.replace_torchvision_cpu([], selected_run, inputs)
