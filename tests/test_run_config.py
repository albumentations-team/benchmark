from pathlib import Path

import pytest

from augbench.matrix import build_matrix
from augbench.recipes.load import load_recipe_catalog
from augbench.run_config import FamilyRunConfig, load_family_config, load_gcp_config, source_order

ROOT = Path(__file__).parents[1]


def test_rgb_config_defines_the_entire_runnable_contract() -> None:
    config = load_family_config(ROOT / "configs" / "families" / "rgb.yaml")

    assert config.family == "rgb"
    assert config.output.shape == (3, 224, 224)
    assert config.output.dtype == "float16"
    assert config.normalization == "gpu"
    assert config.output.device == "cuda"
    assert config.output.layout == "BCHW"
    assert config.dataset.item_count == 49_999
    assert config.dataset.selection == "first-sorted-non-cmyk"
    assert config.dataset.archive_member_prefix == "val/"
    assert config.dataset.archive_member_suffix == ".JPEG"
    assert config.execution.batch_size == 256
    assert config.execution.warmup_batches == 30
    assert config.execution.measured_batches == 165
    assert config.execution.seeds == (137, 138, 139, 140, 141)
    assert config.execution.num_workers == 15
    assert config.execution.prefetch_factor == 2
    assert config.execution.prewarm_dataset
    assert config.recipes == Path("catalog/recipes/rgb.yaml")
    assert config.implementations == (
        "albumentationsx_cpu",
        "pillow_cpu",
        "torchvision_cpu",
        "torchvision_gpu",
        "kornia_cpu",
        "kornia_gpu",
        "dali_gpu",
        "pillow_allsimd_cpu",
    )


def test_gcp_config_requires_standard_l4_hardware() -> None:
    config = load_gcp_config(ROOT / "configs" / "cloud" / "gcp-l4.yaml")

    assert config.project == "albumentations"
    assert config.zones == "all"
    assert config.machine_type == "g2-standard-16"
    assert config.accelerator == "nvidia-l4"
    assert config.provisioning_model == "STANDARD"


def test_each_seed_has_a_stable_random_access_order() -> None:
    first = source_order(item_count=10_000, required_items=8448, seed=137)
    second = source_order(item_count=10_000, required_items=8448, seed=137)

    assert first == second
    assert len(first) == 8448
    assert len(set(first)) == len(first)
    assert first != tuple(range(8448))
    assert first != source_order(item_count=10_000, required_items=8448, seed=138)


def test_config_rejects_a_measurement_window_larger_than_the_dataset() -> None:
    with pytest.raises(ValueError, match="dataset"):
        source_order(item_count=32, required_items=33, seed=137)


@pytest.mark.parametrize(
    ("model", "batch_size"), [("resnet18", 256), ("resnet34", 256), ("resnet50", 256), ("resnet101", 256)]
)
def test_a100_training_config_selects_three_paths_on_two_recipes(model: str, batch_size: int) -> None:
    config = load_family_config(ROOT / "configs" / "families" / f"train-{model}-a100.yaml")
    assert config.training is not None
    assert (config.training.model, config.execution.batch_size) == (model, batch_size)
    cloud = load_gcp_config(ROOT / config.cloud)
    cells = build_matrix(run_id="0" * 64, config=config, recipes=load_recipe_catalog(ROOT / config.recipes))

    assert (cloud.machine_type, cloud.accelerator) == ("a2-highgpu-1g", "nvidia-tesla-a100")
    assert len(cells) == 3 * 2 * len(config.execution.seeds)


def test_l4_12vcpu_config_matches_a100_workload_on_the_l4_card() -> None:
    l4 = load_family_config(ROOT / "configs" / "families" / "train-resnet18-l4-12vcpu.yaml")
    a100 = load_family_config(ROOT / "configs" / "families" / "train-resnet18-a100.yaml")
    cloud = load_gcp_config(ROOT / l4.cloud)

    assert (cloud.machine_type, cloud.accelerator) == ("g2-standard-12", "nvidia-l4")
    assert l4.model_dump(exclude={"cloud"}) == a100.model_dump(exclude={"cloud"})


def test_a100_pillow_allsimd_config_matches_the_a100_workload() -> None:
    a100 = load_family_config(ROOT / "configs" / "families" / "train-resnet18-a100.yaml")
    pillow = load_family_config(ROOT / "configs" / "families" / "train-resnet18-a100-pillow-allsimd.yaml")
    cells = build_matrix(run_id="0" * 64, config=pillow, recipes=load_recipe_catalog(ROOT / pillow.recipes))

    paths = {"implementations", "measurements"}
    assert pillow.model_dump(exclude=paths) == a100.model_dump(exclude=paths)
    assert {cell.implementation for cell in cells} == {"pillow_allsimd_cpu"}
    assert len(cells) == 2 * len(pillow.execution.seeds)


def test_dali_crop_control_differs_only_in_full_decode_and_uses_rgb_settings() -> None:
    rgb = load_family_config(ROOT / "configs" / "families" / "rgb.yaml")
    control = load_family_config(ROOT / "configs" / "families" / "rgb-dali-crop-control.yaml")
    recipes = {recipe.recipe_id: recipe for recipe in load_recipe_catalog(ROOT / control.recipes).recipes}
    published = next(r for r in load_recipe_catalog(ROOT / rgb.recipes).recipes if r.recipe_id == "RandomCrop224")
    roi, full = recipes["RandomCrop224"], recipes["RandomCrop224FullDecode"]

    changed = {"recipes", "implementations"}
    assert control.model_dump(exclude=changed) == rgb.model_dump(exclude=changed)
    assert roi.stages == published.stages
    assert full.stages[0].parameters == {**roi.stages[0].parameters, "full_decode": True}
    assert full.stages[1:] == roi.stages[1:]


@pytest.mark.parametrize(
    "name",
    [
        "rgb",
        "train-resnet18",
        "train-resnet50",
        "train-resnet18-l4-12vcpu",
        "train-resnet18-a100",
        "train-resnet34-a100",
        "train-resnet50-a100",
        "train-resnet101-a100",
    ],
)
def test_torchvision_cpu_config_replaces_every_torchvision_cpu_cell(name: str) -> None:
    published = load_family_config(ROOT / "configs" / "families" / f"{name}.yaml")
    replacement = load_family_config(ROOT / "configs" / "families" / f"{name}-torchvision-cpu.yaml")
    recipes = load_recipe_catalog(ROOT / published.recipes)

    def cells(config: FamilyRunConfig) -> set[tuple[str, int]]:
        matrix = build_matrix(run_id="0" * 64, config=config, recipes=recipes)
        return {(cell.recipe_id, cell.seed) for cell in matrix if cell.implementation == "torchvision_cpu"}

    paths = {"implementations", "measurements"}
    assert replacement.model_dump(exclude=paths) == published.model_dump(exclude=paths)
    assert replacement.implementations == ("torchvision_cpu",)
    assert cells(replacement) == cells(published)
