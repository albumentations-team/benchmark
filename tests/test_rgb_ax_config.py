from pathlib import Path

from augbench.matrix import build_matrix
from augbench.recipes import load_recipe_catalog
from augbench.run_config import load_family_config

ROOT = Path(__file__).resolve().parents[1]
AX = "albumentationsx_cpu"


def test_ax_replacement_config_matches_the_rgb_workload_and_selects_every_ax_recipe() -> None:
    full = load_family_config(ROOT / "configs/families/rgb.yaml")
    replacement = load_family_config(ROOT / "configs/families/rgb-ax.yaml")
    catalog = load_recipe_catalog(ROOT / replacement.recipes)

    assert replacement.model_copy(update={"measurements": None}) == full
    cells = build_matrix(run_id="a" * 64, config=replacement, recipes=catalog)
    expected = [recipe.recipe_id for recipe in catalog.recipes if AX in recipe.supported_implementations]
    assert {cell.implementation for cell in cells} == {AX}
    assert {cell.recipe_id for cell in cells} == set(expected)
    assert len(cells) == len(expected) * len(full.execution.seeds)
