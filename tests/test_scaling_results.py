from __future__ import annotations

import pytest

from paper import figures
from paper.generate_scaling import HEAVY, Scaling, hours
from paper.generate_training import Row


def _row(path: str, rate: float, limit: float) -> Row:
    return Row(
        model="resnet18",
        batch_size=256,
        recipe_id=HEAVY,
        implementation=path,
        seeds=5,
        images_per_second_median=rate,
        images_per_second_low=rate,
        images_per_second_high=rate,
        interval_confidence=0.9375,
        ceiling_median=limit,
        of_ceiling_median=rate / limit,
        of_ceiling_low=rate / limit,
        of_ceiling_high=rate / limit,
        loader_wait_fraction_median=0.0,
        gpu_peak_mib_median=5_000,
        gpu_steady_peak_mib_median=5_000,
    )


def test_cost_and_rate_per_vcpu_follow_from_the_measured_rate() -> None:
    key = ("a2-highgpu-1g", "resnet18", "albumentationsx_cpu", HEAVY)
    scaling = Scaling((), (), {key: _row("albumentationsx_cpu", 1_200, 7_200)}, {})

    assert hours(1_000_000 / 36) == pytest.approx(1)
    assert scaling.per_vcpu("albumentationsx_cpu", HEAVY) == pytest.approx(100)
    assert scaling.cost("a2-highgpu-1g", "albumentationsx_cpu") == pytest.approx(3.67 * 100_000_000 / 1_200 / 3_600)


def test_hour_figure_rejects_a_path_faster_than_the_model() -> None:
    panel = figures.HourPanel(title="ResNet-18", limit=16.2, hours={"dali_gpu": 16.0})

    with pytest.raises(ValueError, match="faster than the model"):
        figures.training_hours([("", [panel])], panel_width=6)
