"""Integration checks for the separate volume environment."""

import pytest
import torch

from augbench.adapters.volume import volume_operators

SHAPE = (20, 24, 28)
SIZE = (12, 16, 20)
CPU = ("albumentationsx_cpu", "monai_cpu", "torchio_cpu", "batchgeneratorsv2_cpu", "kornia_cpu")
CUBIC = {"TransposeAxes3D", "CubicSymmetry", "RandomRotate90_3D", "RandomResizedCrop3D"}


def _cases() -> list[tuple[str, str]]:
    return [(impl, name) for impl in CPU for name in volume_operators(impl, SHAPE, SIZE)]


@pytest.mark.parametrize(("impl", "name"), _cases())
def test_native_volume(impl: str, name: str) -> None:
    shape = (24, 24, 24) if name in CUBIC else SHAPE
    size = (16, 16, 16) if name in CUBIC else SIZE
    if name == "PadIfNeeded3D":
        size = (24, 28, 32)
    sample = torch.rand((1, *shape), generator=torch.Generator().manual_seed(137))
    source = sample.clone()
    operator = volume_operators(impl, shape, size)[name]()
    output = operator(sample.unsqueeze(0))[0] if impl == "kornia_cpu" else operator(sample)
    expected: tuple[int, ...] = shape
    if name in {"CenterCrop3D", "RandomCrop3D", "Resize3D", "RandomResizedCrop3D", "PadIfNeeded3D"}:
        expected = size
    elif name == "Pad3D":
        expected = tuple(n + 4 for n in shape)
    assert output.shape == (1, *expected)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    if name == "CenterCrop3D":
        torch.testing.assert_close(output, source[:, 4:-4, 4:-4, 4:-4], atol=1e-5, rtol=0)
    elif name in {"Pad3D", "PadIfNeeded3D"}:
        torch.testing.assert_close(output[:, 2:-2, 2:-2, 2:-2], source)
    elif name == "Flip3D":
        assert torch.equal(output, source) or torch.equal(output, source.flip(1))
    elif name in {"PatchSwap3D", "CoarseShuffle3D", "GridShuffle3D", "CubicSymmetry", "TransposeAxes3D"}:
        assert torch.equal(output.flatten().sort().values, source.flatten().sort().values)
    elif name == "GaussianBlur3D":
        impulse = torch.zeros_like(source)
        impulse[0, 10, 12, 14] = 1
        blurred = operator(impulse)
        assert blurred[0, 9, 12, 14] > 0
        assert blurred[0, 11, 12, 14] > 0
