"""Run explicitly on a CUDA host with the volume dependencies installed."""

import numpy as np
import pytest
import torch
from nvidia.dali import Pipeline, fn, types

from augbench.adapters.volume import volume_operators

SHAPE = (24, 24, 24)
SIZE = (16, 16, 16)


def _cases() -> list[tuple[str, str]]:
    return [
        (impl, name) for impl in ("monai_gpu", "kornia_gpu", "dali_gpu") for name in volume_operators(impl, SHAPE, SIZE)
    ]


@pytest.mark.parametrize(("impl", "name"), _cases())
def test_cuda_volume(impl: str, name: str) -> None:
    op = volume_operators(impl, SHAPE, SIZE)[name]()
    sample = torch.rand((2, 1, *SHAPE), generator=torch.Generator().manual_seed(137))
    if impl == "dali_gpu":
        inputs = sample.movedim(1, -1).contiguous().numpy()
        with Pipeline(batch_size=2, num_threads=1, device_id=0, seed=137) as pipe:
            data = fn.external_source(source=lambda: inputs, layout="DHWC", dtype=types.FLOAT)
            pipe.set_outputs(op(data.gpu()))
        pipe.build()
        (batch,) = pipe.run()
        assert batch.layout() == "DHWC"
        output = torch.from_numpy(np.asarray(batch.as_cpu().as_array())).movedim(-1, 1)
    else:
        values = sample.cuda()
        output = op(values) if impl == "kornia_gpu" else torch.stack([op(x) for x in values])
        assert output.is_cuda
    expected = SHAPE
    if name in {"CenterCrop3D", "RandomCrop3D", "Resize3D"}:
        expected = SIZE
    elif name == "Pad3D":
        expected = (28, 28, 28)
    assert output.shape == (2, 1, *expected)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    if name == "CenterCrop3D":
        torch.testing.assert_close(output.cpu(), sample[:, :, 4:-4, 4:-4, 4:-4], atol=1e-5, rtol=0)
