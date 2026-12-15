"""DataLoader workers must accept the adapters' local transform functions."""

import pytest

from augbench.execution.pipeline import RecipeDataset, TorchDataLoaderConfig, TorchDataLoaderSource


class _IdentityAdapter:
    def load_source(self, item: int) -> int:
        return item


class _Runtime:
    def __init__(self, sample_transform: object) -> None:
        self.sample_transform = sample_transform


def test_workers_run_a_local_transform_function() -> None:
    pytest.importorskip("torch")
    offset = 10

    def add_offset(sample: int) -> int:
        return sample + offset

    loader = TorchDataLoaderSource(
        dataset=RecipeDataset(items=(1, 2), adapter=_IdentityAdapter(), runtime=_Runtime(add_offset)),
        config=TorchDataLoaderConfig(
            batch_size=2,
            num_workers=1,
            prefetch_factor=1,
            persistent_workers=False,
            pin_memory=False,
            seed=0,
        ),
    )
    loader.open()
    try:
        assert loader.next_batch().tolist() == [11, 12]
    finally:
        loader.close()
