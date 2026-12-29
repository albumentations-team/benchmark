"""Execute one RGB production cell from disk to a model-ready CUDA batch."""

from __future__ import annotations

import gc
import random
import socket
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from augbench.adapters.registry import AdapterRegistry, default_adapter_registry
from augbench.adapters.sources import SourceRef
from augbench.dataset_access import reordered_items
from augbench.execution.pipeline import (
    ReadyGpuBatchConsumer,
    RecipeDataset,
    TorchDataLoaderConfig,
    TorchDataLoaderSource,
    canonicalize_model_batch,
    materialize,
    output_validation,
)
from augbench.measurement_window import MeasurementWindow, measure_window
from augbench.nvml_memory import NvmlProcessMemoryMonitor
from augbench.recipe_contract import validate_rgb_recipes
from augbench.run_records import CellKey, OutputObservation, ResultRecord, TrainingObservation
from augbench.training.step import TrainSession

_OUTPUT_SHAPE_DIMENSIONS = 4
_CROP_CONTROL_NORMALIZED_MAE_LIMIT = 0.02

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from augbench.adapters.runtime import AugmentationAdapter, RecipeRuntime
    from augbench.recipes.models import RecipeCatalog, RecipeSpec
    from augbench.run_config import FamilyRunConfig

    class _PillowAllSimdCore(Protocol):
        simd_kernels: str

    class _PillowAllSimdImage(Protocol):
        core: _PillowAllSimdCore

        def get_fast(self) -> bool: ...


@dataclass(frozen=True)
class _TrainingRun:
    """The session that consumes ready batches and the list that collects loader waits."""

    session: TrainSession
    waits: list[float]


@dataclass(frozen=True)
class _DaliExecution:
    batch_size: int
    num_workers: int
    prefetch_factor: int | None
    seed: int
    height: int
    width: int
    jpeg_channels: int = 3


class _DaliAdapter(Protocol):
    def native_source(self, *, sources: Sequence[Any], recipe: RecipeSpec, execution: _DaliExecution) -> Any: ...


class CellExecutor:
    """Execute cells sequentially inside a benchmark worker process."""

    def __init__(
        self,
        *,
        config: FamilyRunConfig,
        recipes: RecipeCatalog,
        dataset_files: Sequence[Path],
        adapters: AdapterRegistry | None = None,
    ) -> None:
        if len(dataset_files) != config.dataset.item_count:
            raise ValueError("executor dataset does not match configured item count")
        validate_rgb_recipes(config, recipes)
        self._config = config
        self._recipes = recipes
        self._sources = tuple(SourceRef(path=path, channels=config.jpeg_channels) for path in dataset_files)
        self._adapters = adapters or default_adapter_registry()
        self._train_session: TrainSession | None = None

    def execute(self, cell: CellKey) -> ResultRecord:
        recipe = self._recipe(cell.recipe_id)
        if cell.implementation not in recipe.supported_implementations:
            raise ValueError(f"{cell.implementation} is not declared for {cell.recipe_id}")
        _seed_everything(cell.seed)
        adapter = self._adapters.load(cell.implementation)
        sources = self._sources_for_seed(cell.seed)
        _clear_device_state(cell.implementation)
        session = self._training_session()
        waits: list[float] = []
        training = None if session is None else _TrainingRun(session, waits)
        ceiling = 0.0
        monitor = NvmlProcessMemoryMonitor()
        monitor.start()
        try:
            # Constructing the recipe graph can allocate CUDA buffers.  It is
            # outside the throughput timer but intentionally inside the
            # process-wide memory window.
            runtime = adapter.build_recipe(recipe)
            if session is not None:
                ceiling = self._measure_ceiling(session, cell.seed)
                monitor.mark_steady()
                session.reset(cell.seed)
            if cell.implementation == "dali_gpu":
                throughput, output = self._execute_dali(adapter, recipe, sources, cell.seed, training)
            else:
                throughput, output = self._execute_dataloader(adapter, runtime, sources, cell.seed, training)
        finally:
            memory = monitor.stop()
        return ResultRecord(
            run_id=cell.run_id,
            cell=cell,
            status="ok",
            throughput=throughput,
            gpu_memory=memory,
            output=output,
            runtime=_runtime_metadata(adapter),
            training=None if session is None else _training_observation(session, ceiling, waits, monitor),
        )

    def preflight(self, cell: CellKey) -> None:
        """Exercise one real batch without producing a benchmark cell."""
        recipe = self._recipe(cell.recipe_id)
        if cell.implementation not in recipe.supported_implementations:
            raise ValueError(f"{cell.implementation} is not declared for {cell.recipe_id}")
        _seed_everything(cell.seed)
        adapter = self._adapters.load(cell.implementation)
        runtime = adapter.build_recipe(recipe)
        sources = self._sources_for_seed(cell.seed)
        _clear_device_state(cell.implementation)
        if cell.implementation == "dali_gpu":
            self._preflight_dali(adapter, recipe, sources, cell.seed)
        else:
            self._preflight_dataloader(adapter, runtime, sources, cell.seed)

    def compile_implementation(self, implementation: str) -> None:
        """Build every catalog recipe declared for one implementation."""
        adapter = self._adapters.load(implementation)
        for recipe in self._recipes.recipes:
            if implementation in recipe.supported_implementations:
                adapter.build_recipe(recipe)

    def _execute_dataloader(
        self,
        adapter: AugmentationAdapter,
        runtime: RecipeRuntime,
        sources: Sequence[Any],
        seed: int,
        training: _TrainingRun | None,
    ) -> tuple[Any, OutputObservation]:
        dataset = RecipeDataset(items=sources, adapter=adapter, runtime=runtime)
        loader = TorchDataLoaderSource(
            dataset=dataset,
            config=TorchDataLoaderConfig(
                batch_size=self._config.execution.batch_size,
                num_workers=self._config.execution.num_workers,
                prefetch_factor=self._config.execution.prefetch_factor,
                persistent_workers=self._config.execution.persistent_workers,
                pin_memory=True,
                seed=seed,
                host_batch_transform=runtime.host_batch_transform,
                collate_fn=list if runtime.batch_input_on_host else None,
            ),
        )
        consumer = ReadyGpuBatchConsumer(runtime=runtime, expected_channels=self._config.output.channels)

        def consume(batch: Any) -> int:
            return consumer(batch) if training is None else training.session.step(consumer.prepare(batch))

        loader.open()
        try:
            batch_count = self._config.execution.warmup_batches + self._config.execution.measured_batches
            throughput = measure_window(
                batches=(loader.next_batch() for _ in range(batch_count)),
                consume=consume,
                synchronize=consumer.synchronize,
                window=MeasurementWindow(
                    warmup_batches=self._config.execution.warmup_batches,
                    measured_batches=self._config.execution.measured_batches,
                    waits=None if training is None else training.waits,
                ),
                clock=time.perf_counter,
            )
            return throughput, self._output_observation(consumer.last_validation)
        finally:
            loader.close()

    def _preflight_dataloader(
        self,
        adapter: AugmentationAdapter,
        runtime: RecipeRuntime,
        sources: Sequence[Any],
        seed: int,
    ) -> None:
        dataset = RecipeDataset(items=sources, adapter=adapter, runtime=runtime)
        loader = TorchDataLoaderSource(
            dataset=dataset,
            config=TorchDataLoaderConfig(
                batch_size=self._config.execution.batch_size,
                num_workers=1,
                prefetch_factor=1,
                persistent_workers=False,
                pin_memory=True,
                seed=seed,
                host_batch_transform=runtime.host_batch_transform,
                collate_fn=list if runtime.batch_input_on_host else None,
            ),
        )
        consumer = ReadyGpuBatchConsumer(runtime=runtime, expected_channels=self._config.output.channels)
        session = self._training_session()
        loader.open()
        try:
            if session is None:
                consumer(loader.next_batch())
            else:
                ready = consumer.prepare(loader.next_batch())
                session.reset(seed)
                session.step(ready)
            consumer.synchronize()
            self._output_observation(consumer.last_validation)
        finally:
            loader.close()

    def _execute_dali(
        self,
        adapter: AugmentationAdapter,
        recipe: RecipeSpec,
        sources: Sequence[Any],
        seed: int,
        training: _TrainingRun | None,
    ) -> tuple[Any, OutputObservation]:
        native = cast("_DaliAdapter", adapter)
        source = native.native_source(
            sources=sources,
            recipe=recipe,
            execution=_DaliExecution(
                batch_size=self._config.execution.batch_size,
                num_workers=self._config.execution.num_workers,
                prefetch_factor=self._config.execution.prefetch_factor,
                seed=seed,
                height=self._config.output.height,
                width=self._config.output.width,
                jpeg_channels=self._config.jpeg_channels,
            ),
        )
        latest: dict[str, object] | None = None

        def consume(batch: tuple[Any, Any]) -> int:
            nonlocal latest
            ready = materialize(
                canonicalize_model_batch(batch[0], expected_channels=self._config.output.channels),
            )
            latest = output_validation(ready)
            return int(ready.shape[0]) if training is None else training.session.step(ready)

        source.open()
        try:
            batch_count = self._config.execution.warmup_batches + self._config.execution.measured_batches
            throughput = measure_window(
                batches=(source.next_batch() for _ in range(batch_count)),
                consume=consume,
                synchronize=_cuda_synchronize,
                window=MeasurementWindow(
                    warmup_batches=self._config.execution.warmup_batches,
                    measured_batches=self._config.execution.measured_batches,
                    waits=None if training is None else training.waits,
                ),
                clock=time.perf_counter,
            )
        finally:
            source.close()
        if latest is None:
            raise RuntimeError("DALI completed without a validated output batch")
        return throughput, self._output_observation(latest)

    def _preflight_dali(
        self,
        adapter: AugmentationAdapter,
        recipe: RecipeSpec,
        sources: Sequence[Any],
        seed: int,
    ) -> None:
        native = cast("_DaliAdapter", adapter)
        execution = _DaliExecution(
            batch_size=self._config.execution.batch_size,
            num_workers=self._config.execution.num_workers,
            prefetch_factor=self._config.execution.prefetch_factor,
            seed=seed,
            height=self._config.output.height,
            width=self._config.output.width,
            jpeg_channels=self._config.jpeg_channels,
        )

        def first_batch(spec: RecipeSpec) -> tuple[Any, Any]:
            source = native.native_source(sources=sources, recipe=spec, execution=execution)
            source.open()
            try:
                batch, labels = source.next_batch()
                ready = materialize(canonicalize_model_batch(batch, expected_channels=self._config.output.channels))
                self._output_observation(output_validation(ready))
                session = self._training_session()
                if session is not None:
                    session.reset(seed)
                    session.step(ready)
                _cuda_synchronize()
                return ready, labels
            finally:
                source.close()

        ready, labels = first_batch(recipe)
        if recipe.stages[0].parameters.get("full_decode"):
            ready, labels = ready.cpu(), labels.cpu()
            roi, roi_labels = first_batch(self._recipe("RandomCrop224"))
            difference = (ready.float() - roi.cpu().float()).abs()
            mae = difference.mean().item()
            if not labels.equal(roi_labels.cpu()) or not mae <= _CROP_CONTROL_NORMALIZED_MAE_LIMIT:
                raise RuntimeError(f"DALI crop paths disagree for seed {seed}: normalized MAE={mae}")
            print(  # noqa: T201 - captured in the bootstrap log.
                f"DALI crop parity: seed={seed} images={len(labels)} normalized_mae={mae:.8f} "
                f"max_error={difference.max().item():.8f} exact_fraction={(difference == 0).float().mean().item():.8f}"
            )

    def _training_session(self) -> TrainSession | None:
        training = self._config.training
        if training is None:
            return None
        if self._train_session is None:
            self._train_session = TrainSession(training, batch_size=self._config.execution.batch_size)
        return self._train_session

    def _measure_ceiling(self, session: TrainSession, seed: int) -> float:
        """Run the step alone on one resident batch before the loader opens; this also compiles the model."""
        import torch

        training = self._config.training
        if training is None:
            raise RuntimeError("the ceiling belongs to training cells")
        session.reset(seed)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        images = torch.randn(
            (self._config.execution.batch_size, *self._config.output.shape),
            generator=generator,
            device="cuda",
            dtype=torch.float16,
        )
        rate = session.ceiling(images, steps=training.ceiling_steps, warmup=training.ceiling_warmup_steps)
        del images
        return rate

    def _sources_for_seed(self, seed: int) -> tuple[Any, ...]:
        return reordered_items(
            self._sources,
            required_items=self._config.execution.required_items,
            seed=seed,
        )

    def _recipe(self, recipe_id: str) -> RecipeSpec:
        matches = [recipe for recipe in self._recipes.recipes if recipe.recipe_id == recipe_id]
        if len(matches) != 1:
            raise ValueError(f"recipe catalog has {len(matches)} entries for {recipe_id!r}")
        return matches[0]

    def _output_observation(self, validation: dict[str, object]) -> OutputObservation:
        output = _output_observation(validation)
        expected_shape = self._config.output.shape
        if output.shape[1:] != expected_shape:
            raise ValueError(f"RGB output shape {output.shape[1:]} does not match configured {expected_shape}")
        return output


def _training_observation(
    session: TrainSession, ceiling: float, waits: list[float], monitor: NvmlProcessMemoryMonitor
) -> TrainingObservation:
    if not session.loss_is_finite():
        raise RuntimeError("the training loss became non-finite during the measured window")
    return TrainingObservation(
        model=session.model_name,
        ceiling_images_per_second=ceiling,
        loader_wait_seconds=sum(waits),
        steady_peak_mib=monitor.steady_peak_mib,
        loss_finite=True,
    )


def _output_observation(validation: dict[str, object]) -> OutputObservation:
    shape = validation.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != _OUTPUT_SHAPE_DIMENSIONS
        or not all(isinstance(value, int) for value in shape)
    ):
        raise ValueError("adapter did not report a rank-four output shape")
    return OutputObservation(shape=tuple(shape))


def _runtime_metadata(adapter: AugmentationAdapter) -> dict[str, str]:
    import importlib.metadata

    package = adapter.implementation_id.rsplit("_", 1)[0]
    package_names = {
        "albumentationsx": "albumentationsx",
        "dali": "nvidia-dali-cuda130",
        "kornia": "kornia",
        "pillow": "pillow",
        "pillow_allsimd": "pillow-allsimd",
        "torchvision": "torchvision",
    }
    try:
        version = importlib.metadata.version(package_names.get(package, package))
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    try:
        import torch

        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    except ImportError, RuntimeError:
        device = "unknown"
    metadata = {
        "library_version": version,
        "cuda_device": device,
        "worker_scope": "implementation_seed",
        "worker_hostname": socket.gethostname(),
    }
    if package == "pillow_allsimd":
        fast, kernels = pillow_allsimd_runtime()
        metadata.update(simd_kernels=kernels, pillow_mode="fast" if fast else "exact")
    if adapter.implementation_id == "torchvision_gpu":
        metadata["jpeg_decoder_version"] = importlib.metadata.version("torchcodec")
    return metadata


def pillow_allsimd_runtime() -> tuple[bool, str]:
    from PIL import Image

    module = cast("_PillowAllSimdImage", Image)
    return module.get_fast(), module.core.simd_kernels


def _cuda_synchronize() -> None:
    import torch

    torch.cuda.synchronize()


def _clear_device_state(implementation: str) -> None:
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    if implementation == "dali_gpu":
        from nvidia.dali import backend

        backend.ReleaseUnusedMemory()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - third-party augmentation APIs consume NumPy's global RNG.
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
