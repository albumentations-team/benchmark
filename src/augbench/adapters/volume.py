"""Native 3D operation inventory. Each factory builds a reusable operator outside the data loop."""

from collections.abc import Callable
from functools import partial
from math import pi
from typing import Any

import numpy as np

type Shape = tuple[int, int, int]
type Operators = dict[str, Callable[[], Any]]
ANGLE = pi / 12
SIGMA = (0.05, 0.05)


def albumentationsx(size: Shape) -> Operators:
    """AX uses DHW arrays and returns a Compose mapping with the volume target."""
    import albumentations as ax

    transforms = {
        "Flip3D": partial(ax.Flip3D, axes=(0,)),
        "RandomRotate90_3D": partial(ax.RandomRotate90_3D, axis_pair=(1, 2)),
        "CubicSymmetry": ax.CubicSymmetry,
        "GridShuffle3D": ax.GridShuffle3D,
        "RandomCrop3D": partial(ax.RandomCrop3D, size),
        "CenterCrop3D": partial(ax.CenterCrop3D, size),
        "Resize3D": partial(ax.Resize3D, size),
        "RandomResizedCrop3D": partial(ax.RandomResizedCrop3D, size),
        "Pad3D": partial(ax.Pad3D, padding=2),
        "PadIfNeeded3D": partial(ax.PadIfNeeded3D, min_zyx=size),
        "Affine3D": partial(ax.Affine3D, rotate_range=dict.fromkeys("xyz", (-15, 15))),
        "ElasticTransform3D": ax.ElasticTransform3D,
        "CoarseDropout3D": ax.CoarseDropout3D,
        "Anisotropy3D": partial(ax.Anisotropy3D, axes=(0,), downscale_factor_range=(2, 2)),
        "GhostingArtifact": ax.GhostingArtifact,
        "MotionArtifact": ax.MotionArtifact,
        "BiasField": ax.BiasField,
        "GibbsRinging": ax.GibbsRinging,
        "KSpaceSpikeNoise": ax.KSpaceSpikeNoise,
        "RicianNoise": partial(ax.RicianNoise, std_range=SIGMA),
        "GaussianBlur3D": partial(ax.GaussianBlur, volume_mode="3d", sigma_range=(1, 1)),
        "ShotNoise": ax.ShotNoise,
        "SaltAndPepper": ax.SaltAndPepper,
        "StochasticConvolution": ax.StochasticConvolution,
        "FilmGrain": ax.FilmGrain,
        "AdditiveNoise": partial(ax.AdditiveNoise, spatial_mode="per_pixel"),
        "MultiplicativeNoise": partial(ax.MultiplicativeNoise, elementwise=True),
        "GaussNoise": partial(ax.GaussNoise, std_range=SIGMA),
        "RandomGamma": ax.RandomGamma,
        "RandomBrightnessContrast": ax.RandomBrightnessContrast,
        "ShiftIntensity": partial(
            ax.RandomBrightnessContrast, brightness_by_max=True, brightness_range=(-0.1, 0.1), contrast_range=(0, 0)
        ),
        "ScaleIntensity": partial(ax.RandomBrightnessContrast, contrast_range=(0, 0)),
        "SimulateLowResolution3D": partial(ax.Anisotropy3D, num_axes_range=(3, 3), downscale_factor_range=(2, 2)),
    }

    def compose(op: Callable[..., Any]) -> Any:
        return ax.Compose([op(p=1)])

    return {name: partial(compose, op) for name, op in transforms.items()}


def torchio(size: Shape) -> Operators:
    """Use spatial indices in input order on unit grids."""
    import torchio as tio

    return {
        "Flip3D": partial(tio.RandomFlip, axes=0),
        "CenterCrop3D": partial(tio.CropOrPad, size),
        "Resize3D": partial(tio.Resize, size),
        "Pad3D": partial(tio.Pad, 2),
        "Affine3D": partial(tio.RandomAffine, scales=0, degrees=15, default_pad_value=0),
        "ElasticTransform3D": partial(tio.RandomElasticDeformation, max_displacement=1),
        "AffineElastic3D": partial(tio.RandomAffineElasticDeformation, elastic_kwargs={"max_displacement": 1}),
        "Anisotropy3D": partial(tio.RandomAnisotropy, axes=(0,), downsampling=(2, 2)),
        "GaussianBlur3D": partial(tio.RandomBlur, std=(1, 1)),
        "GaussNoise": partial(tio.RandomNoise, std=SIGMA),
        "RandomGamma": partial(tio.RandomGamma, log_gamma=(np.log(0.8), np.log(1.2))),
        "PatchSwap3D": partial(tio.RandomSwap, patch_size=4, num_iterations=2),
        "BiasField": tio.RandomBiasField,
        "MotionArtifact": tio.RandomMotion,
        "GhostingArtifact": partial(tio.RandomGhosting, axes=(2,), num_ghosts=(2, 4), intensity=(0.1, 0.5)),
        "KSpaceSpikeNoise": tio.RandomSpike,
    }


def kornia(size: Shape) -> Operators:
    """Kornia receives a BCDHW batch on its execution device."""
    import kornia.augmentation as ka

    return {
        "Flip3D": partial(ka.RandomDepthicalFlip3D, p=0.5),
        "CenterCrop3D": partial(ka.CenterCrop3D, size),
        "RandomCrop3D": partial(ka.RandomCrop3D, size),
        "Affine3D": partial(ka.RandomAffine3D, degrees=15, p=1),
        "Perspective3D": partial(ka.RandomPerspective3D, p=1),
        "MotionBlur3D": partial(ka.RandomMotionBlur3D, kernel_size=5, angle=30, direction=0, p=1),
        "Equalize3D": partial(ka.RandomEqualize3D, p=1),
    }


def monai(shape: Shape, size: Shape, device: str = "cpu") -> Operators:
    """MONAI maps one CDHW tensor at a time. Omit NumPy-only paths on CUDA."""
    import monai.transforms as mt
    import torch

    target = torch.device(device)
    angles = (ANGLE,) * 3
    grid = (4, 4, 4)
    ops: Operators = {
        "Flip3D": partial(mt.RandFlip, prob=0.5, spatial_axis=0),
        "RandomRotate90_3D": partial(mt.RandRotate90, prob=0.75, spatial_axes=(1, 2)),
        "CenterCrop3D": partial(mt.CenterSpatialCrop, size),
        "RandomCrop3D": partial(mt.RandSpatialCrop, size, random_size=False),
        "Resize3D": partial(mt.Resize, size, mode="trilinear", align_corners=False),
        "Pad3D": partial(mt.BorderPad, 2),
        "PadIfNeeded3D": partial(mt.SpatialPad, size),
        "Affine3D": partial(mt.RandAffine, prob=1, rotate_range=angles, padding_mode="zeros", device=target),
        "ElasticTransform3D": partial(mt.Rand3DElastic, (3, 4), (1, 2), prob=1, device=target),
        "AffineElastic3D": partial(mt.Rand3DElastic, (3, 4), (1, 2), rotate_range=angles, prob=1, device=target),
        "GridDistortion3D": partial(mt.RandGridDistortion, prob=1, device=target),
        "SmoothDeform3D": partial(mt.RandSmoothDeform, shape, grid, prob=1, device=target),
        "SmoothIntensity3D": partial(mt.RandSmoothFieldAdjustIntensity, shape, grid, prob=1, device=target),
        "SmoothGamma3D": partial(mt.RandSmoothFieldAdjustContrast, shape, grid, prob=1, device=target),
        "SimulateLowResolution3D": partial(mt.RandSimulateLowResolution, zoom_range=(0.5, 0.5), prob=1, device=target),
        "GaussianBlur3D": partial(mt.GaussianSmooth, sigma=1),
        "GaussianSharpen3D": partial(mt.RandGaussianSharpen, prob=1),
        "MedianBlur3D": partial(mt.MedianSmooth, radius=1),
        "GaussNoise": partial(mt.RandGaussianNoise, prob=1, std=0.05, sample_std=False),
        "RicianNoise": partial(mt.RandRicianNoise, prob=1, std=0.05, sample_std=False),
        "RandomGamma": partial(mt.RandAdjustContrast, prob=1, gamma=(0.8, 1.2)),
        "ShiftIntensity": partial(mt.RandShiftIntensity, offsets=0.1, prob=1),
        "StdShiftIntensity": partial(mt.RandStdShiftIntensity, factors=0.5, prob=1),
        "ScaleIntensity": partial(mt.RandScaleIntensity, factors=0.2, prob=1),
        "FixedMeanContrast": partial(mt.RandScaleIntensityFixedMean, factors=0.2, prob=1),
        "GibbsRinging": partial(mt.RandGibbsNoise, prob=1),
        "KSpaceSpikeNoise": partial(mt.RandKSpaceSpikeNoise, prob=1),
    }
    if target.type == "cpu":
        ops.update(
            {
                "BiasField": partial(mt.RandBiasField, prob=1),
                "CoarseDropout3D": partial(mt.RandCoarseDropout, holes=1, spatial_size=4, fill_value=0, prob=1),
                "CoarseShuffle3D": partial(mt.RandCoarseShuffle, holes=1, spatial_size=4, prob=1),
                "HistogramShift": partial(mt.RandHistogramShift, prob=1),
                "IntensityRemap": partial(mt.RandIntensityRemap, prob=1),
                "ClipPercentiles": partial(mt.ClipIntensityPercentiles, lower=1, upper=99),
            }
        )
    return ops


def batchgenerators(shape: Shape, size: Shape) -> Operators:
    """batchgeneratorsv2 transforms can mutate their input sample."""
    from batchgeneratorsv2.transforms.intensity.brightness import (
        BrightnessAdditiveTransform,
        MultiplicativeBrightnessTransform,
    )
    from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform
    from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
    from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
    from batchgeneratorsv2.transforms.intensity.inversion import InvertImageTransform
    from batchgeneratorsv2.transforms.intensity.random_clip import CutOffOutliersTransform
    from batchgeneratorsv2.transforms.local.brightness_gradient import BrightnessGradientAdditiveTransform
    from batchgeneratorsv2.transforms.local.local_contrast import LocalContrastTransform
    from batchgeneratorsv2.transforms.local.local_gamma import LocalGammaTransform
    from batchgeneratorsv2.transforms.local.local_smoothing import LocalSmoothingTransform
    from batchgeneratorsv2.transforms.noise.blank_rectangle import BlankRectangleTransform
    from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
    from batchgeneratorsv2.transforms.noise.median_filter import MedianFilterTransform
    from batchgeneratorsv2.transforms.noise.rician import RicianNoiseTransform
    from batchgeneratorsv2.transforms.noise.sharpen import SharpeningTransform
    from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
    from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
    from batchgeneratorsv2.transforms.spatial.rot90 import Rot90Transform
    from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
    from batchgeneratorsv2.transforms.spatial.transpose import TransposeAxesTransform

    spatial = partial(SpatialTransform, shape, 0, random_crop=False, rotation=(-ANGLE, ANGLE))
    return {
        "Flip3D": partial(MirrorTransform, (0,)),
        "RandomRotate90_3D": partial(Rot90Transform, 1, num_rot_per_combination=(0, 1, 2, 3), allowed_axes={1, 2}),
        "TransposeAxes3D": partial(TransposeAxesTransform, {0, 1, 2}),
        "CenterCrop3D": partial(SpatialTransform, size, 0, random_crop=False),
        "RandomCrop3D": partial(SpatialTransform, size, [s / 2 for s in size], random_crop=True),
        "Affine3D": partial(spatial, p_rotation=1),
        "ElasticTransform3D": partial(spatial, p_elastic_deform=1),
        "AffineElastic3D": partial(spatial, p_rotation=1, p_elastic_deform=1),
        "CoarseDropout3D": partial(BlankRectangleTransform, (4, 4, 4), 0, 1),
        "SimulateLowResolution3D": partial(
            SimulateLowResolutionTransform, (0.5, 0.5), synchronize_channels=True, synchronize_axes=True, ignore_axes=()
        ),
        "GaussianBlur3D": partial(GaussianBlurTransform, (1, 1)),
        "MedianBlur3D": partial(MedianFilterTransform, 3),
        "Sharpen3D": SharpeningTransform,
        "GaussNoise": partial(GaussianNoiseTransform, SIGMA),
        "RicianNoise": partial(RicianNoiseTransform, SIGMA),
        "RandomGamma": partial(
            GammaTransform, (0.8, 1.2), 0, synchronize_channels=True, p_per_channel=1, p_retain_stats=0
        ),
        "ShiftIntensity": partial(BrightnessAdditiveTransform, 0, 0.1),
        "ScaleIntensity": partial(MultiplicativeBrightnessTransform, (0.8, 1.2), synchronize_channels=True),
        "FixedMeanContrast": partial(ContrastTransform, (0.8, 1.2), preserve_range=False, synchronize_channels=True),
        "InvertAroundMean": partial(InvertImageTransform, 1),
        "ClipPercentiles": partial(CutOffOutliersTransform, 1, 99, p_retain_std=0),
        "LocalGamma3D": partial(LocalGammaTransform, 5, loc=(0, 1)),
        "LocalContrast3D": partial(LocalContrastTransform, 5, loc=(0, 1)),
        "LocalSmoothing3D": partial(LocalSmoothingTransform, 5, loc=(0, 1)),
        "BrightnessGradient3D": partial(BrightnessGradientAdditiveTransform, 5, loc=(0, 1)),
    }


def dali(shape: Shape, size: Shape) -> Operators:
    """Build GPU graph stages on DHWC DataNodes. Random nodes belong inside the pipeline."""
    from nvidia.dali import fn, types

    def crop(volume: Any) -> Any:
        return fn.crop(
            volume,
            crop=size,
            crop_pos_z=fn.random.uniform(range=(0.0, 1.0)),
            crop_pos_y=fn.random.uniform(range=(0.0, 1.0)),
            crop_pos_x=fn.random.uniform(range=(0.0, 1.0)),
        )

    def flip(volume: Any) -> Any:
        return fn.flip(volume, horizontal=0, vertical=0, depthwise=fn.random.coin_flip())

    def affine(volume: Any) -> Any:
        center = tuple(s / 2 for s in reversed(shape))
        matrix = fn.transforms.rotation(axis=(1, 0, 0), center=center, angle=fn.random.uniform(range=(-15.0, 15.0)))
        for axis in ((0, 1, 0), (0, 0, 1)):
            matrix = fn.transforms.rotation(
                matrix, axis=axis, center=center, angle=fn.random.uniform(range=(-15.0, 15.0))
            )
        return fn.warp_affine(volume, matrix, inverse_map=False, fill_value=0)

    def anisotropy(volume: Any) -> Any:
        reduced = fn.resize(volume, resize_z=max(1, shape[0] // 2), resize_y=shape[1], resize_x=shape[2])
        return fn.resize(reduced, resize_z=shape[0], resize_y=shape[1], resize_x=shape[2])

    def dropout(volume: Any) -> Any:
        return fn.erase(
            volume,
            axis_names="DHW",
            anchor=fn.random.uniform(range=(0.0, 0.8), shape=[3]),
            shape=[0.2] * 3,
            normalized_anchor=True,
            normalized_shape=True,
        )

    def shift(volume: Any) -> Any:
        return volume + fn.random.uniform(range=(-0.1, 0.1))

    def scale(volume: Any) -> Any:
        return volume * fn.random.uniform(range=(0.8, 1.2))

    return {
        "Flip3D": lambda: flip,
        "RandomCrop3D": lambda: crop,
        "CenterCrop3D": lambda: partial(fn.crop, crop=size),
        "Resize3D": lambda: partial(
            fn.resize,
            resize_z=size[0],
            resize_y=size[1],
            resize_x=size[2],
            interp_type=types.INTERP_LINEAR,
            antialias=False,
        ),
        "Affine3D": lambda: affine,
        "Anisotropy3D": lambda: anisotropy,
        "CoarseDropout3D": lambda: dropout,
        "ShiftIntensity": lambda: shift,
        "ScaleIntensity": lambda: scale,
        "GaussianBlur3D": lambda: partial(fn.gaussian_blur, sigma=1.0),
        "GaussNoise": lambda: partial(fn.noise.gaussian, stddev=0.05),
    }


def volume_operators(implementation: str, shape: Shape, size: Shape) -> Operators:
    """Build factories for a single-channel float32 volume audit.

    Sample paths consume CDHW, Kornia consumes BCDHW and DALI stages consume GPU DHWC nodes.
    Pass fresh samples because native transforms can modify storage.
    """
    import torch

    def apply_ax(op: Any, sample: Any) -> Any:
        (volume,) = sample.unbind(0)
        output = op(volume=volume.numpy())["volume"]
        return torch.from_numpy(np.ascontiguousarray(output)).unsqueeze(0)

    def apply_bg(op: Any, sample: Any) -> Any:
        return op(image=sample)["image"]

    def build(apply: Callable[..., Any], factory: Callable[[], Any]) -> Any:
        return partial(apply, factory())

    match implementation:
        case "albumentationsx_cpu":
            return {name: partial(build, apply_ax, op) for name, op in albumentationsx(size).items()}
        case "batchgeneratorsv2_cpu":
            return {name: partial(build, apply_bg, op) for name, op in batchgenerators(shape, size).items()}
        case "torchio_cpu":
            return torchio(size)
        case "monai_cpu" | "monai_gpu":
            return monai(shape, size, "cuda" if implementation == "monai_gpu" else "cpu")
        case "kornia_cpu" | "kornia_gpu":
            return kornia(size)
        case "dali_gpu":
            return dali(shape, size)
        case _:
            raise ValueError(f"Unknown volume implementation {implementation!r}")
