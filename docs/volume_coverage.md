# 3D volume augmentation coverage

The [adapters](../src/augbench/adapters/volume.py) exercise 57 effects on a single-channel float32 volume. AX 2.7.6 covers 33 of these configurations. The remaining 24 have individual AX feature requests. Some requests could extend an existing transform.

The table records the paths implemented here. **Yes** means the CPU operator ran on synthetic data. **Candidate** means the CUDA adapter still needs execution on an NVIDIA GPU. A dash means the audit has no adapter or issue in that column. Libraries may expose other ways to implement the effect.

The audit excludes label-driven sampling, paired masks, multi-channel registration, physical metadata, dataset readers and training. It measures no speed or memory. Use the [execution contract](benchmark_execution_contract.md) before adding production recipes.

## Reproduce the checks

Use Python 3.14 in a separate environment. The [dependency list](../environments/volume/requirements.in) pins the tested PyTorch version because [MONAI 1.6.2 fails to import with PyTorch 2.16](https://github.com/Project-MONAI/MONAI/issues/9402).

```bash
uv venv --python 3.14 .venv-volume
uv pip install --python .venv-volume/bin/python -r environments/volume/requirements.in pytest
PYTHONPATH=src .venv-volume/bin/python -m pytest -c /dev/null tests/volume/check_operators.py
# Linux x86_64 with CUDA and DALI
PYTHONPATH=src .venv-volume/bin/python -m pytest -c /dev/null tests/volume/check_cuda.py
```

Call `volume_operators(implementation, shape, size)[name]()` once to construct a transform. The spatial tuples use depth, height, width order. Sample adapters take CDHW tensors, Kornia takes BCDHW batches and DALI takes DHWC GPU nodes inside a graph. Supply a fresh input for each call because batchgeneratorsv2 may modify the sample.

## Interpreting the matrix

- The flip row exercises depth. The AX batch API already flips height and width. Its D4 operator also covers square in-plane rotations. The corresponding issues request the missing depth operations.
- AX uses RandomBrightnessContrast for both intensity shift and scale, and Anisotropy3D for full-grid and depth-only resolution loss. Those configurations share GPU issues.
- A shared row identifies an effect family. Elastic fields, MRI artifacts, noise, clipping, padding conventions and sampling distributions still need calibration before any timing comparison. MONAI can generate random arrays on the CPU even when applying the transform on CUDA.
- StochasticConvolution shares a planar kernel across slices. GaussianBlur3D explicitly filters through depth. RandomBrightnessContrast uses a separate mean per slice. FixedMeanContrast uses a volume mean.

| Effect | AX | MONAI | TorchIO | batchgeneratorsv2 | Kornia | MONAI GPU | Kornia GPU | DALI GPU | AX feature | AX GPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AdditiveNoise | yes | — | — | — | — | — | — | — | — | [#1132](https://github.com/albumentations-team/AlbumentationsX/issues/1132) |
| Affine3D | yes | yes | yes | yes | yes | candidate | candidate | candidate | — | [#1066](https://github.com/albumentations-team/AlbumentationsX/issues/1066) |
| AffineElastic3D | — | yes | yes | yes | — | candidate | — | — | [#1080](https://github.com/albumentations-team/AlbumentationsX/issues/1080) | [#1104](https://github.com/albumentations-team/AlbumentationsX/issues/1104) |
| Anisotropy3D | yes | — | yes | — | — | — | — | candidate | — | [#1069](https://github.com/albumentations-team/AlbumentationsX/issues/1069) |
| BiasField | yes | yes | yes | — | — | — | — | — | — | [#1072](https://github.com/albumentations-team/AlbumentationsX/issues/1072) |
| BrightnessGradient3D | — | — | — | yes | — | — | — | — | [#1103](https://github.com/albumentations-team/AlbumentationsX/issues/1103) | [#1127](https://github.com/albumentations-team/AlbumentationsX/issues/1127) |
| CenterCrop3D | yes | yes | yes | yes | yes | candidate | candidate | candidate | — | [#1060](https://github.com/albumentations-team/AlbumentationsX/issues/1060) |
| ClipPercentiles | — | yes | — | yes | — | — | — | — | [#1095](https://github.com/albumentations-team/AlbumentationsX/issues/1095) | [#1119](https://github.com/albumentations-team/AlbumentationsX/issues/1119) |
| CoarseDropout3D | yes | yes | — | yes | — | — | — | candidate | — | [#1068](https://github.com/albumentations-team/AlbumentationsX/issues/1068) |
| CoarseShuffle3D | — | yes | — | — | — | — | — | — | [#1085](https://github.com/albumentations-team/AlbumentationsX/issues/1085) | [#1109](https://github.com/albumentations-team/AlbumentationsX/issues/1109) |
| CubicSymmetry | yes | — | — | — | — | — | — | — | — | [#1058](https://github.com/albumentations-team/AlbumentationsX/issues/1058) |
| ElasticTransform3D | yes | yes | yes | yes | — | candidate | — | — | — | [#1067](https://github.com/albumentations-team/AlbumentationsX/issues/1067) |
| Equalize3D | — | — | — | — | yes | — | candidate | — | [#1088](https://github.com/albumentations-team/AlbumentationsX/issues/1088) | [#1112](https://github.com/albumentations-team/AlbumentationsX/issues/1112) |
| FilmGrain | yes | — | — | — | — | — | — | — | — | [#1131](https://github.com/albumentations-team/AlbumentationsX/issues/1131) |
| FixedMeanContrast | — | yes | — | yes | — | candidate | — | — | [#1092](https://github.com/albumentations-team/AlbumentationsX/issues/1092) | [#1116](https://github.com/albumentations-team/AlbumentationsX/issues/1116) |
| Flip3D | yes | yes | yes | yes | yes | candidate | candidate | candidate | — | [#1056](https://github.com/albumentations-team/AlbumentationsX/issues/1056) |
| GaussNoise | yes | yes | yes | yes | — | candidate | — | candidate | — | [#1077](https://github.com/albumentations-team/AlbumentationsX/issues/1077) |
| GaussianBlur3D | yes | yes | yes | yes | — | candidate | — | candidate | — | [#1076](https://github.com/albumentations-team/AlbumentationsX/issues/1076) |
| GaussianSharpen3D | — | yes | — | — | — | candidate | — | — | [#1090](https://github.com/albumentations-team/AlbumentationsX/issues/1090) | [#1114](https://github.com/albumentations-team/AlbumentationsX/issues/1114) |
| GhostingArtifact | yes | — | yes | — | — | — | — | — | — | [#1070](https://github.com/albumentations-team/AlbumentationsX/issues/1070) |
| GibbsRinging | yes | yes | — | — | — | candidate | — | — | — | [#1073](https://github.com/albumentations-team/AlbumentationsX/issues/1073) |
| GridDistortion3D | — | yes | — | — | — | candidate | — | — | [#1081](https://github.com/albumentations-team/AlbumentationsX/issues/1081) | [#1105](https://github.com/albumentations-team/AlbumentationsX/issues/1105) |
| GridShuffle3D | yes | — | — | — | — | — | — | — | — | [#1059](https://github.com/albumentations-team/AlbumentationsX/issues/1059) |
| HistogramShift | — | yes | — | — | — | — | — | — | [#1096](https://github.com/albumentations-team/AlbumentationsX/issues/1096) | [#1120](https://github.com/albumentations-team/AlbumentationsX/issues/1120) |
| IntensityRemap | — | yes | — | — | — | — | — | — | [#1097](https://github.com/albumentations-team/AlbumentationsX/issues/1097) | [#1121](https://github.com/albumentations-team/AlbumentationsX/issues/1121) |
| InvertAroundMean | — | — | — | yes | — | — | — | — | [#1093](https://github.com/albumentations-team/AlbumentationsX/issues/1093) | [#1117](https://github.com/albumentations-team/AlbumentationsX/issues/1117) |
| KSpaceSpikeNoise | yes | yes | yes | — | — | candidate | — | — | — | [#1074](https://github.com/albumentations-team/AlbumentationsX/issues/1074) |
| LocalContrast3D | — | — | — | yes | — | — | — | — | [#1101](https://github.com/albumentations-team/AlbumentationsX/issues/1101) | [#1125](https://github.com/albumentations-team/AlbumentationsX/issues/1125) |
| LocalGamma3D | — | — | — | yes | — | — | — | — | [#1100](https://github.com/albumentations-team/AlbumentationsX/issues/1100) | [#1124](https://github.com/albumentations-team/AlbumentationsX/issues/1124) |
| LocalSmoothing3D | — | — | — | yes | — | — | — | — | [#1102](https://github.com/albumentations-team/AlbumentationsX/issues/1102) | [#1126](https://github.com/albumentations-team/AlbumentationsX/issues/1126) |
| MedianBlur3D | — | yes | — | yes | — | candidate | — | — | [#1089](https://github.com/albumentations-team/AlbumentationsX/issues/1089) | [#1113](https://github.com/albumentations-team/AlbumentationsX/issues/1113) |
| MotionArtifact | yes | — | yes | — | — | — | — | — | — | [#1071](https://github.com/albumentations-team/AlbumentationsX/issues/1071) |
| MotionBlur3D | — | — | — | — | yes | — | candidate | — | [#1087](https://github.com/albumentations-team/AlbumentationsX/issues/1087) | [#1111](https://github.com/albumentations-team/AlbumentationsX/issues/1111) |
| MultiplicativeNoise | yes | — | — | — | — | — | — | — | — | [#1133](https://github.com/albumentations-team/AlbumentationsX/issues/1133) |
| Pad3D | yes | yes | yes | — | — | candidate | — | — | — | [#1064](https://github.com/albumentations-team/AlbumentationsX/issues/1064) |
| PadIfNeeded3D | yes | yes | — | — | — | candidate | — | — | — | [#1065](https://github.com/albumentations-team/AlbumentationsX/issues/1065) |
| PatchSwap3D | — | — | yes | — | — | — | — | — | [#1084](https://github.com/albumentations-team/AlbumentationsX/issues/1084) | [#1108](https://github.com/albumentations-team/AlbumentationsX/issues/1108) |
| Perspective3D | — | — | — | — | yes | — | candidate | — | [#1086](https://github.com/albumentations-team/AlbumentationsX/issues/1086) | [#1110](https://github.com/albumentations-team/AlbumentationsX/issues/1110) |
| RandomBrightnessContrast | yes | — | — | — | — | — | — | — | — | [#1079](https://github.com/albumentations-team/AlbumentationsX/issues/1079) |
| RandomCrop3D | yes | yes | — | yes | yes | candidate | candidate | candidate | — | [#1061](https://github.com/albumentations-team/AlbumentationsX/issues/1061) |
| RandomGamma | yes | yes | yes | yes | — | candidate | — | — | — | [#1078](https://github.com/albumentations-team/AlbumentationsX/issues/1078) |
| RandomResizedCrop3D | yes | — | — | — | — | — | — | — | — | [#1063](https://github.com/albumentations-team/AlbumentationsX/issues/1063) |
| RandomRotate90_3D | yes | yes | — | yes | — | candidate | — | — | — | [#1057](https://github.com/albumentations-team/AlbumentationsX/issues/1057) |
| Resize3D | yes | yes | yes | — | — | candidate | — | candidate | — | [#1062](https://github.com/albumentations-team/AlbumentationsX/issues/1062) |
| RicianNoise | yes | yes | — | yes | — | candidate | — | — | — | [#1075](https://github.com/albumentations-team/AlbumentationsX/issues/1075) |
| SaltAndPepper | yes | — | — | — | — | — | — | — | — | [#1129](https://github.com/albumentations-team/AlbumentationsX/issues/1129) |
| ScaleIntensity | yes | yes | — | yes | — | candidate | — | candidate | — | [#1079](https://github.com/albumentations-team/AlbumentationsX/issues/1079) |
| Sharpen3D | — | — | — | yes | — | — | — | — | [#1091](https://github.com/albumentations-team/AlbumentationsX/issues/1091) | [#1115](https://github.com/albumentations-team/AlbumentationsX/issues/1115) |
| ShiftIntensity | yes | yes | — | yes | — | candidate | — | candidate | — | [#1079](https://github.com/albumentations-team/AlbumentationsX/issues/1079) |
| ShotNoise | yes | — | — | — | — | — | — | — | — | [#1128](https://github.com/albumentations-team/AlbumentationsX/issues/1128) |
| SimulateLowResolution3D | yes | yes | — | yes | — | candidate | — | — | — | [#1069](https://github.com/albumentations-team/AlbumentationsX/issues/1069) |
| SmoothDeform3D | — | yes | — | — | — | candidate | — | — | [#1082](https://github.com/albumentations-team/AlbumentationsX/issues/1082) | [#1106](https://github.com/albumentations-team/AlbumentationsX/issues/1106) |
| SmoothGamma3D | — | yes | — | — | — | candidate | — | — | [#1099](https://github.com/albumentations-team/AlbumentationsX/issues/1099) | [#1123](https://github.com/albumentations-team/AlbumentationsX/issues/1123) |
| SmoothIntensity3D | — | yes | — | — | — | candidate | — | — | [#1098](https://github.com/albumentations-team/AlbumentationsX/issues/1098) | [#1122](https://github.com/albumentations-team/AlbumentationsX/issues/1122) |
| StdShiftIntensity | — | yes | — | — | — | candidate | — | — | [#1094](https://github.com/albumentations-team/AlbumentationsX/issues/1094) | [#1118](https://github.com/albumentations-team/AlbumentationsX/issues/1118) |
| StochasticConvolution | yes | — | — | — | — | — | — | — | — | [#1130](https://github.com/albumentations-team/AlbumentationsX/issues/1130) |
| TransposeAxes3D | — | — | — | yes | — | — | — | — | [#1083](https://github.com/albumentations-team/AlbumentationsX/issues/1083) | [#1107](https://github.com/albumentations-team/AlbumentationsX/issues/1107) |
