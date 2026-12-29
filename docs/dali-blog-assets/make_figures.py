"""Build the figures of the blog post from the generated benchmark results.

usage: python make_figures.py <benchmark checkout with generated results> <output dir> [ru|en]
"""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import yaml

if TYPE_CHECKING:
    from matplotlib.axes import Axes

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
LANG = sys.argv[3] if len(sys.argv) > 3 else "ru"


def t(ru: str, en: str) -> str:
    return en if LANG == "en" else ru


NAMES = {
    "dali_gpu": "DALI",
    "albumentationsx_cpu": "AlbumentationsX",
    "pillow_allsimd_cpu": "Pillow-AllSIMD",
    "torchvision_cpu": "TorchVision CPU",
    "pillow_cpu": "Pillow",
    "torchvision_gpu": "TorchVision GPU",
    "kornia_gpu": "Kornia GPU",
    "kornia_cpu": "Kornia CPU",
}
COLORS = {
    "dali_gpu": "#00796B",
    "albumentationsx_cpu": "#D32F37",
    "pillow_allsimd_cpu": "#C27A00",
    "torchvision_cpu": "#524795",
    "pillow_cpu": "#8C5388",
    "torchvision_gpu": "#217CA8",
    "kornia_gpu": "#6F7F26",
    "kornia_cpu": "#964B20",
}
MARKERS = {
    "dali_gpu": "o",
    "albumentationsx_cpu": "s",
    "pillow_allsimd_cpu": "^",
    "torchvision_cpu": "o",
    "pillow_cpu": "v",
    "torchvision_gpu": "D",
    "kornia_gpu": "^",
    "kornia_cpu": "s",
}
DARK, MUTED, GRID, CARD = "#1B3147", "#4A5C6E", "#DCE4EA", "#EAF0F4"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": DARK, "axes.labelcolor": DARK})


def fmt(value: float) -> str:
    return f"{value:,.0f}" if LANG == "en" else f"{value:,.0f}".replace(",", "\u202f")


def style(ax: Axes) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)


rows = list(csv.DictReader((repo / "paper/generated/recipe-results.csv").open()))
common = [r for r in rows if r["common_intersection"] == "True"]
recipes = yaml.safe_load((repo / "catalog/recipes/rgb.yaml").read_text())["recipes"]
augmentation = {r["recipe_id"]: r["augmentation_id"] for r in recipes}
rate: dict[str, dict[str, float]] = defaultdict(dict)
memory: dict[str, dict[str, float]] = defaultdict(dict)
for r in common:
    rate[r["implementation"]][r["recipe_id"]] = float(r["throughput_median_images_s"])
    memory[r["implementation"]][r["recipe_id"]] = float(r["gpu_memory_median_mib"])
n_recipes = len(rate["dali_gpu"])
order = [i for i in NAMES if i in rate]

# 1. throughput by recipe
PRE_CROP = {"LongestMaxSize", "SmallestMaxSize", "PadIfNeeded", "RandomScale"}


def label(recipe_id: str) -> str:
    name = augmentation[recipe_id]
    if name == "RGB <-> BGR":
        return "RGBToBGR"
    if name == "Crop":
        return "Resize256 + Crop"
    return f"{name} + Crop" if name in PRE_CROP else name


GROUPS = [
    (
        t("Размер и кроп", "Size and crop"),
        {"CenterCrop", "RandomCrop224", "RandomResizedCrop", "RandomSizedCrop", "Resize", "Crop", *PRE_CROP},
    ),
    (
        t("Геометрия", "Geometry"),
        {
            "HorizontalFlip",
            "VerticalFlip",
            "RandomRotate90",
            "Rotate",
            "Shear",
            "Affine",
            "ShiftScaleRotate",
            "Perspective",
        },
    ),
    (
        t("Цвет", "Color"),
        {
            "Invert",
            "Posterize",
            "Equalize",
            "Brightness",
            "Contrast",
            "Grayscale",
            "ChannelShuffle",
            "RandomGamma",
            "Solarize",
            "RGB <-> BGR",
            "ColorJitter",
            "ColorJiggle",
        },
    ),
    (
        t("Размытие, артефакты, стирание", "Blur, artifacts, erasing"),
        {"GaussianBlur", "JpegCompression", "Erasing", "CoarseDropout"},
    ),
]
grouped = [
    (title, sorted((q for q in rate["dali_gpu"] if augmentation[q] in names), key=lambda q: -rate["dali_gpu"][q]))
    for title, names in GROUPS
]
assert sorted(q for _, qs in grouped for q in qs) == sorted(rate["dali_gpu"])
columns = sorted(order, key=lambda i: -statistics.median(rate[i].values()))
SPEED_CMAP = plt.get_cmap("YlGnBu")
top_rate = max(max(rate[i].values()) for i in order)
fig, ax = plt.subplots(figsize=(11.5, 15))
y = 0.0
for title, qs in grouped:
    ax.text(0, y + 0.72, title, fontsize=14, fontweight="bold", va="center")
    y += 1.1
    for q in qs:
        ax.text(-0.08, y + 0.46, label(q), ha="right", va="center", fontsize=12.5)
        for x, impl in enumerate(columns):
            share = rate[impl][q] / top_rate
            ax.add_patch(plt.Rectangle((x, y), 0.95, 0.92, color=SPEED_CMAP(0.05 + 0.9 * share)))
            value = f"{rate[impl][q] / 1000:.1f}"
            ax.text(
                x + 0.475,
                y + 0.47,
                value if LANG == "en" else value.replace(".", ","),
                ha="center",
                va="center",
                fontsize=12.5,
                color="white" if share > 0.6 else DARK,
            )
        y += 1
    y += 0.25
ax.set_xlim(0, len(columns))
ax.set_ylim(y, 0)
ax.set_xticks(
    [x + 0.475 for x in range(len(columns))],
    [
        NAMES[i].replace(" ", "\n").replace("AlbumentationsX", "Albumen-\ntationsX").replace("-AllSIMD", "-\nAllSIMD")
        for i in columns
    ],
    fontsize=12,
    fontweight="bold",
)
ax.xaxis.tick_top()
ax.set_yticks([])
ax.tick_params(length=0, colors=DARK)
for side in ax.spines.values():
    side.set_visible(False)
fig.suptitle(
    t("Скорость на каждом из 34 рецептов", "Speed on each of the 34 recipes"),
    x=0.03,
    y=0.985,
    ha="left",
    fontsize=22,
    fontweight="bold",
)
fig.text(
    0.03,
    0.948,
    t(
        "Тысячи изображений в секунду · NVIDIA L4 · батч 256 · медиана пяти запусков",
        "Thousands of images per second · NVIDIA L4 · batch 256 · median of five runs",
    ),
    color=MUTED,
    fontsize=13,
)
fig.subplots_adjust(left=0.235, right=0.985, top=0.895, bottom=0.01)
fig.savefig(out / "throughput-by-recipe.png", dpi=150)
plt.close(fig)

# 1b. the same rates as lines: DALI above, everyone else below
LINE_STYLE = {"dali_gpu": (4.5, 9), "albumentationsx_cpu": (3.2, 7)}
ranked = sorted(rate["dali_gpu"], key=lambda q: -rate["dali_gpu"][q])
fig, ax = plt.subplots(figsize=(14, 10))
for impl in reversed(columns):
    width, size = LINE_STYLE.get(impl, (1.6, 4.5))
    ax.plot(
        range(len(ranked)), [rate[impl][q] for q in ranked], color=COLORS[impl], lw=width, marker=MARKERS[impl], ms=size
    )
# Labels sit at the right end of each line, pushed apart where the ends are close.
gap, label_y = 235, {}
for impl in sorted(order, key=lambda i: rate[i][ranked[-1]]):
    label_y[impl] = max(rate[impl][ranked[-1]], max(label_y.values(), default=-gap) + gap)
last = len(ranked) - 1
for impl, text_y in label_y.items():
    ax.plot([last + 0.25, last + 0.9], [rate[impl][ranked[-1]], text_y], color=COLORS[impl], lw=1, clip_on=False)
    ax.text(
        last + 1.05,
        text_y,
        NAMES[impl],
        color=COLORS[impl],
        va="center",
        fontsize=15 if impl in LINE_STYLE else 13,
        fontweight="bold",
    )
ax.set_xticks(
    range(len(ranked)), [label(q) for q in ranked], rotation=60, ha="right", rotation_mode="anchor", fontsize=12.5
)
ax.set_xlim(-0.6, last + 0.3)
ax.set_ylim(0, 7000)
ax.set_yticks(range(0, 7001, 1000), [fmt(v) for v in range(0, 7001, 1000)], fontsize=13)
style(ax)
ax.grid(axis="x", color=GRID, lw=0.6)
ax.grid(axis="y", color=GRID, lw=1)
ax.tick_params(axis="x", colors=DARK)
fig.suptitle(
    t("DALI быстрее всех на каждом из 34 рецептов", "DALI is the fastest on every one of the 34 recipes"),
    x=0.03,
    y=0.98,
    ha="left",
    fontsize=23,
    fontweight="bold",
)
fig.text(
    0.03,
    0.915,
    t(
        "Изображений в секунду · NVIDIA L4 · батч 256 · медиана пяти запусков · рецепты по убыванию скорости DALI",
        "Images per second · NVIDIA L4 · batch 256 · median of five runs · recipes sorted by DALI speed",
    ),
    color=MUTED,
    fontsize=13.5,
)
fig.subplots_adjust(left=0.085, right=0.82, top=0.89, bottom=0.215)
fig.savefig(out / "throughput-lines.png", dpi=150)
plt.close(fig)

# 2. median throughput and memory
med = {i: statistics.median(rate[i].values()) for i in order}
mem = {i: statistics.median(memory[i].values()) for i in order}
ranking = sorted(order, key=lambda i: -med[i])
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 6.3), gridspec_kw={"wspace": 0.55})
ys = range(len(ranking))[::-1]
a.barh(list(ys), [med[i] for i in ranking], color=[COLORS[i] for i in ranking], height=0.5)
b.barh(list(ys), [mem[i] for i in ranking], color=[COLORS[i] for i in ranking], height=0.5)
for y, i in zip(ys, ranking, strict=True):
    for ax, values, median, column in ((a, rate[i].values(), med[i], 8600), (b, memory[i].values(), mem[i], 4100)):
        ax.plot([min(values), max(values)], [y, y], color=DARK, lw=1.8, marker="|", ms=11, mew=1.8)
        ax.text(column, y, fmt(median), va="center", ha="right", fontweight="bold", fontsize=13)
a.set_yticks(list(ys), [NAMES[i] for i in ranking], fontsize=14, fontweight="bold", color=DARK)
b.set_yticks([])
a.set_xlim(0, 8700)
b.set_xlim(0, 4150)
a.set_xticks(range(0, 7001, 2000), [fmt(v) for v in range(0, 7001, 2000)])
b.set_xticks(range(0, 3001, 1000), [fmt(v) for v in range(0, 3001, 1000)])
a.set_title(
    t("Изображений/с\n(больше — лучше)", "Images/s\n(more is better)"), loc="left", fontsize=15, fontweight="bold"
)
b.set_title(
    t("Пик видеопамяти, МиБ\n(меньше — лучше)", "Peak GPU memory, MiB\n(less is better)"),
    loc="left",
    fontsize=15,
    fontweight="bold",
)
for ax in (a, b):
    style(ax)
fig.suptitle(
    t("DALI выдаёт больше всех готовых батчей", "DALI prepares batches the fastest"),
    x=0.04,
    ha="left",
    fontsize=22,
    fontweight="bold",
)
fig.text(
    0.04,
    0.885,
    t(
        f"От JPEG до нормализованного батча в CUDA · {n_recipes} рецепта, общих для всех восьми пайплайнов",
        f"From JPEG to a normalized CUDA batch · {n_recipes} recipes shared by all eight pipelines",
    ),
    color=MUTED,
    fontsize=12,
)
fig.text(
    0.04,
    0.02,
    t(
        "Столбец и число справа — медиана по рецептам. Чёрный отрезок — от минимума до максимума.",
        "Bar and number: median over recipes. Black line: from the lowest recipe value to the highest.",
    ),
    color=MUTED,
    fontsize=11,
)
fig.subplots_adjust(left=0.2, right=0.96, top=0.78, bottom=0.14)
fig.savefig(out / "input-throughput-memory.png", dpi=150)
plt.close(fig)

# 3 and 4. training
train = json.loads((repo / "docs/generated/training-results.json").read_text())
cells = defaultdict(dict)
for r in train["results"]:
    cells[(r["model"], r["implementation"])][r["recipe_id"]] = r
TRAIN_RECIPES = [
    ("RandomResizedCrop+HorizontalFlip", t("Кроп,\nотражение", "Crop,\nflip")),
    ("RandomResizedCrop+HorizontalFlip+ColorJitter", t("+ ColorJitter", "+ ColorJitter")),
    (
        "RandomResizedCrop+HorizontalFlip+ColorJitter+Erasing",
        t("+ ColorJitter\n+ стирание", "+ ColorJitter\n+ erasing"),
    ),
    ("RandomResizedCrop+HorizontalFlip+RandAugment", "RandAugment"),
]
MODELS = [
    ("resnet18", "ResNet-18 · " + t("батч 256", "batch 256")),
    ("resnet50", "ResNet-50 · " + t("батч 128", "batch 128")),
]
impls = list(NAMES)
cmap = plt.get_cmap("YlOrBr_r")
fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True, gridspec_kw={"wspace": 0.06})
for ax, (model, title) in zip(axes, MODELS, strict=True):
    ceiling = next(r["ceiling_median"] for r in train["runs"] if r["model"] == model)
    for y, impl in enumerate(impls):
        for x, (recipe_id, _) in enumerate(TRAIN_RECIPES):
            v = 100 * cells[(model, impl)][recipe_id]["of_ceiling_median"]
            assert round(v) <= 100, (model, impl, recipe_id, v)
            ax.add_patch(plt.Rectangle((x, y), 0.94, 0.9, color=cmap(0.15 + 0.82 * v / 100)))
            ax.text(
                x + 0.47,
                y + 0.45,
                f"{v:.0f}%",
                ha="center",
                va="center",
                fontweight="bold",
                fontsize=13,
                color="white" if v < 28 else DARK,
            )
    ax.set_xlim(0, 4)
    ax.set_ylim(len(impls), -0.3)
    ax.set_xticks([x + 0.47 for x in range(4)], [name for _, name in TRAIN_RECIPES], fontsize=11)
    ax.xaxis.tick_top()
    ax.set_yticks([y + 0.45 for y in range(len(impls))], [NAMES[i] for i in impls], fontsize=13, fontweight="bold")
    ax.tick_params(length=0, colors=DARK)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(
        f"{title}\n" + t("предел модели", "model limit") + f" {fmt(ceiling)} " + t("изобр./с", "img/s"),
        loc="left",
        fontsize=13,
        fontweight="bold",
        pad=44,
    )
fig.suptitle(
    t(
        "На ResNet-50 успевает большинство, на ResNet-18 — только самые быстрые",
        "On ResNet-50 most pipelines keep up; on ResNet-18 only the fastest do",
    ),
    x=0.03,
    y=0.98,
    ha="left",
    fontsize=16,
    fontweight="bold",
)
fig.text(
    0.03,
    0.025,
    t(
        "В клетке — скорость обучения в процентах от скорости той же модели "
        "с готовым батчем в памяти GPU (медиана пяти запусков). "
        "100% — данные не тормозят обучение.",
        "Each cell is training speed as a percentage of the same model's speed "
        "with a ready batch in GPU memory.\n"
        "Median of five runs. 100% means data does not slow training down.",
    ),
    color=MUTED,
    fontsize=10,
    wrap=True,
)
fig.subplots_adjust(left=0.17, right=0.99, top=0.73, bottom=0.09)
fig.savefig(out / "model-training-rates.png", dpi=150)
plt.close(fig)

# 3b. how close training gets to the model limit; every bar grows towards the same dashed line
HEAVY = "RandomResizedCrop+HorizontalFlip+ColorJitter+Erasing"
scaling = json.loads((repo / "docs/generated/scaling-results.json").read_text())["results"]
a100_cells = {
    (r["model"], r["implementation"], r["recipe_id"]): r for r in scaling if r["machine_type"] == "a2-highgpu-1g"
}
IMAGES = 1e8


class Panel(NamedTuple):
    title: str
    limit: str
    results: dict[str, dict[str, float]]


def hours_text(images_per_second: float) -> str:
    text = f"{IMAGES / images_per_second / 3600:.1f}"
    return text if LANG == "en" else text.replace(".", ",")


def limit_hours(ceiling: float) -> str:
    return t(f"предел модели {hours_text(ceiling)} ч", f"model limit {hours_text(ceiling)} h")


def share_figure(
    rows: list[tuple[str, list[Panel]]],
    *,
    filename: str,
    title: str,
    subtitle: str,
    width: float,
    show_hours: bool,
) -> None:
    """Draw a grid of training speed as a share of the model limit: models in columns, augmentation sets in rows."""
    n_bars = len(rows[0][1][0].results)
    card, band, top, bottom = 0.46 * n_bars + 0.2, 0.55, 1.72, 0.5
    height = top + len(rows) * (card + band) + bottom
    left, right, gap = 2.15 / width, 1 - 0.3 / width, 0.16 / width
    n_columns = len(rows[0][1])
    column = (right - left - gap * (n_columns - 1)) / n_columns
    fig = plt.figure(figsize=(width, height))
    for c, panel in enumerate(rows[0][1]):
        x = left + c * (column + gap)
        fig.text(x, 1 - 1.4 / height, panel.title, fontsize=15, fontweight="bold")
        fig.text(x, 1 - 1.66 / height, panel.limit, fontsize=11.5, color=MUTED)
    for r, (row_title, panels) in enumerate(rows):
        card_top = top + band + r * (card + band)
        fig.text(0.3 / width, 1 - (card_top - 0.14) / height, row_title, fontsize=13.5, fontweight="bold")
        for c, panel in enumerate(panels):
            ax = fig.add_axes((left + c * (column + gap), 1 - (card_top + card) / height, column, card / height))
            ax.set_facecolor(CARD)
            for y, (impl, result) in enumerate(panel.results.items()):
                share = 100 * result["of_ceiling_median"]
                assert round(share) <= 100, (panel.title, impl, share)
                ax.barh(y, 100, color="white", height=0.7)
                ax.barh(y, min(share, 100), color=COLORS[impl], height=0.7)
                inside = share > 40
                ax.text(
                    share - 3 if inside else share + 3,
                    y,
                    f"{share:.0f}%",
                    va="center_baseline",
                    ha="right" if inside else "left",
                    fontsize=13,
                    fontweight="bold",
                    color="white" if inside else DARK,
                )
                if show_hours:
                    hours = hours_text(result["images_per_second_median"]) + t(" ч", " h")
                    ax.text(139, y, hours, va="center_baseline", ha="right", fontsize=13)
            ax.axvline(100, color=DARK, lw=1.8, ls=(0, (4, 3)))
            names = [NAMES[i] for i in panel.results] if c == 0 else []
            ax.set_yticks(range(len(names)), names, fontsize=12.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_xlim(-4, 143 if show_hours else 104)
            ax.set_ylim(n_bars - 0.4, -0.6)
            ax.tick_params(length=0, colors=DARK, pad=8)
            for side in ax.spines.values():
                side.set_visible(False)
    fig.text(0.3 / width, 1 - 0.5 / height, title, fontsize=18, fontweight="bold")
    fig.text(0.3 / width, 1 - 0.85 / height, subtitle, color=MUTED, fontsize=12)
    fig.text(
        0.3 / width,
        0.18 / height,
        t(
            "Чем длиннее столбец, тем лучше. Пунктир — предел модели: скорость, когда батч всегда готов.",
            "Longer bars are better. Dashed line: the model limit, the speed when a batch is always ready.",
        ),
        color=MUTED,
        fontsize=11.5,
    )
    fig.savefig(out / filename, dpi=150)
    plt.close(fig)


def l4_panels(recipe_id: str, paths: list[str], *, in_hours: bool) -> list[Panel]:
    panels = []
    for model, title in MODELS:
        ceiling = next(r["ceiling_median"] for r in train["runs"] if r["model"] == model)
        rate_text = t(f"предел модели {fmt(ceiling)} изобр./с", f"model limit {fmt(ceiling)} img/s")
        limit = limit_hours(ceiling) if in_hours else rate_text
        panels.append(Panel(title, limit, {i: cells[(model, i)][recipe_id] for i in paths}))
    return panels


def a100_panels(recipe_id: str, paths: list[str]) -> list[Panel]:
    panels = []
    for depth in (18, 34, 50, 101):
        model = f"resnet{depth}"
        ceiling = statistics.median(r["ceiling_median"] for (m, _, _), r in a100_cells.items() if m == model)
        results = {i: a100_cells[(model, i, recipe_id)] for i in paths}
        panels.append(Panel(f"ResNet-{depth}", limit_hours(ceiling), results))
    return panels


HEAVY_TITLE = t("Кроп, отражение, ColorJitter и стирание", "Crop, flip, ColorJitter, and erasing")
THREE = ["dali_gpu", "albumentationsx_cpu", "torchvision_cpu"]
WITH_HOURS = t(
    "Скорость обучения в процентах от предела модели · справа часы на 100 млн изображений",
    "Training speed, % of the model limit · hours for 100M images on the right",
)
share_figure(
    [
        (
            t("Кроп и отражение", "Crop and flip"),
            l4_panels("RandomResizedCrop+HorizontalFlip", THREE, in_hours=False),
        ),
        (
            t("Кроп, отражение и ColorJitter", "Crop, flip, and ColorJitter"),
            l4_panels("RandomResizedCrop+HorizontalFlip+ColorJitter", THREE, in_hours=False),
        ),
    ],
    filename="colorjitter-training.png",
    title=t(
        "ColorJitter вдвое замедляет обучение ResNet-18 с TorchVision CPU",
        "ColorJitter halves ResNet-18 training speed with TorchVision CPU",
    ),
    subtitle=t(
        "Скорость обучения в процентах от предела модели · NVIDIA L4",
        "Training speed, % of the model limit · NVIDIA L4",
    ),
    width=11,
    show_hours=False,
)
share_figure(
    [
        (
            HEAVY_TITLE,
            l4_panels(
                HEAVY, ["dali_gpu", "albumentationsx_cpu", "pillow_allsimd_cpu", "torchvision_cpu"], in_hours=True
            ),
        )
    ],
    filename="training-hours.png",
    title=t(
        "NVIDIA L4: на ResNet-50 выбор пайплайна почти не важен",
        "NVIDIA L4: with ResNet-50 the pipeline hardly matters",
    ),
    subtitle=WITH_HOURS,
    width=11,
    show_hours=True,
)
share_figure(
    [
        (HEAVY_TITLE, a100_panels(HEAVY, THREE)),
        (
            t("Кроп, отражение и RandAugment", "Crop, flip, and RandAugment"),
            a100_panels("RandomResizedCrop+HorizontalFlip+RandAugment", THREE),
        ),
    ],
    filename="a100-hours.png",
    title=t(
        "NVIDIA A100: чем тяжелее модель, тем ближе все к её пределу",
        "NVIDIA A100: the heavier the model, the closer everyone gets to its limit",
    ),
    subtitle=WITH_HOURS + t(" · батч 256 · 12 vCPU", " · batch 256 · 12 vCPUs"),
    width=14,
    show_hours=True,
)

# 5. timeline with made-up durations
fig, ax = plt.subplots(figsize=(11, 6))
LIGHT, IDLE, RUST = "#B9D5CA", "#FFD8B5", "#8F3F1F"
for top, prep, title, verdict, color in (
    (0, 60, t("Батч готов вовремя", "Batch ready in time"), t("GPU не ждёт", "No GPU wait"), COLORS["dali_gpu"]),
    (4, 140, t("Батч опоздал", "Batch arrives late"), t("GPU ждёт 40 мс", "GPU waits 40 ms"), RUST),
):
    second = max(100, prep)
    ms = t("мс", "ms")
    ax.text(-52, top, title, fontsize=17, fontweight="bold", va="center")
    ax.text(240, top, verdict, fontsize=17, fontweight="bold", va="center", ha="right", color=color)
    for row, name in ((top + 1.1, t("Подготовка", "Batch prep")), (top + 2.2, "GPU")):
        ax.text(-52, row, name, fontsize=13, fontweight="bold", va="center")
    bars = [
        (top + 1.1, 0, prep, LIGHT, DARK, t(f"Батч 2 · {prep} {ms}", f"Batch 2 · {prep} {ms}")),
        (top + 2.2, 0, 100, DARK, "white", t(f"Шаг на батче 1 · 100 {ms}", f"Train on batch 1 · 100 {ms}")),
        (top + 2.2, second, 100, DARK, "white", t(f"Шаг на батче 2 · 100 {ms}", f"Train on batch 2 · 100 {ms}")),
    ]
    if prep > 100:
        bars.append((top + 2.2, 100, prep - 100, IDLE, RUST, t("Простой", "Idle")))
    for row, start, width, face, ink, text in bars:
        ax.barh(row, width, left=start, height=0.95, color=face, edgecolor="white", lw=1.5)
        ax.text(start + width / 2, row, text, ha="center", va="center", fontsize=12.5, fontweight="bold", color=ink)
ax.set_xlim(-54, 242)
ax.set_ylim(6.9, -0.7)
ax.axis("off")
fig.suptitle(
    t("Что происходит, когда следующий батч опаздывает", "What happens when the next batch is late"),
    x=0.03,
    y=0.97,
    ha="left",
    fontsize=20,
    fontweight="bold",
)
fig.text(
    0.03,
    0.03,
    t(
        "Время условное. Подготовка: чтение и декодирование → аугментации → сборка и передача → нормализация на GPU.",
        "Illustrative timings. Batch prep: read and decode → augment → batch and transfer → normalize on GPU.",
    ),
    color=MUTED,
    fontsize=11,
)
fig.subplots_adjust(left=0.03, right=0.98, top=0.9, bottom=0.08)
fig.savefig(out / t("batch-timeline-ru.png", "batch-timeline.png"), dpi=170)
plt.close(fig)

# 6. Russian captions over the English ones in the illustration
if LANG == "ru":
    from PIL import Image, ImageDraw, ImageFont

    picture = Image.open(Path(__file__).with_name("augmentation-example.png")).convert("RGB")
    draw = ImageDraw.Draw(picture)
    font = ImageFont.truetype(mpl.font_manager.findfont("DejaVu Sans:bold"), 38)
    captions = (("Исходный кадр", "Отражение", "Поворот"), ("Кроп", "Оттенки серого", "Стирание"))
    for (y0, y1), names in zip(((437, 506), (943, 1017)), captions, strict=True):
        for column, name in enumerate(names):
            x0 = 512 * column + 7
            draw.rectangle((x0, y0, x0 + 498, y1), fill="white")
            draw.text((x0 + 249, (y0 + y1) / 2), name, font=font, fill="#111111", anchor="mm")
    picture.save(out / "augmentation-example-ru.png")
