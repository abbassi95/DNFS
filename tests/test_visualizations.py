"""Checks of the figure code and of the numbers shown in the figures and the README."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt

from visualizations import colors, data, layout, style
from visualizations.animations.method import STAGES, MethodScene
from visualizations.animations.mnist import MnistPairScene, MnistScene
from visualizations.animations.synthetic import SyntheticScene, epoch_at
from visualizations.drawing import page, path
from visualizations.figures.ames import LABELS
from visualizations.figures.convergence import settling_epochs
from visualizations.figures.shuffling import epoch_bins
from visualizations.figures.stability import synthetic_counts
from visualizations.generate_figures import ALL

SCENES = [MethodScene, SyntheticScene, MnistScene, MnistPairScene]


@pytest.fixture(autouse=True)
def _style():
    style.apply()
    yield
    plt.close("all")


def test_selection_rule_is_the_one_of_the_package():
    selector = pytest.importorskip("dnfs.selector")
    masks = np.random.default_rng(0).random((40, 101)) * 0.4
    for threshold, p in [(0.05, 0.5), (0.1, 0.75), (0.2, 0.4)]:
        np.testing.assert_array_equal(
            data.select_features(masks, threshold, p),
            selector.select_features(masks, masks.shape[1], threshold, p=p))


@pytest.mark.parametrize("run, total", [("mnist_lambda10", 784), ("mnist38_lambda1.44", 784),
                                        ("ames_lambda20", 276)])
def test_stored_selection_follows_from_the_masks(run, total):
    masks = data.load_npz(f"{run}.npz")["masks"]
    summary = data.load_json(f"{run}_summary.json")
    assert masks.shape[0] == total
    np.testing.assert_array_equal(data.select_features(masks, 0.01), summary["selected"])


def test_mnist38_numbers():
    summary = data.load_json("mnist38_lambda1.44_summary.json")
    before, after = data.scores(summary, "accuracy")["task network"]
    assert summary["n_selected"] == 18
    assert f"{100 * (1 - 18 / 784):.1f}" == "97.7"
    assert (data.percent(before), data.percent(after)) == ("99.3 %", "97.6 %")


def test_synthetic_counts_match_the_table():
    counts = synthetic_counts()
    rows = {r["task"]: r for r in data.load_csv("heldout_seeds15-24.csv")
            if r["delta"] == {t.key: t.threshold for t in data.TASKS}[r["task"]]}
    for task, row in zip(data.TASKS, counts):
        assert row.sum() / 10 == pytest.approx(rows[task.key]["size"])
        assert row[data.NOISE].sum() == 0


def test_valid_and_optimal_subsets_match_the_table():
    masks = data.load_npz("synthetic_masks_seeds15-24.npz")
    expected = {"reg": (10, 10), "cls": (9, 9), "reg-nl": (10, 9), "cls-nl": (10, 9)}
    for task in data.TASKS:
        subsets = [set(data.select_features(m, task.threshold).tolist()) for m in masks[task.key]]
        valid = [s for s in subsets
                 if all(s & set(pair) for pair in data.PAIRS) and not s & set(data.NOISE)]
        assert (len(valid), sum(len(s) == 4 for s in valid)) == expected[task.key]


def test_method_run_is_the_stored_run():
    run = data.load_npz("method_step_seed15.npz")
    stored = data.load_npz("synthetic_masks_seeds15-24.npz")["cls"][0]
    np.testing.assert_allclose(run["history_masks"], stored, atol=1e-4)
    assert sorted(run["permutation"][:6]) == list(range(6))
    assert not np.any(run["permutation"][:6] == np.arange(6))
    assert run["step_mask"].shape == (400, 32, 10)


def test_percent_rounds_half_up():
    assert data.percent(np.float32(0.9525)) == "95.3 %"
    assert data.percent(0.9445000290870667) == "94.5 %"


def test_settling_epochs():
    counts = np.array([[9, 5, 4, 4], [4, 4, 4, 4], [9, 4, 4, 3]])
    assert settling_epochs(counts) == [3, 1]


def test_epoch_at_covers_the_training():
    epochs = [epoch_at(t, 400, 9.0) for t in np.linspace(0, 12, 200)]
    assert epochs[0] == 1 and epochs[-1] == 400
    assert np.all(np.diff(epochs) >= 0)


def test_arrows_of_zero_length():
    _, ax = page()
    for progress in (0, 1e-12, 1e-4, 0.5, 1):
        path(ax, [(0, 0), (1, 0), (1, 1)], progress=progress)


@pytest.mark.parametrize("scene", SCENES)
def test_scenes_draw_at_all_transitions(scene):
    scene = scene()
    starts = [s for s, _ in STAGES] if isinstance(scene, MethodScene) else [0, 5]
    for time in [*starts, *(s + 1 / 60 for s in starts), scene.duration - 1 / 60]:
        figure = scene.draw(time)
        assert figure.get_figwidth() == pytest.approx(scene.size[0])
        plt.close(figure)


@pytest.mark.parametrize("scene", SCENES)
def test_text_in_the_scenes_is_not_clipped_or_overlapping(scene):
    scene = scene()
    ends = [s for s, _ in STAGES[1:]] if isinstance(scene, MethodScene) else [2, 9]
    for time in [*(s - 0.1 for s in ends), scene.duration - 1]:
        assert layout.problems(scene.draw(time)) == [], time


@pytest.mark.parametrize("name", ALL)
def test_text_in_the_figures_is_not_clipped_or_overlapping(name, tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr("matplotlib.figure.Figure.savefig", lambda fig, *a, **k: drawn.append(fig))
    ALL[name](tmp_path)
    assert layout.problems(drawn[0]) == []


def test_layout_check_finds_problems():
    fig = plt.figure()
    fig.text(0.5, 0.5, "first label")
    fig.text(0.51, 0.5, "second label")
    fig.text(0.98, 0.1, "clipped label")
    assert [p.split(":")[0] for p in layout.problems(fig)] == ["outside the canvas", "overlap"]


def test_caption_names_the_right_samples():
    order = data.load_npz("method_step_seed15.npz")["permutation"]
    assert f"row 1 meets the mask made from sample {order[0] + 1}" in STAGES[3][1]


def test_gif_frames_have_equal_length():
    from PIL import Image
    for file in sorted((data.ROOT / "docs" / "figures").glob("*.gif")):
        with Image.open(file) as gif:
            lengths = set()
            for k in range(gif.n_frames):
                gif.seek(k)
                lengths.add(gif.info["duration"])
        assert lengths == {50}, file.name


def test_masked_image_and_readable_text():
    image = np.array([[0.0, 1.0], [0.0, 1.0]])
    seen = colors.masked(image, [[1, 1], [0, 0]])
    np.testing.assert_allclose(seen[0], [[1, 1, 1], colors.to_rgb(colors.INK)])
    np.testing.assert_allclose(seen[1], [colors.to_rgb(colors.REMOVED)] * 2)
    shares = {r["optimal"] for r in data.load_csv("sweep_seeds0-14.csv")}  # in parameter_study
    for value in shares:
        color = colors.MASK_MAP(value)[:3]
        light, dark = sorted([colors.luminance(color),
                              colors.luminance(colors.readable_on(color))], reverse=True)
        assert (light + 0.05) / (dark + 0.05) >= 4.5


def test_epoch_bins_cover_all_epochs_once():
    np.testing.assert_array_equal(np.concatenate(epoch_bins(400)), np.arange(1, 401))


@pytest.mark.parametrize("name", ["convergence", "benchmarks", "ames_features"])
def test_figures_are_written(name, tmp_path):
    paths = ALL[name](tmp_path)
    assert [p.suffix for p in paths] == [".png", ".svg", ".pdf"]
    assert all(p.stat().st_size > 5000 for p in paths)


def test_ames_labels_cover_the_selection():
    assert set(data.load_json("ames_lambda20_summary.json")["names"]) == set(LABELS)


def test_readme_images_and_links_exist():
    import re
    root = Path(data.ROOT)
    for page_path in [root / "README.md", *sorted((root / "docs").glob("*.md"))]:
        content = page_path.read_text(encoding="utf-8")
        targets = re.findall(r'(?:src|srcset|href)="([^"]+)"|\]\(([^)\s]+)\)', content)
        for target in (a or b for a, b in targets):
            if not target.startswith(("http", "#", "mailto")):
                assert (page_path.parent / target.split("#")[0]).exists(), (page_path, target)


def test_data_files_are_documented():
    documented = (data.DATA / "README.md").read_text(encoding="utf-8")
    for file in data.DATA.iterdir():
        if file.suffix == ".npz":
            assert file.name in documented
