"""Executable Chinese tutorial contracts and schema/reference coverage."""

import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from seismic.api import open_dataset
from seismic.outputs import read_predictions
from seismic.training._contracts import LossContext

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ROOT / "docs"


def run(*args, success=True):
    commands = {
        "scripts/train.py": "seismic-train",
        "scripts/test.py": "seismic-test",
        "scripts/infer.py": "seismic-predict",
        "scripts/batch.py": "seismic-batch",
        "scripts/collect.py": "seismic-collect",
    }
    command = (
        [str(Path(sys.executable).parent / commands[args[0]]), *map(str, args[1:])]
        if args[0] in commands
        else [sys.executable, *map(str, args)]
    )
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    if success:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0
    return result


@pytest.fixture(scope="module")
def tutorial(tmp_path_factory):
    root = tmp_path_factory.mktemp("guide") / "tutorial"
    run("examples/tutorial/prepare.py", "--output", root)
    return root


def test_reference_generated_and_nested_coverage():
    generator = runpy.run_path(str(ROOT / "scripts/generate_guide_reference.py"))
    for path, expected in generator["render"]().items():
        assert (GUIDES / path).read_text() == expected
    entries = generator["catalog"]()
    assert len([name for name in entries if name.startswith("model.")]) == 25
    coverage = json.loads((GUIDES / "reference/coverage.json").read_text())
    paths = {row["component"] + "." + row["path"] for row in coverage["parameters"]}
    assert "import.sources.<名称>.validity_of" in paths
    assert "experiment.data.roles" in paths
    assert any("batch_runtime.profiles.<名称>." in path for path in paths)
    run("scripts/generate_guide_reference.py", "--check")


def test_guide_local_links():
    paths = list(GUIDES.rglob("*.md")) + [ROOT / "examples/tutorial/README.md"]
    for path in paths:
        for target in re.findall(r"\[[^\]\n]*\]\(([^)\s]+)\)", path.read_text()):
            if target.startswith(("http:", "https:", "mailto:")):
                continue
            filename = target.split("#", 1)[0]
            assert (path.parent / filename).exists(), (path, target)


def test_prepared_data_contract_and_repeat_refusal(tutorial):
    with open_dataset(tutorial / "paired_clean.h5") as store:
        assert len(store.keys) == 4
        record = store.read(store.keys[0])
        assert record.fields["input"].shape == (32, 32)
        assert record.fields["input"].dtype == np.float32
        assert record.specs["target"].meaning == "clean"
        assert record.sampling["dt_seconds"] == 0.002
    with open_dataset(tutorial / "masked.h5") as store:
        record = store.read(store.keys[0])
        assert set(np.unique(record.fields["observed"])) == {0, 1}
        assert (record.fields["input"][record.fields["observed"] == 0] == 0).all()
    run("examples/tutorial/prepare.py", "--output", tutorial, success=False)


def verify_waveform_mse(result_root, source):
    results = list(read_predictions(result_root / "predictions.h5"))
    with open_dataset(source) as store:
        expected = []
        for result in results:
            original = store.read(result.source_key)
            reference = original.fields["target"]
            valid = result.coverage & result.prediction_valid
            expected.append(float(np.mean((result.prediction[valid] - reference[valid]) ** 2)))
    metrics = json.loads((result_root / "metrics.json").read_text())
    return metrics, expected


def test_quickstart_cli_resume_and_batch(tutorial):
    run(
        "scripts/train.py",
        "examples/tutorial/experiment.yaml",
        "--runtime",
        tutorial / "train-runtime.yaml",
    )
    train = tutorial / "train"
    run(
        "scripts/test.py",
        train / "best.pt",
        "--manifest",
        train / "split_manifest.json",
        "--preparation",
        "existing",
        "--runtime",
        tutorial / "test-runtime.yaml",
    )
    run(
        "scripts/infer.py",
        train / "best.pt",
        tutorial / "external.h5",
        "--runtime",
        tutorial / "predict-runtime.yaml",
    )
    run(
        "scripts/test.py",
        train / "best.pt",
        "--source",
        tutorial / "paired_clean.h5",
        "--preparation",
        "existing",
        "--runtime",
        tutorial / "external_test-runtime.yaml",
    )
    assert len(list(read_predictions(tutorial / "test/predictions.h5"))) == 1
    assert len(list(read_predictions(tutorial / "external_test/predictions.h5"))) == 4
    run(
        "scripts/collect.py",
        train,
        tutorial / "test",
        tutorial / "predict",
        "--output-dir",
        tutorial.parent / "report",
    )
    rows = json.loads((tutorial.parent / "report/results.json").read_text())["rows"]
    assert len(rows) == 3
    prediction = next(row for row in rows if row["action"] == "predict")
    assert prediction["evaluation_status"] == "not_applicable"
    test = next(row for row in rows if row["action"] == "test")
    _, expected = verify_waveform_mse(tutorial / "test", tutorial / "paired_clean.h5")
    assert test["metrics"]["mse"] == pytest.approx(np.mean(expected), rel=1e-12)
    config = yaml.safe_load((ROOT / "examples/tutorial/experiment.yaml").read_text())
    config["trainer"]["params"]["epochs"] = 2
    runtime = yaml.safe_load((tutorial / "train-runtime.yaml").read_text())
    runtime.update(output_dir=str(tutorial / "resume"), resume=str(train / "epoch_0000.pt"))
    for name, value in [("resume-experiment", config), ("resume-runtime", runtime)]:
        (tutorial / (name + ".yaml")).write_text(yaml.safe_dump(value))
    run(
        "scripts/train.py",
        tutorial / "resume-experiment.yaml",
        "--runtime",
        tutorial / "resume-runtime.yaml",
    )
    history = json.loads((tutorial / "resume/history.json").read_text())
    assert [row["epoch"] for row in history] == [0, 1]
    run(
        "scripts/batch.py",
        "configs/batch/two_seeds.yaml",
        "--runtime",
        tutorial / "batch-runtime.yaml",
    )
    before = json.loads((tutorial / "batch/state.json").read_text())["jobs"]
    run(
        "scripts/batch.py",
        "configs/batch/two_seeds.yaml",
        "--runtime",
        tutorial / "batch-runtime.yaml",
    )
    assert json.loads((tutorial / "batch/state.json").read_text())["jobs"] == before
    run("scripts/collect.py", tutorial / "batch", "--output-dir", tutorial.parent / "batch-report")
    assert len(json.loads((tutorial.parent / "batch-report/results.json").read_text())["rows"]) == 4


@pytest.mark.parametrize(
    "task,config,preparation",
    [
        ("random_noise", "examples/tutorial/random_noise.yaml", "synthetic"),
        ("interpolation", "examples/tutorial/interpolation.yaml", "synthetic"),
        ("blending", "examples/tutorial/blending.yaml", "existing"),
        ("ground_roll", "examples/tutorial/ground_roll.yaml", "existing"),
        ("multiples", "examples/tutorial/multiples.yaml", "existing"),
        ("first_break", "examples/tutorial/first_break.yaml", "existing"),
        ("cfunet", "examples/tutorial/interpolation_cfunet.yaml", "synthetic"),
    ],
)
def test_task_teaching_commands(tutorial, task, config, preparation):
    run(
        "scripts/train.py",
        config,
        "--runtime",
        tutorial / f"{task}-train-runtime.yaml",
    )
    train = tutorial / task / "train"
    run(
        "scripts/test.py",
        train / "best.pt",
        "--manifest",
        train / "split_manifest.json",
        "--preparation",
        preparation,
        "--runtime",
        tutorial / f"{task}-test-runtime.yaml",
    )
    source = tutorial / ("masked.h5" if task in {"interpolation", "cfunet"} else "external.h5")
    run(
        "scripts/infer.py",
        train / "best.pt",
        source,
        "--runtime",
        tutorial / f"{task}-predict-runtime.yaml",
    )
    test_records = list(read_predictions(tutorial / task / "test/predictions.h5"))
    assert len(test_records) == 1
    assert test_records[0].prediction.shape == (32, 32)
    assert test_records[0].coverage.all()
    if task == "first_break":
        assert set(test_records[0].additional) == {"pick_sample", "pick_time_seconds"}
    prediction = json.loads((tutorial / task / "predict/metrics.json").read_text())
    assert prediction["status"] == "not_applicable"


def test_extension_gradient_log_inverse_and_strict_state():
    demo = runpy.run_path(str(ROOT / "examples/tutorial/extensions.py"))
    model = demo["TutorialAffine"]()
    x = torch.tensor([[[[2.0, 3.0]]]])
    valid = torch.tensor([[[[True, False]]]])
    context = LossContext(
        model(x),
        {},
        {"target": torch.tensor([[[[1.0, float("nan")]]]])},
        torch.ones_like(valid),
        {"target": valid},
    )
    result = demo["scaled_mse"](context, coefficient=2)
    assert result.objective.item() == 2
    term = result.terms["scaled_mse"]
    assert term.weight * term.numerator / term.denominator == 2
    result.objective.backward()
    assert model.gain.grad.item() == 8
    assert model.bias.grad.item() == 4
    with pytest.raises(RuntimeError):
        model.load_state_dict({"gain": model.gain}, strict=True)
    other = demo["TutorialAffine"]()
    other.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(other(x), model(x), rtol=0, atol=0)
    scale = demo["TutorialScale"]({"factor": 2, "apply_to": ["input", "target"]})
    original = np.array([[1, -2]], dtype="float32")
    view = SimpleNamespace(
        fields={"input": original.copy()}, structural=np.ones_like(original, dtype=bool), states={}
    )
    scale.apply(view, pipeline=None, step={"id": "scale"}, stage="predict", state=None)
    np.testing.assert_array_equal(
        scale.inverse(view.fields["input"], view.states["scale"], ref=None, kind="signal"), original
    )


def test_extension_registered_cli_and_original_amplitude(tutorial):
    prefix = ("-m", "examples.tutorial.run_extension")
    run(
        *prefix,
        "train",
        "examples/tutorial/extension.yaml",
        "--runtime",
        tutorial / "extension-train-runtime.yaml",
    )
    train = tutorial / "extension/train"
    run(
        *prefix,
        "test",
        train / "best.pt",
        "--manifest",
        train / "split_manifest.json",
        "--preparation",
        "existing",
        "--runtime",
        tutorial / "extension-test-runtime.yaml",
    )
    run(
        *prefix,
        "predict",
        train / "best.pt",
        tutorial / "external.h5",
        "--runtime",
        tutorial / "extension-predict-runtime.yaml",
    )
    checkpoint = torch.load(train / "best.pt", weights_only=True)
    # Inspect state in a newly registered process; compare against a closed-form
    # original-amplitude prediction outside the framework inverse path.
    state = checkpoint["model"]
    gain, bias = float(state["gain"]), float(state["bias"])
    with open_dataset(tutorial / "external.h5") as store:
        original = store.read(store.keys[0]).fields["input"]
    expected = gain * original + bias * np.max(np.abs(original)) / 2
    actual = next(read_predictions(tutorial / "extension/predict/predictions.h5"))
    np.testing.assert_allclose(actual.prediction, expected, rtol=3e-6, atol=1e-7)
    runtime = yaml.safe_load((tutorial / "extension-predict-runtime.yaml").read_text())
    runtime["output_dir"] = str(tutorial / "extension/unregistered")
    (tutorial / "unregistered-runtime.yaml").write_text(yaml.safe_dump(runtime))
    failure = run(
        "scripts/infer.py",
        train / "best.pt",
        tutorial / "external.h5",
        "--runtime",
        tutorial / "unregistered-runtime.yaml",
        success=False,
    )
    assert "register" in failure.stderr


def test_component_selection_fragments_resolve():
    from seismic.training.components import REGISTRY as training
    from seismic.processing.pipeline import REGISTRY as processing
    from seismic.evaluation.components import REGISTRY as evaluation

    snippets = re.findall(r"```yaml\n(.*?)```", (GUIDES / "components.md").read_text(), re.S)
    assert len(snippets) == 7
    for snippet in snippets:
        value = yaml.safe_load(snippet)
        for family, block in value.items():
            if family == "data_pipeline":
                for step in block:
                    processing.resolve(
                        "processing", {"name": step["name"], "params": step["params"]}
                    )
            else:
                registry = evaluation if family == "evaluation" else training
                registry.resolve(family, block)
