from dataclasses import fields
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import numpy as np
from seismic.api import import_data, open_dataset
from seismic.core.schema import schema_table
from seismic.data import records
from seismic.data.importers.schema import IMPORT_SCHEMA, SOURCE, HEADER, ORGANIZATIONS
from seismic.data.split.schema import SPLIT_SCHEMA
from seismic.data.selection import MIN_TRACES_SCHEMA
from seismic.processing.schema import PATCH_SCHEMA, NORMALIZE_SCHEMA
from seismic.processing.pipeline import (
    STEP_SCHEMA,
    GAIN_SCHEMA,
    CLIP_SCHEMA,
    NOISE_SCHEMA,
    TRACE_MASK_SCHEMA,
    FIRST_BREAK_LABEL_VALIDITY_SCHEMA,
    TARGET_SCHEMA,
)
from seismic.models.registry import (
    UNET_SCHEMA,
    DNCNN_SCHEMA,
    FBRESNET_SCHEMA,
    FFCNN_SCHEMA,
    SCRN_SCHEMA,
    SANET_SCHEMA,
    DFB_SCHEMA,
    PHYSICS_DNN_SCHEMA,
    DNNDAT_SCHEMA,
    SAGAN_SCHEMA,
    CAUNET_SCHEMA,
    WRDL_SCHEMA,
    ANET_SCHEMA,
    CFUNET_SCHEMA,
)
from seismic.models.first_break.schema import (
    DNCNN_SEG_SCHEMA,
    DSU_NET_SCHEMA,
    STUNET_SCHEMA,
    HUNET_MODEL_SCHEMA,
)
from seismic.training.components import (
    ADAM_SCHEMA,
    L1_SCHEMA,
    AFM_SCHEMA,
    ANET_LOSS_SCHEMA,
    WRDL_LOSS_SCHEMA,
    CFUNET_LOSS_SCHEMA,
    FOURIER_L1_SCHEMA,
    STEP_LR_SCHEMA,
    COSINE_SCHEMA,
    INPUT_SCHEMA,
    CONCAT_SCHEMA,
    KEY_SCHEMA,
    STRUCTURED_SCHEMA,
    OBSERVED_L1_SCHEMA,
    BCE_DICE_SCHEMA,
    HUNET_SCHEMA,
)
from seismic.config.resolver import EXPERIMENT_SCHEMA, RUNTIME_SCHEMA, TRAINER_SCHEMA, OUTPUT_SCHEMA
from seismic.experiments.collection_schema import COLLECTION_SCHEMA
from seismic.experiments.schema import (
    BATCH_SCHEMA,
    JOB_SCHEMA,
    TRAIN_SCHEMA as BATCH_TRAIN_SCHEMA,
    TEST_SCHEMA as BATCH_TEST_SCHEMA,
    PREDICT_SCHEMA,
    BATCH_RUNTIME_SCHEMA,
    PROFILE_SCHEMA,
)

from seismic.compat.selected_unet import REPLAY_SCHEMA, VARIANT_SCHEMAS, GPU_UNET_SCHEMA
from seismic.compat.selected_blending import (
    SCHEMA as BLENDING_REPLAY_SCHEMA,
    VARIANT_SCHEMAS as BLENDING_VARIANT_SCHEMAS,
)
from seismic.compat.selected_noise import SCHEMAS as NOISE_REPLAY_SCHEMAS
from seismic.compat.selected_ground_roll import SCHEMAS as PAIRED_REPLAY_SCHEMAS
from seismic.compat.selected_multiples import SCHEMAS as MULTIPLES_REPLAY_SCHEMAS
from seismic.compat.selected_interpolation import SCHEMAS as INTERPOLATION_REPLAY_SCHEMAS
from seismic.compat.selected_first_break import SCHEMAS as FIRST_BREAK_REPLAY_SCHEMAS
from seismic.inference.interpretation import WAVEFORM_SCHEMA, FIRST_BREAK_SCHEMA
from seismic.inference.testing import TEST_SCHEMA
from seismic.evaluation.components import WAVEFORM_EVALUATION_SCHEMA, FIRST_BREAK_EVALUATION_SCHEMA
from seismic.evaluation.full_waveform import FULL_WAVEFORM_SCHEMA

ROOT = Path(__file__).resolve().parents[1]


def tables():
    import_tables = {
        "Import": IMPORT_SCHEMA,
        "Source": SOURCE,
        "Header": HEADER,
        "Metadata": IMPORT_SCHEMA["properties"]["metadata"],
        **{"Organization: " + k: v for k, v in ORGANIZATIONS.items()},
    }

    def render(tables):
        return "\n\n".join(
            "### " + name + "\n\n" + schema_table(schema) for name, schema in tables.items()
        )

    return {
        "src/seismic/experiments/README.md": render(
            {
                "Result collection": COLLECTION_SCHEMA,
                "Batch plan": BATCH_SCHEMA,
                "Job": JOB_SCHEMA,
                "Train action": BATCH_TRAIN_SCHEMA,
                "Test action": BATCH_TEST_SCHEMA,
                "Predict action": PREDICT_SCHEMA,
                "Batch runtime": BATCH_RUNTIME_SCHEMA,
                "Machine profile": PROFILE_SCHEMA,
            }
        ),
        "src/seismic/data/selection/README.md": render({"Minimum traces": MIN_TRACES_SCHEMA}),
        "src/seismic/compat/README.md": render(
            {
                "selected_seg45_unet": REPLAY_SCHEMA,
                "selected_seg45_unet_historical_batch": GPU_UNET_SCHEMA,
                "selected_blending_unet": BLENDING_REPLAY_SCHEMA,
                **{
                    f"selected_blending_{name}": schema
                    for name, schema in BLENDING_VARIANT_SCHEMAS.items()
                },
                **{
                    f"selected_halfmile_{name}": schema
                    for name, schema in FIRST_BREAK_REPLAY_SCHEMAS.items()
                },
                **{f"selected_seg45_{name}": schema for name, schema in VARIANT_SCHEMAS.items()},
                **{
                    f"selected_seg45_{name.lower()}": schema
                    for name, schema in NOISE_REPLAY_SCHEMAS.items()
                },
                **{
                    f"selected_ground_roll_{name}": schema
                    for name, schema in PAIRED_REPLAY_SCHEMAS.items()
                },
                **{
                    f"selected_multiples_{name}": schema
                    for name, schema in MULTIPLES_REPLAY_SCHEMAS.items()
                },
                **{
                    f"selected_interpolation_{name}": schema
                    for name, schema in INTERPOLATION_REPLAY_SCHEMAS.items()
                },
            }
        ),
        "src/seismic/data/importers/README.md": render(import_tables),
        "src/seismic/data/split/README.md": render({"Split": SPLIT_SCHEMA}),
        "src/seismic/processing/README.md": render(
            {
                "Normalization": NORMALIZE_SCHEMA,
                "Patch": PATCH_SCHEMA,
                "Step": STEP_SCHEMA,
                "Time gain": GAIN_SCHEMA,
                "Clip": CLIP_SCHEMA,
                "Noise": NOISE_SCHEMA,
                "Trace mask": TRACE_MASK_SCHEMA,
                "First-break label validity": FIRST_BREAK_LABEL_VALIDITY_SCHEMA,
                "Target": TARGET_SCHEMA,
            }
        ),
        "src/seismic/models/README.md": render(
            {
                "U-Net / ResUNet / Attention UNet / UNet++ / Enhanced": UNET_SCHEMA,
                "DnCNN": DNCNN_SCHEMA,
                "FBResNet": FBRESNET_SCHEMA,
                "FFCNN": FFCNN_SCHEMA,
                "SCRN": SCRN_SCHEMA,
                "SANet": SANET_SCHEMA,
                "DFB-CNN": DFB_SCHEMA,
                "Physics DNN": PHYSICS_DNN_SCHEMA,
                "DNNDAT": DNNDAT_SCHEMA,
                "SAGAN": SAGAN_SCHEMA,
                "CAUNet": CAUNET_SCHEMA,
                "WRDL": WRDL_SCHEMA,
                "ANet": ANET_SCHEMA,
                "CFunet": CFUNET_SCHEMA,
                "First-break DnCNN-Seg": DNCNN_SEG_SCHEMA,
                "First-break DSU-Net": DSU_NET_SCHEMA,
                "First-break STUNet": STUNET_SCHEMA,
                "First-break HUNet": HUNET_MODEL_SCHEMA,
            }
        ),
        "src/seismic/training/README.md": render(
            {
                "Supervised": TRAINER_SCHEMA,
                "L1": L1_SCHEMA,
                "Hybrid MSE AFM": AFM_SCHEMA,
                "ANet SSIM L1 / ssim_l1": ANET_LOSS_SCHEMA,
                "WRDL SSIM Huber": WRDL_LOSS_SCHEMA,
                "cfunet_mse_fourier": CFUNET_LOSS_SCHEMA,
                "fourier_l1": FOURIER_L1_SCHEMA,
                "Adam and AdamW": ADAM_SCHEMA,
                "StepLR": STEP_LR_SCHEMA,
                "CosineLR": COSINE_SCHEMA,
                "Field mapping": INPUT_SCHEMA,
                "Channel concatenation": CONCAT_SCHEMA,
                "Key output": KEY_SCHEMA,
                "Structured output": STRUCTURED_SCHEMA,
                "Observed L1": OBSERVED_L1_SCHEMA,
                "BCE Dice": BCE_DICE_SCHEMA,
                "HUNet deep supervision": HUNET_SCHEMA,
            }
        ),
        "src/seismic/config/README.md": render(
            {
                "Experiment": EXPERIMENT_SCHEMA,
                "Runtime": RUNTIME_SCHEMA,
                **{
                    name: EXPERIMENT_SCHEMA["properties"][name]
                    for name in ("experiment", "task", "data", "inference", "evaluation")
                },
            }
        ),
        "src/seismic/inference/README.md": render(
            {
                "Test execution": TEST_SCHEMA,
                "Waveform interpretation": WAVEFORM_SCHEMA,
                "First-break interpretation": FIRST_BREAK_SCHEMA,
            }
        ),
        "src/seismic/evaluation/README.md": render(
            {
                "Waveform evaluation": WAVEFORM_EVALUATION_SCHEMA,
                "First-break evaluation": FIRST_BREAK_EVALUATION_SCHEMA,
                "Full waveform evaluation": FULL_WAVEFORM_SCHEMA,
            }
        ),
        "src/seismic/outputs/README.md": render(
            {
                "Writer display": OUTPUT_SCHEMA,
                "Training monitor": OUTPUT_SCHEMA["properties"]["training_monitor"],
            }
        ),
    }


def test_schema_docs_exact():
    for path, expected in tables().items():
        text = (ROOT / path).read_text()
        assert (
            "<!-- BEGIN GENERATED PARAMETERS -->\n"
            + expected
            + "\n<!-- END GENERATED PARAMETERS -->"
            in text
        )


def test_record_fields_documented():
    text = (ROOT / "src/seismic/data/README.md").read_text()
    for cls in (
        records.DatasetRef,
        records.GatherKey,
        records.FieldSpec,
        records.GatherRecord,
        records.SampleRef,
    ):
        assert cls.__name__ in text
        for f in fields(cls):
            assert f.name + ":" in text


def test_installation_examples_and_no_legacy_runtime(tmp_path):
    assert importlib.metadata.version("seismic-benchmark-next") == "0.1.0"
    x = np.arange(12 * 3 * 4, dtype="float32").reshape(12, 3, 4)
    np.save(tmp_path / "source.npy", x)
    result = import_data(
        ROOT / "configs/import_array.yaml",
        runtime={"sources": {"input": tmp_path / "source.npy"}, "output": tmp_path / "out.h5"},
    )
    with open_dataset(result.dataset) as store:
        np.testing.assert_array_equal(store.read(store.keys[0]).fields["input"], x[0])
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text()
        assert "seismic-benchmark-unified" not in text
        assert "sys.path" not in text
    for name in ("import_data", "update_metadata"):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / (name + ".py")), "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr


def test_all_public_packages_have_owners():
    for init in (ROOT / "src/seismic").rglob("__init__.py"):
        assert (init.parent / "README.md").is_file(), init.parent


def test_model_schema_defaults_match_constructor():
    import inspect
    from seismic.models.common import UNet, DnCNN, ResUNet, AttentionUNet, UNetPlusPlus

    for cls, schema in (
        (UNet, UNET_SCHEMA),
        (DnCNN, DNCNN_SCHEMA),
        (ResUNet, UNET_SCHEMA),
        (AttentionUNet, UNET_SCHEMA),
        (UNetPlusPlus, UNET_SCHEMA),
    ):
        parameters = inspect.signature(cls.__init__).parameters
        assert set(parameters) - {"self"} == set(schema["properties"])
        for name, prop in schema["properties"].items():
            assert parameters[name].default == prop["default"]
            assert prop["type"] == "integer"


def test_data_api_does_not_import_training_dependencies():
    code = """import builtins
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name.split('.')[0] in {'torch','matplotlib'}:raise AssertionError('data API imported '+name)
    return original(name,*args,**kwargs)
builtins.__import__=checked
from seismic.api import import_data,open_dataset,split_dataset
"""
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_training_contract_records_documented():
    from seismic.training._contracts import ForwardResult, LossContext, LossResult, LossTerm

    text = (ROOT / "src/seismic/training/README.md").read_text()
    for cls in (ForwardResult, LossContext, LossResult, LossTerm):
        assert cls.__name__ in text
        for item in fields(cls):
            assert "`" + item.name + "`" in text
