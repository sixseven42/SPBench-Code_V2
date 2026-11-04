"""Pinned paired ground-roll artifacts; ordinary training remains train-only fitted."""

from copy import deepcopy

from .selected_unet import REGISTRY, DESCRIPTIONS, _default_pinned_hashes, canonical_parameters

PROTOCOLS = {
    "sanet": {
        "checkpoint_sha256": "321461449ece3a1744c456905efc773e7f0411fa728428122ac7f260784a916f",
        "embedded_config_sha256": "b331d6486ed1d1c61847a6d7a5105628b12d25e0f2490c534cf4fca7f7c17ad9",
        "checkpoint_epoch": 198,
        "model": {
            "name": "sanet",
            "params": {
                "in_channels": 1,
                "out_channels": 1,
                "base_channels": 32,
                "num_blocks": 8,
                "kernel_sizes": [3, 5, 7],
            },
        },
        "preparation": "paired_loaded_source",
        "source_hashes": {
            "input": "f997724d8895192615c0620677d4bd05551f7f5222ce4e8fec5c2eea58fc63d3",
            "target": "0af5249a9cdc3a6b8105caa19c0047c78afbf4ed2b03a13da88545d7273433d3",
        },
        "source_fields": {"input": "input", "noise": "target"},
        "source_gathers": 1809,
        "gather_shape": [201, 625],
        "source_dt_seconds": 0.008,
        "legacy_evaluation_dt": 0.002,
        "split": {
            "unit": "field_group",
            "group_fields": ["ffid"],
            "assignment": "explicit",
            "members": {"train": [0, 1, 2, 3, 4, 5, 6], "validation": [7], "test": [8]},
        },
        "test_ffid": 13,
        "test_gathers": 201,
        "test_start_gather": 1608,
        "normalization": {
            "method": "max_abs",
            "scope": "global",
            "epsilon": 1e-08,
            "state_source": "input",
            "fit_population": "loaded_source",
            "expected_max_abs": 1.9999990463256836,
        },
        "patch": {"size": [128, 256], "overlap": 0.5},
        "accumulator_dtype": "float32",
        "batch_population": "ordered_test_patches",
        "metric_domain": "input_normalized_clean_after_noise_overlap",
        "metrics": ["snr", "psnr", "ssim", "mae", "mse", "rmse"],
        "metric_params": {
            "psnr_peak": 1.0,
            "ssim_data_range": 2.0,
            "eps": 1e-12,
            "ssim_window_size": 11,
            "ssim_sigma": 1.5,
        },
        "binned_params": {
            "eb_enabled": True,
            "eb_bins": [[5, 20], [20, 40], [40, 70], [70, 100]],
            "eb_smooth_sigma": 1.0,
            "fb_enabled": True,
            "fb_rel_threshold": 0.001,
            "fb_band_ratios": [0.2, 0.3, 0.3, 0.2],
            "fb_band_names": ["low", "mid", "high", "very_high"],
            "fb_taper_width": None,
            "eps": 1e-08,
        },
        "frozen_record_sha256": "f3cebc58129ac5da3f0ad9fe2c42b4f9884fb251341d5d84828c3c6e9ca05f40",
    },
    "enhanced_atten_unet": {
        "checkpoint_sha256": "9624ff6fc77094d0b00b5c88ec1ceaef145b607760cf082dafc451d631c72acd",
        "embedded_config_sha256": "fbf0d058b36f6bbfd55257e37d07df8bd2f5ffa56e67f36303368b0785f40fec",
        "checkpoint_epoch": 193,
        "model": {
            "name": "enhanced_atten_unet",
            "params": {"in_channels": 1, "out_channels": 1, "base_channels": 32, "depth": 4},
        },
        "preparation": "paired_loaded_source",
        "source_hashes": {
            "input": "f997724d8895192615c0620677d4bd05551f7f5222ce4e8fec5c2eea58fc63d3",
            "target": "0af5249a9cdc3a6b8105caa19c0047c78afbf4ed2b03a13da88545d7273433d3",
        },
        "source_fields": {"input": "input", "noise": "target"},
        "source_gathers": 1809,
        "gather_shape": [201, 625],
        "source_dt_seconds": 0.008,
        "legacy_evaluation_dt": 0.002,
        "split": {
            "unit": "field_group",
            "group_fields": ["ffid"],
            "assignment": "explicit",
            "members": {"train": [0, 1, 2, 3, 4, 5, 6], "validation": [7], "test": [8]},
        },
        "test_ffid": 13,
        "test_gathers": 201,
        "test_start_gather": 1608,
        "normalization": {
            "method": "max_abs",
            "scope": "global",
            "epsilon": 1e-08,
            "state_source": "input",
            "fit_population": "loaded_source",
            "expected_max_abs": 1.9999990463256836,
        },
        "patch": {"size": [128, 256], "overlap": 0.5},
        "accumulator_dtype": "float32",
        "batch_population": "ordered_test_patches",
        "metric_domain": "input_normalized_clean_after_noise_overlap",
        "metrics": ["snr", "psnr", "ssim", "mae", "mse", "rmse"],
        "metric_params": {
            "psnr_peak": 1.0,
            "ssim_data_range": 2.0,
            "eps": 1e-12,
            "ssim_window_size": 11,
            "ssim_sigma": 1.5,
        },
        "binned_params": {
            "eb_enabled": True,
            "eb_bins": [[5, 20], [20, 40], [40, 70], [70, 100]],
            "eb_smooth_sigma": 1.0,
            "fb_enabled": True,
            "fb_rel_threshold": 0.001,
            "fb_band_ratios": [0.2, 0.3, 0.3, 0.2],
            "fb_band_names": ["low", "mid", "high", "very_high"],
            "fb_taper_width": None,
            "eps": 1e-08,
        },
        "frozen_record_sha256": "054b852eb322ed88eed683989b0a67be6c45170bc733c03f5deb0fd12aef02b4",
    },
}

# Audited level1.0/seed42 baseline artifacts; scientific handling is shared.
BASELINE_ARTIFACTS = {
    "unet": {
        "checkpoint_sha256": "31c82ba8305335bfebbca10f20482a63be9bda8fbc8c3d65e6920595cd1f8aed",
        "embedded_config_sha256": "98f2938142ef59bd14a0766af7c67711a8953981092fcaff6858b9874f245ff6",
        "model": {
            "name": "unet",
            "params": {"in_channels": 1, "out_channels": 1, "base_channels": 32, "depth": 4},
        },
        "frozen_record_sha256": "0966864ff36bc8cb9af30a275309cb1af68321495ab95ff2deb93c73178370e8",
        "checkpoint_epoch": 199,
        "batch_size": 32,
    },
    "dncnn": {
        "checkpoint_sha256": "9d90689ec292dfea2232f8c06b21877e9f94a886357368ba712874d83c64b9d5",
        "embedded_config_sha256": "53df6ceaa194d1ef8c74f7becd8835cd3ba38ca1be8a6229420579b14ea36903",
        "model": {
            "name": "dncnn",
            "params": {
                "in_channels": 1,
                "out_channels": 1,
                "depth": 17,
                "base_channels": 32,
                "kernel_size": 3,
            },
        },
        "frozen_record_sha256": "26e4f8c5bc6a0168884505b6468026d03d4f1461e9acce7f9b863cf7ea21a52c",
        "checkpoint_epoch": 199,
        "batch_size": 32,
    },
    "res_unet": {
        "checkpoint_sha256": "312b571bb59826f38cab1bd660d58a6ca60f8a73fb89f29fae4a10646537b0b3",
        "embedded_config_sha256": "90576cbc2e520f5b0191ae4db1f63269a095a6e13ea5b400725f1e7ecc3cf79c",
        "model": {
            "name": "res_unet",
            "params": {"in_channels": 1, "out_channels": 1, "base_channels": 32, "depth": 4},
        },
        "frozen_record_sha256": "e877c9bb7ddf5dec2ce8bb328e2e49337a574829ebb460e679de7e6493960d11",
        "checkpoint_epoch": 115,
        "batch_size": 32,
    },
    "atten_unet": {
        "checkpoint_sha256": "0d4768849dd513e394d7025a27701f7626fbea5e44ef604ea6374ce44801579e",
        "embedded_config_sha256": "eb7eb5f77d5b85fda2bbe39e21927d8ab14164b89fe2c1dcbc30d5aaad862d34",
        "model": {
            "name": "atten_unet",
            "params": {"in_channels": 1, "out_channels": 1, "base_channels": 32, "depth": 4},
        },
        "frozen_record_sha256": "227108240d9b6048e121adc29d25e4a9d3cf0139d7959989c3a29d2daaa7ecf5",
        "checkpoint_epoch": 108,
        "batch_size": 128,
    },
}
for _name, _artifact in BASELINE_ARTIFACTS.items():
    PROTOCOLS[_name] = {**deepcopy(PROTOCOLS["sanet"]), **deepcopy(_artifact)}

SOURCE_FILES = {
    "input": "SEGC3_shots1_9_noisy_1.0.sgy",
    "target": "SEGC3_shots1_9_noise_1.0.sgy",
}


SCHEMAS = {}
for _name, _protocol in PROTOCOLS.items():
    _descriptions = {
        "preparation": "Existing paired observations, with explicit historical loaded-source normalization.",
        "source_hashes": "Exact SEG-Y byte identities for every required paired field.",
        "source_fields": "Input/noise role to stored field mapping.",
        "normalization": "Historical input maximum over all source members, verified against the pinned value.",
        "checkpoint_epoch": "Exact epoch in the retained artifact.",
        "batch_population": "Historical patches ordered across gather boundaries.",
        "frozen_record_sha256": "Frozen corrected clean-domain evaluation JSON; comparison checks this digest.",
    }
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            k: {"const": v, "description": _descriptions.get(k, DESCRIPTIONS.get(k))}
            for k, v in _protocol.items()
        },
        "required": list(_protocol),
    }
    _default_pinned_hashes(schema, _protocol)
    schema["properties"]["source_files"] = {
        "const": SOURCE_FILES,
        "description": "Readable original SEG-Y filenames; not filesystem paths. Validated aliases resolve to the pinned source hashes without changing execution identity.",
    }
    schema["properties"]["batch_size"] = {
        "type": "integer",
        "const": _protocol.get("batch_size", 32),
        "default": _protocol.get("batch_size", 32),
        "description": "Fixed retained cross-gather batch; changing it requires a distinct numerical protocol.",
    }
    REGISTRY.register("replay", f"selected_ground_roll_{_name}", schema, canonical_parameters)
    SCHEMAS[_name] = schema
