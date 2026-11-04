"""Parameter contracts for the retained ordinary interpolation architectures."""

from ...processing.schema import obj


def integer(value, description, minimum=1):
    return dict(type="integer", default=value, minimum=minimum, description=description)


def optional_integer(description):
    return dict(type=["integer", "null"], default=None, minimum=1, description=description)


def choice(value, values, description):
    return dict(type="string", default=value, enum=values, description=description)


def boolean(value, description):
    return dict(type="boolean", default=value, description=description)


CHANNELS = {
    "in_channels": integer(1, "Input waveform channels."),
    "out_channels": integer(1, "Direct prediction channels."),
}
ODD_KERNEL = {**integer(3, "Positive odd convolution kernel."), "not": {"multipleOf": 2}}
CAUNET_SCHEMA = obj(
    {
        **CHANNELS,
        "base_channels": integer(32, "First encoder width."),
        "depth": integer(3, "Number of pooling stages; spatial axes must be >= 2**depth.", 2),
        "ca_reduction_ratio": integer(
            16, "Coordinate-attention channel reduction; reduced width is at least one."
        ),
        "kernel_size": ODD_KERNEL,
    }
)
WRDL_SCHEMA = obj(
    {
        **CHANNELS,
        "encoder_channels": {
            "type": "array",
            "minItems": 2,
            "items": {"type": "integer", "minimum": 1},
            "default": [32, 64, 128, 256, 512],
            "description": "Stem and successive wavelet encoder widths.",
        },
        "bottleneck_channels": optional_integer(
            "Null selects last encoder width; explicit value must equal that width for the retained decoder."
        ),
        "bottleneck_blocks": integer(
            2, "Number of bottleneck residual blocks; zero bypasses them.", 0
        ),
        "bottleneck_ratio": integer(
            4, "Residual hidden-channel reduction, floored at one channel."
        ),
        "wavelet": choice("haar", ["haar"], "Fixed orthonormal Haar buffers."),
        "subband_order": choice(
            "ll_lh_hl_hh", ["ll_lh_hl_hh"], "Four subbands within each channel group."
        ),
        "output_activation": choice(
            "none", ["none", "sigmoid", "tanh"], "Final prediction activation."
        ),
    }
)
ANET_SCHEMA = obj(
    {
        **CHANNELS,
        "base_channels": integer(64, "First stride-two convolution width."),
        "scaling_factor": integer(
            2, "Number of stride-two downsampling stages, not a resize multiplier."
        ),
        "num_residual_blocks": integer(6, "Residual body block count."),
        "kernel_size": ODD_KERNEL,
        "attention_channels": optional_integer(
            "Null uses the full body width for query/key projections."
        ),
        "attention_scaling": choice("none", ["none", "sqrt_channel"], "Attention-logit scaling."),
        "upsample_mode": choice(
            "nearest_conv", ["nearest_conv", "transposed"], "Decoder upsampling implementation."
        ),
        "activation": choice(
            "relu", ["relu", "leaky_relu", "none"], "Internal convolution activation."
        ),
        "norm": choice(
            "batch",
            ["batch", "instance", "none"],
            "Internal normalization; instance has no affine or running state.",
        ),
        "conv_bias": boolean(
            True, "Bias in body convolutions; final and attention convolutions retain biases."
        ),
        "post_add_activation": boolean(True, "Apply activation after residual addition."),
        "attention_query_chunk_size": optional_integer(
            "Optional query chunking; does not alter parameters, but floating-point ordering may differ."
        ),
        "decoder_channels": {
            "type": ["array", "null"],
            "default": None,
            "minItems": 1,
            "items": {"type": "integer", "minimum": 1},
            "description": "Null halves body width each stage; explicit length must equal scaling_factor.",
        },
    }
)


CFUNET_SCHEMA = obj(
    {
        **CHANNELS,
        "base_channels": integer(22, "First encoder width of both U-Nets."),
        "num_levels": integer(4, "Pooling stages; each axis must be >= 2**num_levels.", 2),
        "upsample_mode": choice(
            "fourier_zero_padding",
            ["fourier_zero_padding", "bilinear", "nearest"],
            "Coarse-to-refine upsampling; Fourier requires even spatial axes.",
        ),
        "upsampler_scale_factor": integer(
            2,
            "Both-axis enlargement and matching final convolution stride; Fourier requires >= 2.",
            1,
        ),
        "use_fftshift": boolean(True, "Center Fourier spectrum before symmetric zero padding."),
        "fft_norm": choice(
            "backward", ["backward", "ortho", "forward"], "FFT/IFFT normalization in the upsampler."
        ),
        "amplitude_correction": choice(
            "scale", ["scale", "none"], "Apply retained FFT-dependent amplitude correction."
        ),
    }
)
