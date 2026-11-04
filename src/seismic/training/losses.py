"""Shared valid-element losses, including correct global DDP reduction."""

import torch
import torch.distributed as dist
from ._contracts import LossDefinition, LossResult, LossTerm


def masked_mse(prediction, target, structural, label_validity):
    if (
        prediction.shape != target.shape
        or structural.shape != target.shape
        or label_validity.shape != target.shape
    ):
        raise ValueError("Prediction/target/structural/label validity shapes must agree exactly")
    if structural.dtype != torch.bool or label_validity.dtype != torch.bool:
        raise ValueError("Validity masks must be boolean; observed masks are separate model fields")
    valid = structural & label_validity
    # Select before subtracting: invalid NaN targets must never enter autograd.
    values = prediction[valid] - target[valid]
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    local_sum = values.square().sum()
    finite = (torch.isfinite(values).all() & torch.isfinite(local_sum)).to(dtype=torch.int32)
    if world > 1:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise ValueError("Valid loss elements contain nonfinite values")
    count = valid.sum().to(dtype=torch.float64)
    if world > 1:
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
    if count.item() == 0:
        return None, 0, 0.0
    # DDP averages rank gradients; multiplying local loss by world recovers
    # the global valid-element mean after that average, even on empty ranks.
    loss = local_sum * (world / count.to(dtype=local_sum.dtype))
    numerator = local_sum.detach().double()
    if world > 1:
        dist.all_reduce(numerator, op=dist.ReduceOp.SUM)
    return loss, int(count.item()), float(numerator.item())


def supervised_population(fields, structural, validity, params):
    target = fields["target"]
    labels = validity.get("target")
    if labels is None or structural.dtype != torch.bool or labels.dtype != torch.bool:
        raise ValueError("Loss requires boolean structural and target label_validity masks")
    if structural.shape != target.shape or labels.shape != target.shape:
        raise ValueError("Target/structural/label validity shapes must agree exactly")
    return structural & labels


def observed_population(fields, structural, validity, params):
    valid = supervised_population(fields, structural, validity, params)
    observed = fields["observed"]
    if observed.shape != valid.shape or not ((observed == 0) | (observed == 1)).all():
        raise ValueError("Observed mask must match target shape and contain only 0/1 (1=observed)")
    return valid & observed.bool()


def checked_prediction(prediction, target, valid):
    if (
        prediction.shape != target.shape
        or prediction.device != target.device
        or prediction.dtype != target.dtype
    ):
        raise ValueError("Prediction/target shape, dtype and device must agree exactly")
    if not torch.isfinite(prediction[valid]).all() or not torch.isfinite(target[valid]).all():
        raise ValueError("Valid loss elements contain nonfinite values")


def mse_objective(context):
    loss, count, numerator = masked_mse(
        context.prediction,
        context.fields["target"],
        context.structural,
        context.label_validity["target"],
    )
    return LossResult(loss, {"mse": LossTerm(numerator, count, "valid_elements")})


def l1_objective(context, *, reduction="mean"):
    if reduction != "mean":
        raise ValueError("L1 supports the valid-element mean; choose reduction=mean")
    valid = supervised_population(context.fields, context.structural, context.label_validity, {})
    target = context.fields["target"]
    checked_prediction(context.prediction, target, valid)
    count = int(valid.sum())
    if not count:
        return LossResult(None, {})
    values = context.prediction[valid] - target[valid]
    numerator = values.abs().sum()
    if not torch.isfinite(numerator):
        raise ValueError("Valid L1 errors overflow; rescale inputs or use a wider dtype")
    return LossResult(
        numerator / count,
        {"l1": LossTerm(float(numerator.detach()), count, "valid_elements")},
    )


def observed_l1_objective(context, *, eps):
    valid = observed_population(context.fields, context.structural, context.label_validity, {})
    target = context.fields["target"]
    checked_prediction(context.prediction, target, valid)
    count = int(valid.sum())
    if not count:
        return LossResult(None, {})
    numerator = (context.prediction[valid] - target[valid]).abs().sum()
    return LossResult(
        numerator / max(count, eps),
        {
            "observed_l1": LossTerm(
                float(numerator.detach()), count, "observed_valid_elements", minimum=eps
            )
        },
    )


def validate_bce_dice(params):
    if params["bce_weight"] + params["dice_weight"] <= 0:
        raise ValueError("BCE/Dice requires a positive bce_weight or dice_weight")


def bce_dice_parts(
    prediction,
    target,
    valid,
    *,
    bce_weight,
    dice_weight,
    smooth,
    pos_weight,
    prefix,
    coefficient=1.0,
):
    checked_prediction(prediction, target, valid)
    if ((target[valid] < 0) | (target[valid] > 1)).any():
        raise ValueError(
            "BCE/Dice valid targets must be in [0,1]; supply explicit label_validity for ignored labels"
        )
    terms = {}
    objective = prediction.new_zeros(())
    count = int(valid.sum())
    if bce_weight:
        pw = None if pos_weight is None else prediction.new_tensor(pos_weight)
        numerator = torch.nn.functional.binary_cross_entropy_with_logits(
            prediction[valid], target[valid], pos_weight=pw, reduction="sum"
        )
        objective = objective + coefficient * bce_weight * numerator / count
        terms[prefix + "bce"] = LossTerm(
            float(numerator.detach()), count, "valid_elements", coefficient * bce_weight
        )
    if dice_weight:
        # Mask before sigmoid/multiplication: invalid NaNs must not enter autograd.
        probability = torch.sigmoid(prediction.masked_fill(~valid, 0)).masked_fill(~valid, 0)
        clean_target = target.masked_fill(~valid, 0)
        dims = tuple(range(1, prediction.ndim))
        samples = valid.sum(dim=dims) > 0
        intersection = (probability * clean_target).sum(dim=dims)
        denominator = probability.sum(dim=dims) + clean_target.sum(dim=dims)
        dice = (2 * intersection + smooth) / (denominator + smooth)
        numerator = (1 - dice[samples]).sum()
        sample_count = int(samples.sum())
        objective = objective + coefficient * dice_weight * numerator / sample_count
        terms[prefix + "dice"] = LossTerm(
            float(numerator.detach()), sample_count, "valid_samples", coefficient * dice_weight
        )
    return objective, terms


def bce_dice_objective(context, *, bce_weight, dice_weight, smooth, pos_weight, side_weight=0.0):
    params = dict(
        bce_weight=bce_weight, dice_weight=dice_weight, smooth=smooth, pos_weight=pos_weight
    )
    validate_bce_dice(params)
    valid = supervised_population(
        context.fields, context.structural, context.label_validity, params
    )
    if not valid.any():
        return LossResult(None, {})
    target = context.fields["target"]
    objective, terms = bce_dice_parts(
        context.prediction, target, valid, prefix="primary/", **params
    )
    if side_weight:
        sides = context.auxiliary["sides"]
        if not isinstance(sides, (tuple, list)) or not sides:
            raise ValueError("Deep supervision requires a nonempty sides Tensor sequence")
        for i, side in enumerate(sides):
            value, parts = bce_dice_parts(
                side, target, valid, prefix=f"side_{i}/", coefficient=side_weight, **params
            )
            objective = objective + value
            terms.update(parts)
    return LossResult(objective, terms)


MSE = LossDefinition(mse_objective, fields=("target",), population=supervised_population)
L1 = LossDefinition(l1_objective, fields=("target",), population=supervised_population)
OBSERVED_L1 = LossDefinition(
    observed_l1_objective, fields=("target", "observed"), population=observed_population
)
BCE_DICE = LossDefinition(
    bce_dice_objective,
    fields=("target",),
    population=supervised_population,
    validate=validate_bce_dice,
)
HUNET = LossDefinition(
    bce_dice_objective,
    fields=("target",),
    population=supervised_population,
    auxiliary=lambda p: ("sides",) if p["side_weight"] else (),
    validate=validate_bce_dice,
)


def complete_spectral_population(fields, structural, validity, params):
    valid = supervised_population(fields, structural, validity, params)
    if valid.ndim != 4 or not valid.numel() or not valid.all():
        raise ValueError(
            "AFM requires nonempty BCHW patches with complete structural and label validity; "
            "use fully covered patches or choose a loss with an explicit masked population"
        )
    if not torch.isfinite(fields["target"]).all():
        raise ValueError("AFM requires finite complete target patches")
    return valid


def hybrid_mse_afm_objective(context, *, lambda_afm=0.1, eps=1e-3):
    valid = complete_spectral_population(
        context.fields, context.structural, context.label_validity, {}
    )
    prediction, target = context.prediction, context.fields["target"]
    checked_prediction(prediction, target, valid)
    mse = torch.nn.functional.mse_loss(prediction, target)
    pred_mag = torch.abs(torch.fft.rfft2(prediction, dim=(-2, -1)))
    targ_mag = torch.abs(torch.fft.rfft2(target, dim=(-2, -1)))
    diff = torch.abs(pred_mag - targ_mag)
    safe_mag = torch.clamp(targ_mag, min=eps)
    weight = (1.0 / safe_mag) * (1.0 + diff / safe_mag)
    weight = weight / (weight.mean().detach() + 1e-8)
    afm = torch.mean(weight * diff)
    objective = mse + lambda_afm * afm
    if not torch.isfinite(objective):
        raise ValueError("AFM objective overflow; rescale data or increase numerical precision")
    return LossResult(
        objective,
        {
            "mse": LossTerm(float(mse.detach()) * target.numel(), target.numel(), "valid_elements"),
            "afm": LossTerm(float(afm.detach()), 1, "complete_patch_batches", lambda_afm),
        },
    )


HYBRID_MSE_AFM = LossDefinition(
    hybrid_mse_afm_objective, fields=("target",), population=complete_spectral_population
)


def complete_ssim_population(fields, structural, validity, params):
    valid = supervised_population(fields, structural, validity, params)
    if valid.ndim != 4 or not valid.numel() or not valid.all():
        raise ValueError(
            "SSIM composites require complete BCHW structural and target validity; "
            "input missing traces are allowed, incomplete labels or padded patches are not"
        )
    if not torch.isfinite(fields["target"]).all():
        raise ValueError("SSIM composites require finite complete target patches")
    return valid


def ssim_l1_objective(context, **params):
    from ._ssim_kernels import ANetSSIML1Loss

    valid = complete_ssim_population(
        context.fields, context.structural, context.label_validity, params
    )
    prediction, target = context.prediction, context.fields["target"]
    checked_prediction(prediction, target, valid)
    parts = ANetSSIML1Loss(**params).components(prediction, target)
    b, n = target.shape[0], target.numel()
    return LossResult(
        parts["loss_total"],
        {
            "negative_ssim": LossTerm(
                float(parts["loss_ssim"].detach()) * b, b, "complete_patch_samples"
            ),
            "l1": LossTerm(
                float(parts["loss_l1"].detach()) * n, n, "complete_elements", params["lambda_l1"]
            ),
        },
    )


def validate_ssim_huber(params):
    if params["ssim_weight"] + params["huber_weight"] <= 0:
        raise ValueError("At least one SSIM/Huber weight must be positive")


def ssim_huber_objective(context, **params):
    from ._ssim_kernels import WRDLSSIMHuberLoss

    validate_ssim_huber(params)
    valid = complete_ssim_population(
        context.fields, context.structural, context.label_validity, params
    )
    prediction, target = context.prediction, context.fields["target"]
    checked_prediction(prediction, target, valid)
    parts = WRDLSSIMHuberLoss(**params).components(prediction, target)
    n = target.numel()
    return LossResult(
        parts["loss_total"],
        {
            "ssim": LossTerm(
                float(parts["loss_ssim"].detach()) * n,
                n,
                "complete_window_centers",
                params["ssim_weight"],
            ),
            "huber": LossTerm(
                float(parts["loss_huber"].detach()) * n,
                n,
                "complete_elements",
                params["huber_weight"],
            ),
        },
    )


ANET_SSIM_L1 = LossDefinition(
    ssim_l1_objective, fields=("target",), population=complete_ssim_population
)
WRDL_SSIM_HUBER = LossDefinition(
    ssim_huber_objective,
    fields=("target",),
    population=complete_ssim_population,
    validate=validate_ssim_huber,
)


def complete_fourier_population(fields, structural, validity, params):
    valid = supervised_population(fields, structural, validity, params)
    if valid.ndim != 4 or not valid.numel() or not valid.all():
        raise ValueError(
            "Fourier losses require complete nonempty BCHW structural and target validity"
        )
    if not torch.isfinite(fields["target"]).all():
        raise ValueError("Fourier losses require finite complete target patches")
    return valid


def fourier_sample_sums(prediction, target, fft_norm):
    diff = torch.fft.fft2(prediction, norm=fft_norm) - torch.fft.fft2(target, norm=fft_norm)
    return diff.abs().sum(dim=(1, 2, 3))


def fourier_l1_objective(context, *, fft_norm="backward"):
    valid = complete_fourier_population(
        context.fields, context.structural, context.label_validity, {}
    )
    prediction, target = context.prediction, context.fields["target"]
    checked_prediction(prediction, target, valid)
    value = fourier_sample_sums(prediction, target, fft_norm).mean()
    b = target.shape[0]
    return LossResult(
        value, {"fourier": LossTerm(float(value.detach()) * b, b, "complete_patch_samples")}
    )


def cfunet_objective(context, *, alpha=1.0, fft_norm="backward"):
    valid = complete_fourier_population(
        context.fields, context.structural, context.label_validity, {}
    )
    prediction, target = context.prediction, context.fields["target"]
    coarse = context.auxiliary["coarse"]
    checked_prediction(prediction, target, valid)
    checked_prediction(coarse, target, valid)
    mse_coarse = (coarse - target).square().sum(dim=(1, 2, 3)).mean()
    mse_final = (prediction - target).square().sum(dim=(1, 2, 3)).mean()
    fourier = fourier_sample_sums(prediction, target, fft_norm).mean()
    objective = (mse_coarse + mse_final) / 2.0 + alpha * fourier
    b = target.shape[0]
    terms = {
        name: LossTerm(float(value.detach()) * b, b, "complete_patch_samples", weight)
        for name, value, weight in [
            ("mse_coarse", mse_coarse, 0.5),
            ("mse_final", mse_final, 0.5),
            ("fourier", fourier, alpha),
        ]
    }
    return LossResult(objective, terms)


FOURIER_L1 = LossDefinition(
    fourier_l1_objective, fields=("target",), population=complete_fourier_population
)
CFUNET = LossDefinition(
    cfunet_objective,
    fields=("target",),
    population=complete_fourier_population,
    auxiliary=lambda p: ("coarse",),
)
