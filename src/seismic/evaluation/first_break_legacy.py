"""Retained patch/batch metrics for pinned first-break artifacts only.

Source: retained utils/metrics.py and utils/losses.py first-break kernels.
These are not the complete-gather conditional-error evaluator.
"""

import math
import torch


def legacy_bce_dice(logits, target):
    """Pinned 0.5 BCE + 0.5 Dice, retaining tensor reduction order."""
    if logits.shape != target.shape or not torch.isfinite(logits).all():
        raise ValueError("Legacy loss requires finite logits matching target shape")
    valid = target >= 0
    has = valid.reshape(valid.shape[0], -1).sum(dim=1) > 0
    # Preserve the original loss reduction order (mean BCE; 1 - mean Dice).
    loss = logits.new_tensor(0.0)
    if valid.any():
        clean = target.clamp_min(0.0).to(dtype=logits.dtype)
        loss += 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(
            logits[valid], clean[valid], reduction="mean"
        )
        valid_f = valid.to(logits.dtype)
        prob = torch.sigmoid(logits) * valid_f
        clean = clean * valid_f
        dims = tuple(range(1, prob.ndim))
        intersection = (prob * clean).sum(dim=dims)
        denom = prob.sum(dim=dims) + clean.sum(dim=dims)
        dice = (2.0 * intersection + 1.0) / (denom + 1.0)
        loss += 0.5 * (1.0 - dice[has].mean())
    return loss


def legacy_patch_values(logits, target, target_pick, *, sides=None, side_weight=0.0):
    """Return the 13 legacy batch scalars; target -1 marks ignored pixels."""
    if logits.shape != target.shape or logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("Legacy picks require aligned B1HW logits and labels")
    if target_pick.shape != (logits.shape[0], logits.shape[2]):
        raise ValueError("Legacy target picks must have shape BH")
    if not torch.isfinite(logits).all() or not torch.isfinite(target).all():
        raise ValueError("Legacy patch values must be finite")
    valid = target >= 0
    p = (torch.sigmoid(logits) >= 0.5) & valid
    t = (target >= 0.5) & valid
    pf, tf, vf = [v.reshape(v.shape[0], -1) for v in (p, t, valid)]
    has = vf.sum(dim=1) > 0
    result = {}
    if has.any():
        inter = (pf.float() * tf.float()).sum(dim=1)
        denom = pf.float().sum(dim=1) + tf.float().sum(dim=1)
        result["dice"] = float(((2.0 * inter + 1e-6) / (denom + 1e-6))[has].mean())
        result["f1"] = result["dice"]
        union = (pf | tf).float().sum(dim=1)
        result["iou"] = float(((inter + 1e-6) / (union + 1e-6))[has].mean())
    else:
        result.update(dice=float("nan"), f1=float("nan"), iou=float("nan"))
    loss = legacy_bce_dice(logits, target)
    if side_weight:
        if not isinstance(sides, (tuple, list)) or not sides:
            raise ValueError("Legacy deep supervision requires a nonempty side sequence")
        for side in sides:
            loss = loss + side_weight * legacy_bce_dice(side, target)
    result["loss"] = float(loss)
    flat = p[:, 0].reshape(-1, p.size(-1))
    pred_has = flat.any(dim=1)
    pred_pick = flat.float().argmax(dim=1).long()
    pred_pick = torch.where(pred_has, pred_pick, torch.full_like(pred_pick, -1)).float()
    truth = target_pick.reshape(-1).to(device=logits.device).float()
    supervised = truth >= 0
    if supervised.any():
        err = pred_pick[supervised] - truth[supervised]
        result.update(
            MeanAbsoluteError=float(err.abs().mean()),
            RootMeanSquaredError=float(torch.sqrt((err**2).mean())),
            MeanBiasError=float(err.mean()),
            GatherCoverage=float(pred_has[supervised].float().mean()),
        )
        for tolerance in (1, 3, 5, 7, 9):
            result[f"HitRate{tolerance}px"] = float(
                (pred_has[supervised] & (err.abs() <= tolerance)).float().mean()
            )
    else:
        for key in (
            "MeanAbsoluteError",
            "RootMeanSquaredError",
            "MeanBiasError",
            "GatherCoverage",
            *[f"HitRate{n}px" for n in (1, 3, 5, 7, 9)],
        ):
            result[key] = float("nan")
    return result


class LegacyBatchAccumulator:
    """Weight each finite batch scalar by batch size, retaining old semantics."""

    def __init__(self):
        self.sums, self.counts = {}, {}

    def add(self, values, batch_size):
        for key, value in values.items():
            if math.isfinite(value):
                self.sums[key] = self.sums.get(key, 0.0) + value * batch_size
                self.counts[key] = self.counts.get(key, 0) + batch_size

    def summary(self):
        return {key: value / self.counts[key] for key, value in self.sums.items()}


def compare_first_break_frozen(actual, frozen_file, expected_sha256):
    """Compare all 13 frozen batch values and three population identities exactly."""
    import json
    from hashlib import sha256
    from pathlib import Path

    data = Path(frozen_file).read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Frozen first-break summary identity differs")
    expected = json.loads(data)
    names = {
        "loss",
        "dice",
        "iou",
        "f1",
        "MeanAbsoluteError",
        "RootMeanSquaredError",
        "MeanBiasError",
        "GatherCoverage",
        *[f"HitRate{n}px" for n in (1, 3, 5, 7, 9)],
    }
    if set(actual.get("test", {})) != names or set(expected.get("test", {})) != names:
        raise ValueError("First-break comparison requires all 13 historical batch scalars")
    comparisons = []
    for key in sorted(names):
        a, b = actual["test"][key], expected["test"][key]
        okay = isinstance(a, (int, float)) and math.isfinite(a) and a == b
        comparisons.append({"field": "test." + key, "actual": a, "expected": b, "passed": okay})
    for key in ("n_test_patches", "best_epoch", "input_source"):
        comparisons.append(
            {
                "field": key,
                "actual": actual.get(key),
                "expected": expected[key],
                "passed": actual.get(key) == expected[key],
            }
        )
    failures = [cell for cell in comparisons if not cell["passed"]]
    return {
        "status": "passed" if not failures else "failed",
        "compared_cells": len(comparisons),
        "failures": failures,
        "comparisons": comparisons,
        "comparison": "exact_pinned_gpu_batch_values",
        "scope": "legacy_patch_batch_weighted_summary; no frozen full predictions",
    }
