"""Small forward/loss records and population-aware epoch aggregation."""

from dataclasses import dataclass, field
import math
import torch


@dataclass(frozen=True)
class ForwardResult:
    primary: torch.Tensor
    auxiliary: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.primary, torch.Tensor):
            raise ValueError("Primary model output must be a Tensor")
        if not isinstance(self.auxiliary, dict):
            raise ValueError("Auxiliary outputs must be a named mapping")
        for name, value in self.auxiliary.items():
            values = value if isinstance(value, (list, tuple)) else (value,)
            if (
                not isinstance(name, str)
                or not values
                or any(not isinstance(x, torch.Tensor) for x in values)
            ):
                raise ValueError(
                    "Auxiliary outputs require named Tensors or nonempty Tensor sequences"
                )


@dataclass(frozen=True)
class LossContext:
    prediction: torch.Tensor
    auxiliary: dict
    fields: dict
    structural: torch.Tensor
    label_validity: dict


@dataclass(frozen=True)
class LossTerm:
    numerator: float
    denominator: float
    population: str
    weight: float = 1.0
    minimum: float = 0.0


@dataclass(frozen=True)
class LossResult:
    objective: torch.Tensor | None
    terms: dict


class LossDefinition:
    """A callable with explicit dependencies and a pre-forward population check."""

    def __init__(
        self,
        compute,
        *,
        fields,
        population,
        auxiliary=lambda params: (),
        validate=lambda params: None,
    ):
        self.compute = compute
        self.fields = tuple(fields)
        self.population = population
        self.auxiliary = auxiliary
        self.validate = validate

    def eligible(self, batch, params):
        self.validate(params)
        missing = set(self.fields) - set(batch.fields)
        if missing:
            raise ValueError(
                f"Loss requires batch fields {sorted(missing)}; map or construct them before training"
            )
        return self.population(batch.fields, batch.structural, batch.label_validity, params)

    def context(self, output, fields, batch, device, params):
        required = self.auxiliary(params)
        missing = set(required) - set(output.auxiliary)
        if missing:
            raise ValueError(
                f"Loss requires auxiliary outputs {sorted(missing)}; configure a matching model output adapter"
            )
        return LossContext(
            output.primary,
            {k: output.auxiliary[k] for k in required},
            {k: fields[k] for k in self.fields},
            batch.structural.to(device),
            {
                k: batch.label_validity[k].to(device)
                for k in self.fields
                if k in batch.label_validity
            },
        )

    def __call__(self, context, **params):
        return self.compute(context, **params)


class LossAccumulator:
    def __init__(self):
        self.terms = {}

    def add(self, result):
        objective = result.objective
        if (
            not isinstance(objective, torch.Tensor)
            or objective.ndim != 0
            or not torch.isfinite(objective).item()
        ):
            raise ValueError("Loss objective must be a finite scalar Tensor")
        if not result.terms:
            raise ValueError("A valid loss objective must declare aggregation terms")
        if self.terms and set(self.terms) != set(result.terms):
            raise ValueError(
                "Loss term identities changed between batches; return zero populations for empty terms"
            )
        for name, term in result.terms.items():
            if (
                not isinstance(term, LossTerm)
                or not term.population
                or any(
                    not math.isfinite(x)
                    for x in (term.numerator, term.denominator, term.weight, term.minimum)
                )
                or term.denominator < 0
                or term.minimum < 0
                or term.weight < 0
            ):
                raise ValueError(
                    "Loss aggregation requires finite nonnegative denominators/weights and a population name"
                )
            old = self.terms.get(
                name, LossTerm(0.0, 0.0, term.population, term.weight, term.minimum)
            )
            if (old.population, old.weight, old.minimum) != (
                term.population,
                term.weight,
                term.minimum,
            ):
                raise ValueError(
                    "Loss aggregation population or coefficient changed between batches"
                )
            self.terms[name] = LossTerm(
                old.numerator + term.numerator,
                old.denominator + term.denominator,
                term.population,
                term.weight,
                term.minimum,
            )

    def summary(self):
        if not self.terms or not any(
            t.denominator > 0 and t.weight > 0 for t in self.terms.values()
        ):
            raise ValueError(
                "Epoch has no valid objective population; check validity, masks and split membership"
            )
        terms = {}
        for name, t in self.terms.items():
            value = t.numerator / max(t.denominator, t.minimum) if t.denominator > 0 else 0.0
            terms[name] = {
                "value": value,
                "numerator": t.numerator,
                "denominator": t.denominator,
                "population": t.population,
                "weight": t.weight,
                "minimum": t.minimum,
            }
        return {
            "loss": sum(t["weight"] * t["value"] for t in terms.values()),
            "terms": terms,
            "aggregation": "weighted_sum_of_population_means_v1",
        }
