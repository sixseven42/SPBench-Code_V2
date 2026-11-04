"""One supervised loop with explicit loss dependencies and aggregation."""

import torch
from .components import REGISTRY, validate_training_contract
from ._contracts import ForwardResult, LossAccumulator


def forward(model, batch, config, device):
    adapter, params = REGISTRY.resolve("model_input", config["model_input"])
    output_adapter, out_params = REGISTRY.resolve("model_output", config["model_output"])
    fields = {name: value.to(device) for name, value in batch.fields.items()}
    value = adapter.implementation(model, fields, **params)
    output = output_adapter.implementation(value, **out_params)
    return output if isinstance(output, ForwardResult) else ForwardResult(output), fields


def run_epoch(model, loader, config, device, *, optimizer=None, limit=None):
    validate_training_contract(config)
    training = optimizer is not None
    model.train(training)
    accumulator = LossAccumulator()
    count, skipped, updates = 0, 0, 0
    loss_component, loss_params = REGISTRY.resolve("loss", config["loss"])
    definition = loss_component.implementation
    with torch.set_grad_enabled(training):
        for index, batch in enumerate(loader):
            if limit is not None and index >= limit:
                break
            population = definition.eligible(batch, loss_params)
            if population.dtype != torch.bool:
                raise ValueError("Loss pre-forward population must be boolean")
            if not population.any():
                skipped += 1
                continue
            if training:
                optimizer.zero_grad(set_to_none=True)
            output, fields = forward(model, batch, config, device)
            context = definition.context(output, fields, batch, device, loss_params)
            result = definition(context, **loss_params)
            if result.objective is None:
                skipped += 1
                continue
            accumulator.add(result)
            if training:
                result.objective.backward()
                clip = config["trainer"]["params"]["grad_clip"]
                if clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
                updates += 1
            count += int(population.sum())
    return {
        **accumulator.summary(),
        "valid_elements": count,
        "skipped_batches": skipped,
        "updates": updates,
        "domain": "network",
    }
