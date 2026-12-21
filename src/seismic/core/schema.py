"""Schema-owned validation and component registration without task branches."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable
import json

from jsonschema import Draft202012Validator


def resolve_parameters(schema: dict, values: dict, *, location: str = "params") -> dict:
    """Fill declared property defaults and validate the complete parameter map."""
    Draft202012Validator.check_schema(schema)
    result = deepcopy(values)

    def defaults(node, definition):
        if isinstance(node, dict):
            for name, child in definition.get("properties", {}).items():
                if name not in node and "default" in child:
                    node[name] = deepcopy(child["default"])
                if name in node:
                    defaults(node[name], child)
        elif isinstance(node, list) and isinstance(definition.get("items"), dict):
            for item in node:
                defaults(item, definition["items"])

    defaults(result, schema)
    errors = sorted(
        Draft202012Validator(schema).iter_errors(result), key=lambda e: str(list(e.path))
    )
    if errors:
        error = errors[0]
        path = ".".join(map(str, error.absolute_path))
        raise ValueError(
            f"{location}{'.' + path if path else ''}: {error.message}; fix this value using the component schema"
        )
    return result


def schema_table(schema: dict) -> str:
    """Render the top-level parameter table from its single schema source."""

    def render(x):
        return json.dumps(x, ensure_ascii=False, sort_keys=True).replace("|", "&#124;")

    lines = [
        "| Parameter | Type | Required | Default | Constraints | Effect |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, prop in schema.get("properties", {}).items():
        constraints = {
            k: v
            for k, v in prop.items()
            if k not in {"type", "description", "default", "properties", "items"}
        }
        lines.append(
            f"| `{name}` | {render(prop.get('type', 'any'))} | {'yes' if name in schema.get('required', []) else 'no'} | {render(prop['default']) if 'default' in prop else '—'} | {render(constraints)} | {prop.get('description', '')} |"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class Component:
    family: str
    name: str
    schema: dict
    implementation: Callable


class Registry:
    """Explicit component families with one schema per registered name."""

    def __init__(self):
        self._entries = {}

    def register(self, family: str, name: str, schema: dict, implementation: Callable):
        if not isinstance(family, str) or not isinstance(name, str) or not callable(implementation):
            raise ValueError(
                "Component family/name must be strings and implementation must be callable"
            )
        key = (family, name)
        if not family or not name or key in self._entries:
            raise ValueError(f"Duplicate or empty component identity: {key}")
        Draft202012Validator.check_schema(schema)
        self._entries[key] = Component(family, name, deepcopy(schema), implementation)

    def resolve(self, family: str, block: dict) -> tuple[Component, dict]:
        if not isinstance(block, dict) or set(block) != {"name", "params"}:
            raise ValueError("Component block requires exactly name and params")
        if not isinstance(block["name"], str):
            raise ValueError("Component name must be a string")
        key = (family, block["name"])
        if key not in self._entries:
            raise ValueError(
                f"Unknown {family} component {block['name']!r}; register it before resolving"
            )
        component = self._entries[key]
        return component, resolve_parameters(
            component.schema, block["params"], location=f"{family}.{component.name}"
        )
