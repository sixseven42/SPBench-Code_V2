from copy import deepcopy
import pytest
from seismic.core.schema import Registry, resolve_parameters


def test_schema_defaults_not_mutating_and_strict():
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer", "minimum": 1, "default": 2}},
        "additionalProperties": False,
    }
    original = deepcopy(schema)
    values = {}
    assert resolve_parameters(schema, values) == {"n": 2}
    assert schema == original and values == {}
    for bad in ({"n": 0}, {"n": True}, {"extra": 1}):
        with pytest.raises(ValueError):
            resolve_parameters(schema, bad)
    registry = Registry()
    registry.register("test", "component", schema, lambda n: n)
    entry, params = registry.resolve("test", {"name": "component", "params": {}})
    assert entry.implementation(**params) == 2
    with pytest.raises(ValueError):
        registry.register("test", "component", schema, lambda: None)
    with pytest.raises(ValueError):
        registry.resolve("test", {"type": "component", "params": {}})
