"""Generate special parameter documentation from the executable schema owners."""

from pathlib import Path
import argparse
from seismic.core import schema_table
from seismic.config.resolver import RUNTIME_SCHEMA
from seismic.training.components import REGISTRY as COMMON
from .config import SCHEMA, REGISTRY
from .replay import REPLAY_SELECTION_SCHEMA


def render():
    sections = [
        "# 特殊流程参数表\n\n本文件由 `python -m seismic_special.ddpm.parameters` 生成；不得独立修改默认值。公共参数直接读取普通库 schema，未另建参数来源。中文使用说明见 [README](README.md)。\n"
    ]

    def visit(name, schema):
        sections.append(f"## {name}\n\n{schema_table(schema)}\n")
        for key, child in schema.get("properties", {}).items():
            if child.get("properties"):
                visit(name + "." + key, child)

    visit("special", SCHEMA)
    visit("runtime", RUNTIME_SCHEMA)
    visit("replay", REPLAY_SELECTION_SCHEMA)
    for (family, name), component in REGISTRY._entries.items():
        visit(f"{family}.{name}", component.schema)
    for (family, name), component in COMMON._entries.items():
        if family in {"optimizer", "scheduler", "model_input", "model_output", "loss"}:
            visit(f"shared.{family}.{name}", component.schema)
    sections.append(
        "处理、划分、解释、评价及输出参数分别由 [processing](../../seismic/processing/README.md)、[split](../../seismic/data/split/README.md)、[inference](../../seismic/inference/README.md)、[evaluation](../../seismic/evaluation/README.md)、[outputs](../../seismic/outputs/README.md) 的 schema/参数表拥有。这里引用，不复制默认。runtime.resume 虽属于公共表，S2明确拒绝；不表示支持续训。\n"
    )
    return "\n".join(sections)


def main():
    parser = argparse.ArgumentParser(description="Generate or check special schema tables")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("parameters.md")
    content = render()
    if args.check:
        if path.read_text() != content:
            raise SystemExit("Special parameter documentation differs from schema")
    else:
        path.write_text(content)


if __name__ == "__main__":
    main()
