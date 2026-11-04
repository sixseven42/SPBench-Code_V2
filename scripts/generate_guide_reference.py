"""Generate Chinese parameter guides from live schemas and reviewed prose notes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ROOT / "docs"


def catalog():
    from seismic.config.resolver import (
        EXPERIMENT_SCHEMA,
        RUNTIME_SCHEMA,
        TRAINER_SCHEMA,
        OUTPUT_SCHEMA,
    )
    from seismic.data.importers.schema import IMPORT_SCHEMA, ORGANIZATIONS
    from seismic.data.split.schema import SPLIT_SCHEMA
    from seismic.data.selection.core import REGISTRY as selection
    from seismic.processing.pipeline import REGISTRY as processing, STEP_SCHEMA
    from seismic.models.registry import REGISTRY as models
    from seismic.training.components import REGISTRY as training
    from seismic.inference.interpretation import REGISTRY as interpretation
    from seismic.inference.testing import TEST_SCHEMA
    from seismic.evaluation.components import REGISTRY as evaluation
    from seismic.experiments.schema import BATCH_SCHEMA, BATCH_RUNTIME_SCHEMA, ACTION_SCHEMAS
    from seismic.experiments.collection_schema import COLLECTION_SCHEMA
    from seismic.compat.selected_unet import REPLAY_SCHEMA, VARIANT_SCHEMAS, GPU_UNET_SCHEMA
    from seismic.compat.selected_noise import SCHEMAS as noise
    from seismic.compat.selected_ground_roll import SCHEMAS as ground
    from seismic.compat.selected_multiples import SCHEMAS as multiples
    from seismic.compat.selected_interpolation import SCHEMAS as interpolation
    from seismic.compat.selected_first_break import SCHEMAS as first_break
    from seismic.compat.selected_blending import (
        SCHEMA as blending,
        VARIANT_SCHEMAS as blending_variants,
    )

    entries = {}

    def add(key, schema, group, owner):
        entries[key] = {"schema": schema, "group": group, "owner": owner}

    for name, schema, group, owner in [
        ("import", IMPORT_SCHEMA, "data", "data/importers"),
        ("split", SPLIT_SCHEMA, "data", "data/split"),
        ("experiment", EXPERIMENT_SCHEMA, "configuration", "config"),
        ("runtime", RUNTIME_SCHEMA, "configuration", "config"),
        ("step", STEP_SCHEMA, "processing", "processing"),
        ("trainer.supervised", TRAINER_SCHEMA, "training", "training"),
        ("outputs.hdf5", OUTPUT_SCHEMA, "results", "outputs"),
        ("test", TEST_SCHEMA, "results", "inference"),
        ("batch", BATCH_SCHEMA, "batch", "experiments"),
        ("batch_runtime", BATCH_RUNTIME_SCHEMA, "batch", "experiments"),
        ("collection", COLLECTION_SCHEMA, "batch", "experiments"),
    ]:
        add(name, schema, group, owner)
    for name, schema in ORGANIZATIONS.items():
        add("organization." + name, schema, "data", "data/importers")
    for registry, group, owner in [
        (selection, "data", "data/selection"),
        (processing, "processing", "processing"),
        (models, "models", "models"),
        (training, "training", "training"),
        (interpretation, "results", "inference"),
        (evaluation, "results", "evaluation"),
    ]:
        for (family, name), component in registry._entries.items():
            add(family + "." + name, component.schema, group, owner)
    for name, schema in ACTION_SCHEMAS.items():
        add("batch_action." + name, schema, "batch", "experiments")
    recipes = {
        "selected_seg45_unet": REPLAY_SCHEMA,
        "selected_seg45_unet_historical_batch": GPU_UNET_SCHEMA,
        "selected_blending_unet": blending,
        **{f"selected_blending_{name}": schema for name, schema in blending_variants.items()},
    }
    for schemas, prefix in [
        (VARIANT_SCHEMAS, "selected_seg45_"),
        (noise, "selected_seg45_"),
        (ground, "selected_ground_roll_"),
        (multiples, "selected_multiples_"),
        (interpolation, "selected_interpolation_"),
        (first_break, "selected_halfmile_"),
    ]:
        for name, schema in schemas.items():
            recipes[prefix + name.lower()] = schema
    for name, schema in recipes.items():
        add("compatibility." + name, schema, "history", "compat")
    # Import example schemas without registering demonstration components globally.
    import runpy

    demo = runpy.run_path(str(ROOT / "examples/tutorial/extensions.py"))
    for name, schema in [
        ("model.tutorial_affine", demo["MODEL_SCHEMA"]),
        ("loss.tutorial_scaled_mse", demo["LOSS_SCHEMA"]),
        ("processing.tutorial_scale", demo["SCALE_SCHEMA"]),
        ("evaluation.tutorial_mse", demo["EVALUATION_SCHEMA"]),
    ]:
        add("example." + name, schema, "extensions", "")
    return entries


def parameters(schema, prefix=""):
    for name, node in schema.get("properties", {}).items():
        path = prefix + name
        yield path, node, name in schema.get("required", [])
        yield from parameters(node, path + ".")
        if isinstance(node.get("items"), dict):
            yield from parameters(node["items"], path + "[].")
        if isinstance(node.get("additionalProperties"), dict):
            yield from parameters(node["additionalProperties"], path + ".<名称>.")
        for variant in ("oneOf", "anyOf", "allOf"):
            for i, child in enumerate(node.get(variant, [])):
                yield from parameters(child, path + f".{variant}[{i}].")


def note_key(path, node):
    return node.get("description") or "field:" + path.split(".")[-1]


def compact(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if len(text) > 240:
        return "固定/嵌套定义较长，见下级字段及所属 schema（自动校验，不手填材料摘要）"
    return text.replace("|", "&#124;")


def configuration_examples():
    matches = defaultdict(list)
    paths = sorted((ROOT / "configs").rglob("*.yaml")) + sorted(
        (ROOT / "examples/tutorial").glob("*.yaml")
    )

    def visit(value, parent, path):
        if isinstance(value, dict):
            if "name" in value and "params" in value:
                family = "processing" if parent == "data_pipeline" else parent
                key = family + "." + str(value["name"])
                if path not in matches[key]:
                    matches[key].append(path)
            for name, child in value.items():
                visit(child, name, path)
        elif isinstance(value, list):
            for child in value:
                visit(child, parent, path)

    for path in paths:
        visit(yaml.safe_load(path.read_text()), "", path)
    return matches


READABLE_TYPES = {
    "string": "字符串",
    "number": "数值",
    "integer": "整数",
    "array": "数组",
    "object": "对象",
}


def readable_constraints(node, path):
    constraints = []
    for key, value in node.items():
        if key in {"type", "description", "default", "properties"}:
            continue
        if key == "enum":
            constraints.append("可选值：" + "、".join(f"`{v}`" for v in value))
        elif key == "exclusiveMinimum":
            constraints.append(f"必须大于 {value}")
        elif key == "minimum":
            constraints.append(f"必须大于或等于 {value}")
        elif key == "minLength":
            constraints.append(f"至少 {value} 个字符")
        elif key == "pattern":
            constraints.append(f"字段名须匹配 `{value}`")
        elif key == "minItems":
            constraints.append(f"至少 {value} 项")
        elif key == "maxItems":
            constraints.append(f"至多 {value} 项")
        elif key == "uniqueItems" and value:
            constraints.append("各项不能重复")
        elif key == "items":
            if value == {"type": "string"}:
                constraints.append("每项为字符串字段名")
            else:
                detail = readable_constraints(value, path + "[]")
                constraints.append(
                    "每项为"
                    + READABLE_TYPES[value["type"]]
                    + ("，" + "，".join(detail) if detail else "")
                )
        elif key == "required":
            constraints.append("提供本对象时须包含：" + "、".join(f"`{v}`" for v in value))
        elif key == "additionalProperties" and value is False:
            constraints.append("不接受未声明的字段")
        else:
            raise ValueError(f"Unrendered readable constraint: {path}.{key}")
    return constraints


def readable_reference(schema, notes, filename, marker):
    """Refresh the readable parameter section while preserving authored examples."""
    blocks = []
    for path, node, required in parameters(schema):
        kind = node.get("type")
        if kind is None and all(isinstance(v, str) for v in node.get("enum", [])):
            kind = "string"
        presence = "必填，无默认值" if required else "可选，无默认值；省略行为见下文"
        if "default" in node:
            presence = f"可选，默认 `{compact(node['default'])}`"
        constraints = readable_constraints(node, path)
        blocks += [f"### `{path}`", "", f"{READABLE_TYPES[kind]}；{presence}。", ""]
        if constraints:
            blocks += ["；".join(constraints) + "。", ""]
        blocks += [notes[note_key(path, node)].replace("\n", " "), ""]
    source = (GUIDES / filename).read_text()
    begin = f"<!-- BEGIN GENERATED {marker} PARAMETERS -->"
    end = f"<!-- END GENERATED {marker} PARAMETERS -->"
    before, remainder = source.split(begin)
    _, after = remainder.split(end)
    return before + begin + "\n\n" + "\n".join(blocks) + end + after


def render():
    entries = catalog()
    notes = yaml.safe_load((GUIDES / "parameter_notes.yaml").read_text())
    components = yaml.safe_load((GUIDES / "component_notes.yaml").read_text())
    examples = configuration_examples()
    pages = defaultdict(list)
    inventory = []
    used = set()
    for key, entry in entries.items():
        if key not in components:
            raise ValueError(f"Missing component guide: {key}")
        owner = (
            "../../src/seismic/" + entry["owner"] + "/README.md"
            if entry["owner"]
            else "../../examples/tutorial/README.md"
        )
        block = [
            f"## {key}",
            "",
            components[key],
            "",
            f"接口、失败行为与扩展合同：[所属模块]({owner})。",
            "",
        ]
        if key == "processing.normalize":
            block += ["例子、公式与逐项讲解见[归一化参考](normalization.md)。", ""]
        matched = examples.get(key, [])
        if matched:
            # Include both a short configuration and a real validation recipe when present.
            chosen = list(
                dict.fromkeys(
                    [
                        matched[0],
                        next((p for p in matched if "/validation/" in str(p)), matched[-1]),
                    ]
                )
            )
            links = [f"[{p.relative_to(ROOT)}](../../{p.relative_to(ROOT)})" for p in chosen]
            block += [
                "完整配置实例（按实际注册名自动定位）："
                + "；".join(links)
                + "。数据/运行要求见该配置目录README。",
                "",
            ]
        params = list(parameters(entry["schema"]))
        if not params:
            block += ["本组件无可配置参数；组件块填写 `params: {}`。", ""]
        else:
            block += [
                "| 参数路径 | 类型 / 单位说明 | 必填 / 默认或省略行为 | 可选值与约束 | 中文作用、选择及影响 |",
                "| --- | --- | --- | --- | --- |",
            ]
            for path, node, required in params:
                nk = note_key(path, node)
                if nk not in notes:
                    raise ValueError(f"Missing Chinese parameter explanation: {key}.{path}: {nk}")
                used.add(nk)
                constraints = {
                    k: v
                    for k, v in node.items()
                    if k
                    not in {
                        "type",
                        "default",
                        "description",
                        "properties",
                        "items",
                        "required",
                        "additionalProperties",
                    }
                }
                # Array item constraints are part of the public parameter contract.
                if "items" in node:
                    constraints["items"] = (
                        node["items"]
                        if not node["items"].get("properties")
                        else "各元素字段见下级路径"
                    )
                if "additionalProperties" in node:
                    constraints["additionalProperties"] = (
                        node["additionalProperties"]
                        if not isinstance(node["additionalProperties"], dict)
                        else "键为用户命名；值结构见 schema/下级路径"
                    )
                default = (
                    compact(node["default"])
                    if "default" in node
                    else ("必须提供" if required else "schema未填默认；条件/省略行为见说明")
                )
                if "const" in node:
                    default = (
                        "协议固定值；是否自动补齐见历史指南"
                        if entry["group"] == "history"
                        else default
                    )
                explanation = notes[nk].replace("\n", " ").replace("|", "&#124;")
                block.append(
                    f"| `{path}` | `{compact(node.get('type', '由枚举/固定值约束'))}`；单位见中文说明 | {'是（相对当前父对象/分支）' if required else '否（可能条件必填）'} / {default} | {compact(constraints)} | {explanation} |"
                )
                inventory.append({"component": key, "path": path, "note": nk})
            block.append("")
        pages[entry["group"]].extend(block)
    titles = {
        "data": "数据导入、组织与划分",
        "configuration": "实验结构与机器资源",
        "processing": "有序处理与样本构造",
        "models": "全部模型",
        "training": "输入输出适配、损失与训练",
        "results": "推理解释、评价与输出",
        "batch": "批量与结果收集",
        "history": "固定历史协议",
        "extensions": "教学扩展组件（非生产默认注册）",
    }
    result = {}
    for group, blocks in pages.items():
        preface = [
            f"# 参数手册：{titles[group]}",
            "",
            "本页由实际 schema 和经过核对的中文说明生成。不要手改生成页；维护方法见[文档生成](../development/README.md#维护参数手册)。",
            "",
            "参数名保持代码原名。父对象未启用时不要求其子字段；oneOf表示必须选择恰好一个分支。示例值不等于默认值；表中缺少默认值时不能自行假定为0/false。数组顺序、单位与条件限制请同时阅读说明。",
            "",
            "组件块一般为 `name` / `params`；本页标题如 `model.unet` 表示 `model: {name: unet, params: {...}}`。import/runtime/split等结构块按各自配置格式填写。",
            "",
        ]
        result[f"reference/{group}.md"] = "\n".join(preface + blocks)
    for filename, key, marker in [
        ("reference/normalization.md", "processing.normalize", "NORMALIZATION"),
        ("reference/splitting.md", "split", "SPLIT"),
    ]:
        result[filename] = readable_reference(entries[key]["schema"], notes, filename, marker)
    result["reference/coverage.json"] = (
        json.dumps(
            {"components": list(entries), "parameters": inventory, "unique_notes": len(used)},
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Generate or check schema-derived Chinese guide references"
    )
    parser.add_argument("--check", action="store_true", help="Fail when generated pages are stale")
    parser.add_argument(
        "--missing", action="store_true", help="Print descriptions requiring Chinese notes"
    )
    args = parser.parse_args()
    if args.missing:
        notes = (
            yaml.safe_load((GUIDES / "parameter_notes.yaml").read_text())
            if (GUIDES / "parameter_notes.yaml").exists()
            else {}
        )
        missing = {}
        for key, entry in catalog().items():
            for path, node, _ in parameters(entry["schema"]):
                nk = note_key(path, node)
                if nk not in notes:
                    missing.setdefault(nk, key + "." + path)
        print(json.dumps(missing, ensure_ascii=False, indent=2))
        return
    for relative, content in render().items():
        path = GUIDES / relative
        if args.check:
            if not path.is_file() or path.read_text() != content:
                raise SystemExit(f"Stale generated guide: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)


if __name__ == "__main__":
    main()
