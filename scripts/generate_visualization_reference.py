"""Generate or check gallery parameter tables from the owning schema."""

import argparse
from copy import deepcopy
from pathlib import Path

from seismic.core.schema import schema_table
from seismic.visualization.schema import (
    CONFIG_SCHEMA,
    CHECKPOINT_SCHEMA,
    SAMPLING_SCHEMA,
    DISPLAY_SCHEMA,
    RUNTIME_SCHEMA,
)

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- BEGIN GENERATED VISUALIZATION PARAMETERS -->"
END = "<!-- END GENERATED VISUALIZATION PARAMETERS -->"
NOTES = {
    "format": "展示配置格式，固定为 seismic-next-visualization。",
    "schema_version": "展示 schema 版本，固定为 1。",
    "checkpoints": "选择已保存的周期权重，子参数见下表。",
    "sampling": "name 固定为 fixed_random；params 见选样表。",
    "display": "name 固定为 comparison；params 见显示表。",
    "interval": "完成轮数的间隔；只读已有权重，不改变训练保存频率。",
    "include_final": "最后一轮不为间隔倍数时也纳入，需要有对应权重。",
    "fixed_gathers": "跨轮固定的验证道集数。",
    "random_gathers": "每轮随机选取的额外验证道集数，排除固定成员。",
    "patches_per_random_gather": "每个随机集的局部窗数，起点不重复，可用位置不足时减少。",
    "patch_size": "展示窗 [道数,时间样点]，长度恰为 2、每项正整数，超出实际尺寸时缩小；不改训练 patch。",
    "seed": "独立选样种子；同验证总体/种子/轮次跨网络一致。",
    "percentile": "仅控制波形色阶的绝对幅值百分位；概率固定 [0,1]。",
    "train_dir": "包含保存配置和划分的训练目录，watch 可等待初始化。",
    "output_dir": "独立图集目录；同身份完整节点可复用。不能等于训练目录或其上级。",
    "checkpoint": "null 扫周期权重；填写路径则只画该权重，不能配合 watch。",
    "sources": "原 HDF5 搬移后填非空路径字符串数组；自动核对保存身份，不重新划分。",
    "device": "cpu、cuda 或 cuda:N，使用明确分配的设备，不自动抢占 GPU。",
    "num_threads": "每个推理进程的 CPU 线程数。",
    "workers": "同时处理的权重数量；GPU 必须为 1。",
    "cache_bytes": "每个工作进程的道集缓存预算（字节）。",
    "poll_seconds": "监听新权重的等待间隔（秒），必须大于零。",
}


def tables(chinese=False):
    parts = []
    for name, schema in (
        ("配置根字段", CONFIG_SCHEMA),
        ("checkpoints", CHECKPOINT_SCHEMA),
        ("sampling.params", SAMPLING_SCHEMA),
        ("display.params", DISPLAY_SCHEMA),
        ("runtime", RUNTIME_SCHEMA),
    ):
        schema = deepcopy(schema)
        if chinese:
            for key, prop in schema["properties"].items():
                prop["description"] = NOTES[key]
        table = schema_table(schema)
        if chinese:
            table = table.replace(
                "Parameter | Type | Required | Default | Constraints | Effect",
                "参数 | 类型 | 必填 | 默认值 | 约束 | 作用",
            )
        parts.append(f"### {name}\n\n{table}")
    return "\n\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if generated tables are stale")
    args = parser.parse_args()
    for name, chinese in (
        ("src/seismic/visualization/README.md", False),
        ("docs/visualization.md", True),
    ):
        path = ROOT / name
        original = path.read_text()
        before, after = original.split(START)
        _, after = after.split(END)
        expected = before + START + "\n" + tables(chinese) + "\n" + END + after
        if args.check and original != expected:
            raise SystemExit(f"Stale generated visualization parameters: {name}")
        if not args.check:
            path.write_text(expected)


if __name__ == "__main__":
    main()
