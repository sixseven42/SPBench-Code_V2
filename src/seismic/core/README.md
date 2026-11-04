# 参数与组件合同底座

`schema.py` 拥有 `Registry`、`Component`、`resolve_parameters` 和 `schema_table`。只负责参数 schema、默认展开、组件身份及文档生成；不负责完整实验解析、数据角色、处理依赖图或科学身份。这些后续合同不能由本模块存在推定为已完成。

| 接口参数 | 类型／必需／默认 | 约束及作用 |
| --- | --- | --- |
| Registry.register: family, name | str，必填 | 非空组合唯一；标识组件，不按任务白名单限制 |
| Registry.register: schema | dict，必填 | 有效 Draft 2020-12 JSON Schema；拷贝保存 |
| Registry.register: implementation | callable，必填 | 由消费者调用，本模块不执行算法 |
| Registry.resolve: family, block | str / dict，必填 | block 恰含 name、params；返回 Component 和展开后的 params |
| resolve_parameters: schema, values | dict，必填 | 拷贝 values；展开 properties/items 的显式默认并严格验证 |
| resolve_parameters: location | str，可选，`params` | 错误定位前缀 |
| schema_table: schema | dict，必填 | 生成直接 properties 参数表；嵌套 schema 分别生成表 |

不推断未声明默认值，不修改调用者字典；不支持通过 `$ref` 或组合分支自动补默认。校验支持 JSON Schema 本身的约束。数据字段和状态不在此处建立；纯参数验证可在任意阶段使用，无逆变换或产物副作用。

最小例子：

```python
from seismic.core import resolve_parameters
schema = {"type": "object", "properties": {"width": {"type": "integer", "minimum": 1, "default": 32}}, "additionalProperties": False}
assert resolve_parameters(schema, {}) == {"width": 32}
```

注册组件例子：

```python
from seismic.core import Registry
registry = Registry()
registry.register("example", "identity", {"type": "object", "properties": {}, "additionalProperties": False}, lambda: "ready")
component, params = registry.resolve("example", {"name": "identity", "params": {}})
assert component.implementation(**params) == "ready"
```

扩展：先写单一 schema（类型、必填、默认、约束、说明），实现函数，再 register；新增参数同时修改消费代码，增加未知／无效／默认测试，重新生成 owning README 表并运行一致性检查。不得在 CLI 藏默认参数。尚无旧 type 翻译器，组件块只接受 name/params。

验证：`.venv/bin/python -m pytest -q tests/test_schema.py tests/test_docs.py`。默认展开、输入不变、重复注册、无效值、文档一致性均有覆盖。
