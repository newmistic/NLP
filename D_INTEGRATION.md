# 任务调度模块

`src/task_dispatcher.py` 负责创建、分派和维护任务，`src/orchestrator.py` 负责调用智能体并推进协作流程。

## 功能

- 根据 Planner 的计划创建父任务和 Researcher、Coder、Reviewer 子任务。
- 按依赖顺序执行，并将上游结果传给后续智能体。
- 在人工澄清或工具授权后，继续原任务和执行阶段。
- 审核未通过时允许 Coder 返工一次，再交由 Reviewer 审核。
- 根据执行、审核和交付结果更新任务状态；失败任务保留失败状态。

## 测试

在项目根目录运行：

```bash
python -m unittest discover -s tests -p "test_*dispatch*.py" -v
```

测试覆盖任务分派和主流程，使用模拟模型、工具及存储接口。

记忆与上下文已接入，详见 [接口说明](docs/memory-evolution.md)。检查点保留工具及材料返回，恢复时继续原 task_id；父任务终结时按角色保存经验，普通暂停不保存完成经验。

使用真实存储、上下文和记忆模块验证联调：

```bash
python -m pytest -q tests/test_memory_dispatch.py
```
