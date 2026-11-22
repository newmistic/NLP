# Evaluation

`src/evaluation.py` 在 `data/evaluations/<room_id>/` 按请求记录阶段状态、工具结果、完成率与耗时。暂停和返工计入原请求。`workflow_status` 统计流程完成，实际产物质量另行验收。

```powershell
python -m src.evaluation --root data/evaluations
python -m src.evaluation --root data/evaluations --qa-comparison
python scripts/run_midtest.py "C:\path\Mid_Test.zip" --check-materials
```

案例入口省略 `--check-materials` 可用已配置的 HKGAI/DeepSeek 运行，需要真人回答并确认交付。每题导出对话、已批准的产物快照和校验结果。运行数据留在本机。

QA 对照按实际采用的策略汇总耗时与返工。用未参加反馈的任务做对照，保持模型、工具权限和验收规则一致。`--judgments <文件>` 可加入按运行 ID 标注的独立首轮验收结果，JSON 格式如 `{"eval_...": true}`。人工偏好和交付同意单独记录。
