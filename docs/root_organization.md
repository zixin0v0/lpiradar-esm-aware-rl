# Root Directory Organization

当前根目录仅保留工程入口与资产目录：

- `src/`
- `tests/`
- `data/`
- `references/`
- `runs/`
- `docs/`
- `pyproject.toml`
- `environment.yml`
- `README.md`

运行入口统一为：

```bash
python -m lpiradar.cli <subcommand>
```

所有训练、评估、可视化和数据生成输出统一写入 `runs/<run_name>/`。
