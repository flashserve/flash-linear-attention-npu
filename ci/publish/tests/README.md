# 发布流程测试

在 Linux 仓库根目录使用 Python 3.12、PyYAML 和 Bash 运行。

```bash
python -m unittest discover -s ci/publish -p 'test_*.py' -b
for script in ci/publish/*.sh; do bash -n "$script" || exit 1; done
```

使用临时目录和模拟数据检查两个入口、六包校验、OBS 源端校验和回归顺序。无需凭证或 NPU，不会发布软件包。
