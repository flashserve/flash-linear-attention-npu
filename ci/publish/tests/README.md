# 发布流程测试

在 Linux 仓库根目录使用 Python 3.12、PyYAML 和 Bash 运行。

```bash
python -m unittest discover -s ci/publish -p 'test_*.py' -b
for script in ci/publish/*.sh; do bash -n "$script" || exit 1; done
```

使用临时目录和模拟数据检查版本 Daily、主线 Daily 和 Release 三个入口，覆盖 ARM 分工及回退、六包校验、OBS 源端校验、分组归档和 ATK 调度。无需凭证或 NPU，不会发布软件包。
