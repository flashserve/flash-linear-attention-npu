#!/usr/bin/env python3
"""Check the newest ATK xlsx summary instead of trusting the ATK exit code."""
from pathlib import Path
import ast
import sys

import openpyxl

ROOT = Path(__file__).resolve().parent
def main():
    reports = sorted((ROOT / "output" / "atk_output").rglob("*.xlsx"), key=lambda p: p.stat().st_mtime)
    if not reports:
        print("No ATK xlsx report found", file=sys.stderr)
        return 2

    path = reports[-1]
    book = openpyxl.load_workbook(path, data_only=True)
    summary = book["summary"]
    headers = [cell.value for cell in summary[1]]
    row = [cell.value for cell in summary[2]]
    record = dict(zip(headers, row))
    passed = record.get("精度是否达标") == "Pass"
    print(f"Report: {path}")
    print(f"Summary: total={record.get('总用例数')}, passed={record.get('通过用例个数')}, accuracy={record.get('精度是否达标')}")

    if passed:
        return 0

    statistic = book["statistic"]
    detail_index = [cell.value for cell in statistic[1]].index("精度详情") + 1
    for row in statistic.iter_rows(min_row=2, values_only=True):
        case_id = row[0]
        details = row[detail_index - 1]
        if isinstance(details, str):
            details = ast.literal_eval(details)
        if not isinstance(details, dict):
            continue
        for role, outputs in details.items():
            for output in outputs:
                if not output.get("result", True):
                    print(f"case {case_id} {role} {output.get('filename')}: {output.get('error_info', '')}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
