"""Build an offline, single-file viewer using Python's standard library only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build(plan_path: Path, output: Path) -> None:
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    if not isinstance(plan, dict) or plan.get("schemaVersion") != 1:
        raise ValueError("Expected a plan object with schemaVersion: 1")
    source = ROOT / "src"
    template = (source / "index.template.html").read_text(encoding="utf-8")
    parts = {
        "/*__STYLES__*/": (source / "styles.css").read_text(encoding="utf-8"),
        "/*__PLAN__*/": json.dumps(plan, ensure_ascii=False).replace("<", r"\u003c"),
        "/*__MODEL__*/": (source / "model.js").read_text(encoding="utf-8"),
        "/*__APP__*/": (source / "app.js").read_text(encoding="utf-8"),
        "/*__PERFORMANCE__*/": (source / "performance.js").read_text(encoding="utf-8"),
        "/*__DESIGN_PANEL__*/": (source / "design-panel.js").read_text(encoding="utf-8"),
    }
    for marker, text in parts.items():
        if template.count(marker) != 1:
            raise ValueError(f"Missing or duplicated template marker: {marker}")
        if marker not in ("/*__STYLES__*/", "/*__PLAN__*/"):
            text = text.replace("</script", r"<\/script")
        template = template.replace(marker, text)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template, encoding="utf-8", newline="\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "plans" / "gdn2-design.json")
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "pipeline-viewer.html")
    args = parser.parse_args()
    build(args.plan, args.output)
