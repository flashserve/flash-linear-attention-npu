"""Compile the existing Gram initialization vector entry with a runtime spectral bound."""
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()
changes = {
    "@JyInit": "@JyInitDynamic",
    "i64 %virtual_id) #1 {": "i64 %virtual_id, float %twiceScale, float %negativeScaleSquared) #1 {",
    "i32, i64), ptr @JyInitDynamic.vector": "i32, i64, float, float), ptr @JyInitDynamic.vector",
    "float 0x3F8420B520000000": "float %twiceScale",
    "float 0xBEF95207C0000000": "float %negativeScaleSquared",
}
for before, after in changes.items():
    if before not in source:
        raise ValueError(f"unexpected Gram initializer signature or coefficient: {before}")
    source = source.replace(before, after)
Path(sys.argv[2]).write_text(source)
