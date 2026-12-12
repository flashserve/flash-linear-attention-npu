"""Replay diagnostic inputs excluded from the passing ATK smoke catalog."""

import argparse
from pathlib import Path
import tempfile

from smoke import run


def diagnostics(op, arch, group):
    """Reuse the exact executor, output policy and accuracy checks of the named group."""
    platform = run.ARCH_PLATFORM[arch]
    for entry in run.load_catalog()[1]:
        if (entry["op"], entry["platform"]) != (op, platform):
            continue
        for suite, registered in run.groups_for(entry):
            if suite["group"] != group:
                continue
            path = run.ROOT / "cases" / op / f"diagnostics-{arch}.json"
            cases = run.read(path)
            if {c["id"] for c in registered} & {c["id"] for c in cases}:
                raise ValueError(f"Diagnostic cases overlap registered cases in {group}")
            suite = dict(suite, count=len(cases))
            run.validate_cases(suite, cases)
            return suite, cases
    raise ValueError(f"Unknown smoke group for {op}/{arch}: {group}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", required=True)
    parser.add_argument("--platform", required=True, choices=run.ARCH_PLATFORM)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("atk-diagnostics"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    group = f"{args.op}-{args.platform}-gap63"
    suite, cases = diagnostics(args.op, args.platform, group)
    print(f"{group}: {len(cases)} diagnostic cases")
    if args.validate_only:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=group + "-", dir=args.output.resolve()))
    run.run_operator([(suite, cases)], folder, args.device)


if __name__ == "__main__":
    main()
