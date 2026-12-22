"""Print the registered model presets: ``python -m msmodels [--markdown]``."""

from __future__ import annotations

import sys

from .registry import list_models


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    models = list_models()
    if "--markdown" in args:
        print("| preset | output | reads | status | sources |")
        print("|---|---|---|---|---|")
        for m in models:
            sources = "; ".join(r.split("(")[0].strip().rstrip(",") for r in m.references)
            print(f"| `{m.name}` | {m.scale} | {', '.join(m.requires)} | {m.status} | {sources} |")
        return
    for m in models:
        print(
            f"{m.name}\n  output: {m.scale}   reads: {', '.join(m.requires)}   status: {m.status}"
        )
        print(f"  {m.summary}")
        for reference in m.references:
            print(f"  source: {reference}")
        print()


if __name__ == "__main__":
    main()
