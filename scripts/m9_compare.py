"""Wilson table and exact McNemar tests for DPPO against the M7 baselines.

Reads M7 ``bc_zero``, ``bc_seeded``, ``dsrl_best``, and ``dsrl_last`` plus one
or more M9 eval logs. Paired tests are ``bc_seeded`` against ``dppo_*_seeded``,
``bc_zero`` against ``dppo_*_zero``, and ``dsrl_best`` against every ``dppo_*``
row. ``dppo_best_seeded`` is the result declared before training.

Formal compare, after the four eval directories exist:
  conda run -n AIControl --no-capture-output python -u scripts/m9_compare.py --dppo dppo_best_seeded=outputs/m9/eval_dppo_best_seeded/eval.json --dppo dppo_best_zero=outputs/m9/eval_dppo_best_zero/eval.json --dppo dppo_last_seeded=outputs/m9/eval_dppo_last_seeded/eval.json --dppo dppo_last_zero=outputs/m9/eval_dppo_last_zero/eval.json --out outputs/m9/compare
"""

from __future__ import annotations

import argparse
from pathlib import Path

from aloha_pp.dppo.compare import build_dppo_report, load_pair, parse_seed_spec, write_dppo_report
from aloha_pp.dppo.trainer import assert_m9_output
from aloha_pp.robot import repo_root


def _path(root: Path, text: str) -> Path:
    path = Path(text)
    if not path.is_absolute():
        path = root / path
    return path


def _labeled(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise SystemExit(f"expected NAME=PATH, got {text}")
    name, path = text.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name.startswith("dppo") or not path:
        raise SystemExit(f"expected dppo_NAME=eval.json, got {text}")
    return name, path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-zero", default="outputs/m7/eval_bc_zero/eval.json")
    parser.add_argument("--bc-seeded", default="outputs/m7/eval_bc_seeded/eval.json")
    parser.add_argument("--dsrl-best", default="outputs/m7/eval_bc_dsrl_best/eval.json")
    parser.add_argument("--dsrl-last", default="outputs/m7/eval_bc_dsrl_last/eval.json")
    parser.add_argument("--dppo", action="append", required=True, help="NAME=eval.json, repeat for each DPPO eval")
    parser.add_argument("--primary", default="dppo_best_seeded")
    parser.add_argument("--seeds", default="0-49", help="Required seed set, as 0-49 or a comma list")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = repo_root()
    out = _path(root, args.out)
    assert_m9_output(out, root)
    sections = []
    for name, path in (
        ("bc_zero", args.bc_zero),
        ("bc_seeded", args.bc_seeded),
        ("dsrl_best", args.dsrl_best),
        ("dsrl_last", args.dsrl_last),
    ):
        summary, success = load_pair(_path(root, path))
        sections.append((name, summary, success))
    for item in args.dppo:
        name, path = _labeled(item)
        summary, success = load_pair(_path(root, path))
        sections.append((name, summary, success))
    try:
        expected = parse_seed_spec(args.seeds)
        report = build_dppo_report(sections, primary=args.primary, expected_seeds=expected)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    write_dppo_report(report, out)


if __name__ == "__main__":
    main()
