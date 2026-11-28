"""Wilson table and exact McNemar tests for DPPO against BC and M7b V6.

Reads M7 ``bc_zero`` and ``bc_seeded``, plus M7b V6 ``dsrl_v6_selected`` and
``dsrl_v6_last``, plus one or more M9 eval logs. Paired tests are
``bc_seeded`` against ``dppo_*_seeded``, ``bc_zero`` against ``dppo_*_zero``,
and ``dsrl_v6_selected`` against every ``dppo_*`` row. ``--primary
dppo_selected_seeded`` marks the snapshot chosen after training.
``dppo_best_seeded`` remains the default primary for an older call.

The default DSRL paths are the V6 evals. The previous defaults were
``outputs/m7/eval_bc_dsrl_best/eval.json`` and
``outputs/m7/eval_bc_dsrl_last/eval.json``, with row names ``dsrl_best`` and
``dsrl_last``. Pass ``--dsrl-selected-name dsrl_best --dsrl-last-name dsrl_last``
and ``--dsrl-best`` / ``--dsrl-last`` to reproduce that table.

Formal compare after selection:
  conda run -n AIControl --no-capture-output python -u scripts/m9_compare.py --dppo dppo_selected_seeded=outputs/m9/select/eval_selected_seeded/eval.json --dppo dppo_selected_zero=outputs/m9/select/eval_selected_zero/eval.json --dppo dppo_last_seeded=outputs/m9/select/eval_last_seeded/eval.json --dppo dppo_last_zero=outputs/m9/select/eval_last_zero/eval.json --primary dppo_selected_seeded --out outputs/m9/select/compare
"""

from __future__ import annotations

import argparse
from pathlib import Path

from aloha_pp.dppo.compare import build_dppo_report, load_pair, parse_seed_spec, write_dppo_report
from aloha_pp.dppo.trainer import assert_m9_output
from aloha_pp.robot import repo_root


# V6 formal evals. BC stays on the M7 logs. Row names say V6 so they are
# not read as the M7 ``dsrl_best`` / ``dsrl_last`` rows.
DEFAULT_DSRL_SELECTED = "outputs/m7b/select_v6/eval_selected/eval.json"
DEFAULT_DSRL_LAST = "outputs/m7b/select_v6/eval_last/eval.json"
DEFAULT_DSRL_SELECTED_NAME = "dsrl_v6_selected"
DEFAULT_DSRL_LAST_NAME = "dsrl_v6_last"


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
    parser.add_argument("--dsrl-selected", default=DEFAULT_DSRL_SELECTED)
    parser.add_argument(
        "--dsrl-best",
        default=None,
        help="Legacy path flag. When set, it replaces --dsrl-selected.",
    )
    parser.add_argument("--dsrl-last", default=DEFAULT_DSRL_LAST)
    parser.add_argument(
        "--dsrl-selected-name",
        default=None,
        help="Row name for the selected DSRL eval. Required when --dsrl-best is set.",
    )
    parser.add_argument("--dsrl-last-name", default=DEFAULT_DSRL_LAST_NAME)
    parser.add_argument("--dppo", action="append", required=True, help="NAME=eval.json, repeat for each DPPO eval")
    parser.add_argument("--primary", default="dppo_best_seeded")
    parser.add_argument("--seeds", default="0-49", help="Required seed set, as 0-49 or a comma list")
    parser.add_argument(
        "--seed-match",
        choices=("exact", "cover"),
        default="exact",
        help="exact requires each file to contain only --seeds. cover drops extra seeds.",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.dsrl_best is not None and not args.dsrl_selected_name:
        raise SystemExit(
            "pass --dsrl-selected-name with --dsrl-best; the row name must be explicit "
            "(for example --dsrl-selected-name dsrl_best)"
        )
    root = repo_root()
    out = _path(root, args.out)
    assert_m9_output(out, root)
    selected_path = args.dsrl_best if args.dsrl_best else args.dsrl_selected
    selected_name = args.dsrl_selected_name or DEFAULT_DSRL_SELECTED_NAME
    sections = []
    for name, path in (
        ("bc_zero", args.bc_zero),
        ("bc_seeded", args.bc_seeded),
        (selected_name, selected_path),
        (args.dsrl_last_name, args.dsrl_last),
    ):
        summary, success = load_pair(_path(root, path))
        sections.append((name, summary, success))
    for item in args.dppo:
        name, path = _labeled(item)
        summary, success = load_pair(_path(root, path))
        sections.append((name, summary, success))
    try:
        expected = parse_seed_spec(args.seeds)
        report = build_dppo_report(
            sections,
            baselines=("bc_seeded", "bc_zero", selected_name),
            primary=args.primary,
            expected_seeds=expected,
            selected_baseline=selected_name,
            seed_match=args.seed_match,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    write_dppo_report(report, out)


if __name__ == "__main__":
    main()
