"""Promote the best measured opener for a boundary into a BlitzPolicy JSON.

Reads opener_coverage_<label>.json (from run_opener_coverage.py), picks the
top-covered opener, builds a non-guaranteed BlitzPolicyEntry for the boundary
observation, merges it into the policy file, and verifies the live bot emits the
opener's inputs for that boundary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.blitz import coverage as cov
from ttr.agent.blitz.policy import (
    BlitzPolicy,
    BlitzPolicyAction,
    BlitzPolicyEntry,
    _observation_from_board,
    load_blitz_policy_json,
    save_blitz_policy_json,
)
from ttr.agent.blitz.live import BlitzLiveBot, BlitzVisibleSnapshot

POLICY_PATH = Path("data/blitz/blitz_opener_policy.json")


def label_for(boundary: str) -> str:
    return boundary.replace(",", "_").replace("-", "x")


def promote(boundary: str, policy_path: Path = POLICY_PATH) -> None:
    ranking_path = Path(f"opener_coverage_{label_for(boundary)}.json")
    data = json.loads(ranking_path.read_text(encoding="utf-8"))
    best = data["ranking"][0]
    key = tuple(best["key"])  # [piece, rot, col, hold]

    current, hold, preview, bag_index = _parse_blitz_rust_boundary(boundary)
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    openers = cov.enumerate_openers(board, region_lines=data["region_lines"])
    opener = next(o for o in openers if list(o.key) == list(key))
    lock = opener.lock

    observation = _observation_from_board(board)
    covered, tested = best["covered"], best["tested"]
    entry = BlitzPolicyEntry(
        observation=observation,
        action=BlitzPolicyAction(
            piece=lock.piece,
            rot=lock.final_rot,
            row=lock.final_row,
            col=lock.final_col,
            inputs=lock.input_sequence,
            source=f"exact-coverage-opener:{covered}/{tested}",
            route_name=None,
            guaranteed=(covered == tested),
        ),
        lock_count=10,
        lines_cleared=4,
        start_bag_index=observation.next_queue_bag_index,
        recovery="pc",
    )

    if policy_path.exists():
        existing = load_blitz_policy_json(policy_path)
        kept = tuple(
            e for e in existing.entries
            if e.observation != observation
        )
        policy = BlitzPolicy(kept + (entry,))
    else:
        policy_path.parent.mkdir(parents=True, exist_ok=True)
        policy = BlitzPolicy((entry,))
    save_blitz_policy_json(policy, policy_path)
    print(f"promoted {boundary}: {opener.label()} "
          f"({covered}/{tested}, guaranteed={entry.action.guaranteed}) -> {policy_path}")

    # Verify the live bot emits this opener for the boundary.
    bot = BlitzLiveBot.from_policy_json(policy_path)
    snapshot = BlitzVisibleSnapshot.from_board(board, preview_pieces=5)
    decision = bot.choose(snapshot)
    if decision is None:
        print("  VERIFY FAILED: live bot returned no decision")
        return
    ok = tuple(decision.inputs) == tuple(lock.input_sequence)
    print(f"  verify: live inputs={' '.join(decision.inputs)} "
          f"source={decision.source} match={ok}")


def main(argv: list[str]) -> int:
    for boundary in (argv or ["T,-,OSILZ,1"]):
        promote(boundary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
