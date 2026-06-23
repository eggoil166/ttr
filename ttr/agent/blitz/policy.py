from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from ttr.board import Board

from ..cost import DEFAULT_HANDLING, HandlingProfile, clone_board, replay_inputs
from ..input_planner import LegalLock, cached_legal_locks
from .patterns import (
    PcRoute,
    PcRouteObservation,
    PcTransitionLibrary,
    PcTarget,
    _compatible_start_observation,
    pc_route_phase,
    pc_route_observation_from_data,
    pc_route_observation_to_data,
)
from .visibility import (
    possible_unseen_prefix_counts,
    possible_unseen_sequence_count,
    possible_unseen_sequences_with_prefix,
    possible_unseen_sequences,
    visible_blitz_state,
    visible_player_board,
)
from .pc_solver import solve_line_clear_sequence_pc


@dataclass(frozen=True)
class BlitzPolicyAction:
    piece: str
    rot: int
    row: int
    col: int
    inputs: tuple[str, ...]
    source: str
    route_name: str | None = None
    guaranteed: bool = False

    @property
    def final_state(self) -> tuple[str, int, int, int]:
        return (self.piece, self.rot, self.row, self.col)


@dataclass(frozen=True)
class BlitzPolicyEntry:
    observation: PcRouteObservation
    action: BlitzPolicyAction
    lock_count: int
    lines_cleared: int
    start_bag_index: int
    recovery: str = "pc"
    loop_reentry: bool = False
    exact_reentries: int = 0
    family_reentries: int = 0
    phase_reentries: int = 0


@dataclass(frozen=True)
class PartitionedPolicyScan:
    observation: PcRouteObservation
    total_partitions: int
    total_tails: int
    partition_offset: int
    checked_partitions: int
    checked_tails: int
    common_entries: tuple[BlitzPolicyEntry, ...]
    failed_prefix: tuple[str, ...] | None = None

    @property
    def complete(self) -> bool:
        return (
            self.partition_offset == 0
            and self.checked_partitions == self.total_partitions
            and self.failed_prefix is None
        )


@dataclass(frozen=True)
class ExplicitTailCandidateRecovery:
    lock: LegalLock
    matched_signature: tuple[int, ...] | None
    matched_surface_signature: tuple[int, ...] | None
    recovered_observation: PcRouteObservation | None
    exact_reentry: bool = False
    family_reentry: bool = False
    phase_reentry: bool = False
    loop_reentry: bool = False

    @property
    def success(self) -> bool:
        return self.recovered_observation is not None


RecoveryWitnessSignature = tuple[tuple[int, ...], tuple[int, ...]]


class BlitzPolicy:
    def __init__(self, entries: tuple[BlitzPolicyEntry, ...]) -> None:
        self.entries = entries

    def action_for_observation(
        self,
        observation: PcRouteObservation,
    ) -> BlitzPolicyAction | None:
        for entry in self.entries:
            if _compatible_start_observation(entry.observation, observation):
                return entry.action
        return None

    def action_for_board(self, board: Board) -> BlitzPolicyAction | None:
        return self.action_for_observation(_observation_from_board(board))


def build_route_start_policy(
    routes: tuple[PcRoute, ...],
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> BlitzPolicy:
    """Create initial policy entries from visible route starts.

    These entries are route-backed, not adversarial guarantees. They are the
    stable artifact shape the later guarantee builder will fill with proven
    actions.
    """
    entries: list[BlitzPolicyEntry] = []
    for route in routes:
        if route.start_observation is None or not route.targets:
            continue
        board = _board_from_observation(route.start_observation)
        lock = _target_lock_from_observation(
            board,
            route.targets[0],
            allow_hold=allow_hold,
            handling=handling,
        )
        if lock is None:
            continue
        phase = pc_route_phase(route)
        entries.append(
            BlitzPolicyEntry(
                observation=route.start_observation,
                action=BlitzPolicyAction(
                    piece=lock.piece,
                    rot=lock.final_rot,
                    row=lock.final_row,
                    col=lock.final_col,
                    inputs=lock.input_sequence,
                    source="route-start",
                    route_name=route.name,
                    guaranteed=False,
                ),
                lock_count=phase.lock_count,
                lines_cleared=phase.lines_cleared,
                start_bag_index=phase.start_bag_index,
            )
        )
    return BlitzPolicy(tuple(entries))


def build_visible_boundary_guarantee_policy(
    boards: tuple[Board, ...],
    *,
    unseen_length: int,
    max_locks: int,
    candidate_limit: int = 20,
    continuation_limit: int | None = None,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 20_000,
) -> BlitzPolicy:
    """Build finite-horizon guaranteed first-move entries for empty boundaries.

    A policy entry is emitted only when the selected first placement recovers a
    geometric PC on every tested bag-consistent unseen tail. With
    `continuation_limit=None`, the tested set is the full finite branch set.
    """
    from .oracle import rank_visible_boundary_first_locks

    entries: list[BlitzPolicyEntry] = []
    seen_observations: set[PcRouteObservation] = set()
    for board in boards:
        observation = _observation_from_board(board)
        if observation in seen_observations:
            continue
        seen_observations.add(observation)
        coverage = rank_visible_boundary_first_locks(
            board,
            unseen_length=unseen_length,
            max_locks=max_locks,
            candidate_limit=candidate_limit,
            continuation_limit=continuation_limit,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=max_nodes,
        )
        if not coverage:
            continue
        best = coverage[0]
        if (
            best.tested_continuations != best.consistent_continuations
            or best.shape_pc_continuations != best.consistent_continuations
        ):
            continue
        lock = best.lock
        entries.append(
            BlitzPolicyEntry(
                observation=observation,
                action=BlitzPolicyAction(
                    piece=lock.piece,
                    rot=lock.final_rot,
                    row=lock.final_row,
                    col=lock.final_col,
                    inputs=lock.input_sequence,
                    source="finite-horizon-geometry-pc",
                    route_name=None,
                    guaranteed=True,
                ),
                lock_count=max_locks,
                lines_cleared=(max_locks * 4) // 10,
                start_bag_index=observation.next_queue_bag_index,
            )
        )
    return BlitzPolicy(tuple(entries))


def build_visible_boundary_legal_guarantee_policy(
    boards: tuple[Board, ...],
    *,
    unseen_length: int,
    max_locks: int,
    route_library: PcTransitionLibrary | None = None,
    candidate_limit: int = 20,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    geometry_nodes: int = 20_000,
    verification_nodes: int = 20_000,
    max_tail_count: int | None = None,
    tail_prefix: tuple[str, ...] = (),
    entry_limit: int = 1,
    recovery_line_clear_signatures: tuple[tuple[int, ...], ...] = (),
    recovery_witness_signatures: tuple[RecoveryWitnessSignature, ...] = (),
    verification_states: int = 2_000,
    generic_recovery_fallback: bool = True,
) -> BlitzPolicy:
    """Build finite-horizon entries verified by legal PC reconstruction."""
    if entry_limit <= 0:
        return BlitzPolicy(())
    from .oracle import rank_visible_boundary_first_locks

    entries: list[BlitzPolicyEntry] = []
    seen_observations: set[PcRouteObservation] = set()
    for board in boards:
        observation = _observation_from_board(board)
        if observation in seen_observations:
            continue
        seen_observations.add(observation)
        state = visible_blitz_state(board)
        tails = possible_unseen_sequences_with_prefix(
            state,
            length=unseen_length,
            prefix=tail_prefix,
        )
        if not tails:
            continue
        if max_tail_count is not None and len(tails) > max_tail_count:
            raise ValueError(
                f"unseen tail count {len(tails)} exceeds max_tail_count {max_tail_count}"
            )
        coverage = rank_visible_boundary_first_locks(
            board,
            unseen_length=unseen_length,
            max_locks=max_locks,
            candidate_limit=candidate_limit,
            continuation_limit=None,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=geometry_nodes,
            tail_prefix=tail_prefix,
        )
        candidate_locks: list[LegalLock] = []
        seen_lock_keys: set[tuple[str, int, int, int, tuple[str, ...]]] = set()

        def add_candidate_lock(lock: LegalLock) -> None:
            key = (
                lock.piece,
                lock.final_rot,
                lock.final_row,
                lock.final_col,
                lock.input_sequence,
            )
            if key in seen_lock_keys:
                return
            seen_lock_keys.add(key)
            candidate_locks.append(lock)

        for candidate in coverage:
            if (
                candidate.tested_continuations != candidate.consistent_continuations
                or candidate.shape_pc_continuations != candidate.consistent_continuations
            ):
                continue
            add_candidate_lock(candidate.lock)
        if recovery_line_clear_signatures:
            for lock in _visible_no_clear_candidate_locks(
                board,
                allow_hold=allow_hold,
                handling=handling,
                limit=candidate_limit,
            ):
                add_candidate_lock(lock)
        for lock in candidate_locks[:candidate_limit]:
            recovery = _candidate_legal_recovery_for_all_tails(
                board,
                lock,
                tails,
                max_locks=max_locks,
                route_library=route_library,
                allow_hold=allow_hold,
                handling=handling,
                verification_nodes=verification_nodes,
                recovery_line_clear_signatures=recovery_line_clear_signatures,
                recovery_witness_signatures=recovery_witness_signatures,
                verification_states=verification_states,
                generic_recovery_fallback=generic_recovery_fallback,
            )
            if recovery is None:
                continue
            entries.append(
                BlitzPolicyEntry(
                    observation=observation,
                    action=BlitzPolicyAction(
                        piece=lock.piece,
                        rot=lock.final_rot,
                        row=lock.final_row,
                        col=lock.final_col,
                        inputs=lock.input_sequence,
                        source="finite-horizon-legal-pc",
                        route_name=None,
                        guaranteed=True,
                    ),
                    lock_count=max_locks,
                    lines_cleared=(max_locks * 4) // 10,
                    start_bag_index=observation.next_queue_bag_index,
                    recovery=(
                        "loop-reentry"
                        if recovery["loop_reentry"]
                        else "pc"
                    ),
                    loop_reentry=bool(recovery["loop_reentry"]),
                    exact_reentries=int(recovery["exact_reentries"]),
                    family_reentries=int(recovery["family_reentries"]),
                    phase_reentries=int(recovery["phase_reentries"]),
                )
            )
            if sum(1 for entry in entries if entry.observation == observation) >= entry_limit:
                break
    return BlitzPolicy(tuple(entries))


def build_visible_boundary_multi_horizon_policy(
    boards: tuple[Board, ...],
    *,
    unseen_length: int,
    horizons: tuple[int, ...] = (10, 15),
    route_library: PcTransitionLibrary | None = None,
    candidate_limit: int = 20,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    geometry_nodes: int = 20_000,
    verification_nodes: int = 20_000,
    max_tail_count: int | None = None,
    tail_prefix: tuple[str, ...] = (),
    recovery_line_clear_signatures: tuple[tuple[int, ...], ...] = (),
    recovery_witness_signatures: tuple[RecoveryWitnessSignature, ...] = (),
    verification_states: int = 2_000,
    generic_recovery_fallback: bool = True,
) -> BlitzPolicy:
    """Try multiple finite horizons and keep the strongest entry per boundary."""
    by_observation: dict[PcRouteObservation, BlitzPolicyEntry] = {}
    for horizon in horizons:
        try:
            policy = build_visible_boundary_legal_guarantee_policy(
                boards,
                unseen_length=unseen_length,
                max_locks=horizon,
                route_library=route_library,
                candidate_limit=candidate_limit,
                allow_hold=allow_hold,
                handling=handling,
                geometry_nodes=geometry_nodes,
                verification_nodes=verification_nodes,
                max_tail_count=max_tail_count,
                tail_prefix=tail_prefix,
                recovery_line_clear_signatures=recovery_line_clear_signatures,
                recovery_witness_signatures=recovery_witness_signatures,
                verification_states=verification_states,
                generic_recovery_fallback=generic_recovery_fallback,
            )
        except ValueError as exc:
            if (
                "unseen_length must be at least" not in str(exc)
                and "exceeds max_tail_count" not in str(exc)
            ):
                raise
            continue
        for entry in policy.entries:
            previous = by_observation.get(entry.observation)
            if previous is None or _policy_entry_rank(entry) < _policy_entry_rank(previous):
                by_observation[entry.observation] = entry
    return BlitzPolicy(tuple(by_observation.values()))


def build_partitioned_visible_boundary_policy(
    boards: tuple[Board, ...],
    *,
    unseen_length: int,
    partition_length: int,
    horizons: tuple[int, ...] = (10, 15),
    route_library: PcTransitionLibrary | None = None,
    candidate_limit: int = 20,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    geometry_nodes: int = 20_000,
    verification_nodes: int = 20_000,
    max_partition_tails: int | None = 200,
    recovery_line_clear_signatures: tuple[tuple[int, ...], ...] = (),
    recovery_witness_signatures: tuple[RecoveryWitnessSignature, ...] = (),
    verification_states: int = 2_000,
    generic_recovery_fallback: bool = True,
) -> BlitzPolicy:
    """Aggregate hidden-tail partition proofs into visible-safe policy entries.

    A partition proof is not itself a live policy: the bot cannot observe the
    hidden prefix. This builder emits an entry only when the same visible first
    action and finite horizon are legally proven for every partition.
    """
    entries: list[BlitzPolicyEntry] = []
    seen_observations: set[PcRouteObservation] = set()
    for board in boards:
        observation = _observation_from_board(board)
        if observation in seen_observations:
            continue
        seen_observations.add(observation)
        scan = scan_partitioned_visible_boundary_policy(
            board,
            unseen_length=unseen_length,
            partition_length=partition_length,
            horizons=horizons,
            route_library=route_library,
            candidate_limit=candidate_limit,
            allow_hold=allow_hold,
            handling=handling,
            geometry_nodes=geometry_nodes,
            verification_nodes=verification_nodes,
            max_partition_tails=max_partition_tails,
            recovery_line_clear_signatures=recovery_line_clear_signatures,
            recovery_witness_signatures=recovery_witness_signatures,
            verification_states=verification_states,
            generic_recovery_fallback=generic_recovery_fallback,
        )
        if scan.complete and scan.common_entries:
            entries.append(scan.common_entries[0])
    return BlitzPolicy(tuple(entries))


def scan_partitioned_visible_boundary_policy(
    board: Board,
    *,
    unseen_length: int,
    partition_length: int,
    horizons: tuple[int, ...] = (10, 15),
    route_library: PcTransitionLibrary | None = None,
    candidate_limit: int = 20,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    geometry_nodes: int = 20_000,
    verification_nodes: int = 20_000,
    max_partition_tails: int | None = 200,
    partition_offset: int = 0,
    partition_limit: int | None = None,
    recovery_line_clear_signatures: tuple[tuple[int, ...], ...] = (),
    recovery_witness_signatures: tuple[RecoveryWitnessSignature, ...] = (),
    verification_states: int = 2_000,
    generic_recovery_fallback: bool = True,
) -> PartitionedPolicyScan:
    """Scan a bounded slice of hidden-tail partitions for common policy actions."""
    if partition_length < 0:
        raise ValueError("partition_length must be non-negative")
    if partition_offset < 0:
        raise ValueError("partition_offset must be non-negative")
    if partition_limit is not None and partition_limit < 0:
        raise ValueError("partition_limit must be non-negative")
    if not horizons:
        raise ValueError("horizons must contain at least one integer")

    observation = _observation_from_board(board)
    state = visible_blitz_state(board)
    partitions = possible_unseen_prefix_counts(
        state,
        length=unseen_length,
        prefix_length=partition_length,
    )
    selected = partitions[partition_offset:]
    if partition_limit is not None:
        selected = selected[:partition_limit]
    total_tails = sum(count for _prefix, count in partitions)
    checked_tails = sum(count for _prefix, count in selected)
    if not selected:
        return PartitionedPolicyScan(
            observation=observation,
            total_partitions=len(partitions),
            total_tails=total_tails,
            partition_offset=partition_offset,
            checked_partitions=0,
            checked_tails=0,
            common_entries=(),
        )

    common_entries: dict[_PartitionPolicyKey, list[BlitzPolicyEntry]] | None = None
    failed_prefix: tuple[str, ...] | None = None
    for prefix, tail_count in selected:
        if max_partition_tails is not None and tail_count > max_partition_tails:
            raise ValueError(
                "partition "
                f"{''.join(prefix) or '-'} tail count {tail_count} exceeds "
                f"max_partition_tails {max_partition_tails}"
            )
        partition_entries = _partition_policy_entries(
            board,
            prefix=prefix,
            unseen_length=unseen_length,
            horizons=horizons,
            route_library=route_library,
            candidate_limit=candidate_limit,
            allow_hold=allow_hold,
            handling=handling,
            geometry_nodes=geometry_nodes,
            verification_nodes=verification_nodes,
            max_partition_tails=max_partition_tails,
            recovery_line_clear_signatures=recovery_line_clear_signatures,
            recovery_witness_signatures=recovery_witness_signatures,
            verification_states=verification_states,
            generic_recovery_fallback=generic_recovery_fallback,
        )
        if not partition_entries:
            common_entries = {}
            failed_prefix = prefix
            break
        if common_entries is None:
            common_entries = {
                key: [entry]
                for key, entry in partition_entries.items()
            }
            continue
        for key in tuple(common_entries):
            entry = partition_entries.get(key)
            if entry is None:
                del common_entries[key]
            else:
                common_entries[key].append(entry)
        if not common_entries:
            failed_prefix = prefix
            break

    aggregate_entries = (
        ()
        if not common_entries
        else tuple(
            sorted(
                (
                    _aggregate_partition_entry(observation, entries_for_key)
                    for entries_for_key in common_entries.values()
                ),
                key=_policy_entry_rank,
            )
        )
    )
    return PartitionedPolicyScan(
        observation=observation,
        total_partitions=len(partitions),
        total_tails=total_tails,
        partition_offset=partition_offset,
        checked_partitions=len(selected),
        checked_tails=checked_tails,
        common_entries=aggregate_entries,
        failed_prefix=failed_prefix,
    )


def rank_explicit_tail_first_locks(
    board: Board,
    tail: tuple[str, ...],
    *,
    max_locks: int,
    route_library: PcTransitionLibrary | None = None,
    candidate_limit: int = 20,
    candidate_offset: int = 0,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    recovery_line_clear_signatures: tuple[tuple[int, ...], ...] = (),
    recovery_witness_signatures: tuple[RecoveryWitnessSignature, ...] = (),
    recovery_nodes: int = 20_000,
    recovery_states: int = 2_000,
    generic_recovery_fallback: bool = False,
) -> tuple[ExplicitTailCandidateRecovery, ...]:
    """Rank visible first locks against one explicit hidden continuation."""
    if max_locks <= 1 or candidate_limit <= 0:
        return ()
    if candidate_offset < 0:
        raise ValueError("candidate_offset must be non-negative")
    visible = visible_player_board(board)
    full = clone_board(visible)
    full._queue.extend(tail)
    results: list[ExplicitTailCandidateRecovery] = []
    for lock in _visible_no_clear_candidate_locks(
        board,
        allow_hold=allow_hold,
        handling=handling,
        limit=candidate_limit,
        offset=candidate_offset,
    ):
        after = replay_inputs(full, lock.input_sequence, handling=handling)
        plan = None
        matched_signature = None
        matched_surface_signature = None
        witnesses = _recovery_witnesses(
            recovery_line_clear_signatures,
            recovery_witness_signatures,
        )
        for line_clear_signature, surface_signature in witnesses:
            plan = solve_line_clear_sequence_pc(
                after,
                line_clear_signature,
                surface_signature=surface_signature,
                max_locks=max_locks - 1,
                allow_hold=allow_hold,
                handling=handling,
                max_nodes=recovery_nodes,
                max_seen=recovery_states,
            )
            if plan is not None:
                matched_signature = line_clear_signature
                matched_surface_signature = surface_signature
                break
        if plan is None and (
            generic_recovery_fallback or not witnesses
        ):
            from .oracle import solve_oracle_pc_completion

            plan = solve_oracle_pc_completion(
                after,
                max_locks=max_locks - 1,
                allow_hold=allow_hold,
                handling=handling,
                max_nodes=recovery_nodes,
            )
        if plan is None:
            results.append(ExplicitTailCandidateRecovery(lock, None, None, None))
            continue
        recovered_observation = _observation_from_board(plan.locks[-1].board)
        classification = (
            None
            if route_library is None
            else route_library.classify_boundary_observation(recovered_observation)
        )
        results.append(
            ExplicitTailCandidateRecovery(
                lock=lock,
                matched_signature=matched_signature,
                matched_surface_signature=matched_surface_signature,
                recovered_observation=recovered_observation,
                exact_reentry=bool(classification and classification.exact_routes),
                family_reentry=bool(classification and classification.family_routes),
                phase_reentry=bool(classification and classification.phase_routes),
                loop_reentry=bool(classification and classification.reenters_loop),
            )
        )
    results.sort(
        key=lambda result: (
            0 if result.success else 1,
            0 if result.loop_reentry else 1,
            0 if result.exact_reentry else 1,
            0 if result.family_reentry else 1,
            0 if result.phase_reentry else 1,
            result.lock.kappa,
            result.lock.frames,
            result.lock.input_sequence,
        )
    )
    return tuple(results)


def policy_to_data(policy: BlitzPolicy) -> dict[str, Any]:
    return {
        "schema": "ttr.blitz.policy.v1",
        "entries": [_entry_to_data(entry) for entry in policy.entries],
    }


def policy_from_data(data: object) -> BlitzPolicy:
    if not isinstance(data, dict):
        raise ValueError("policy data must be an object")
    if data.get("schema") != "ttr.blitz.policy.v1":
        raise ValueError("unsupported BLITZ policy schema")
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise ValueError("policy entries must be a list")
    return BlitzPolicy(tuple(_entry_from_data(entry) for entry in entries))


def save_blitz_policy_json(policy: BlitzPolicy, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(policy_to_data(policy), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_blitz_policy_json(path: str | Path) -> BlitzPolicy:
    return policy_from_data(json.loads(Path(path).read_text(encoding="utf-8")))


def _entry_to_data(entry: BlitzPolicyEntry) -> dict[str, Any]:
    return {
        "observation": pc_route_observation_to_data(entry.observation),
        "action": _action_to_data(entry.action),
        "lock_count": entry.lock_count,
        "lines_cleared": entry.lines_cleared,
        "start_bag_index": entry.start_bag_index,
        "recovery": entry.recovery,
        "loop_reentry": entry.loop_reentry,
        "exact_reentries": entry.exact_reentries,
        "family_reentries": entry.family_reentries,
        "phase_reentries": entry.phase_reentries,
    }


def _entry_from_data(data: object) -> BlitzPolicyEntry:
    if not isinstance(data, dict):
        raise ValueError("policy entry must be an object")
    observation = pc_route_observation_from_data(data.get("observation"))
    if observation is None:
        raise ValueError("policy entry observation is required")
    return BlitzPolicyEntry(
        observation=observation,
        action=_action_from_data(data.get("action")),
        lock_count=int(data["lock_count"]),
        lines_cleared=int(data["lines_cleared"]),
        start_bag_index=int(data["start_bag_index"]),
        recovery=str(data.get("recovery", "pc")),
        loop_reentry=bool(data.get("loop_reentry", False)),
        exact_reentries=int(data.get("exact_reentries", 0)),
        family_reentries=int(data.get("family_reentries", 0)),
        phase_reentries=int(data.get("phase_reentries", 0)),
    )


def _action_to_data(action: BlitzPolicyAction) -> dict[str, Any]:
    return {
        "piece": action.piece,
        "rot": action.rot,
        "row": action.row,
        "col": action.col,
        "inputs": list(action.inputs),
        "source": action.source,
        "route_name": action.route_name,
        "guaranteed": action.guaranteed,
    }


def _action_from_data(data: object) -> BlitzPolicyAction:
    if not isinstance(data, dict):
        raise ValueError("policy action must be an object")
    inputs = data.get("inputs")
    if not isinstance(inputs, list):
        raise ValueError("policy action inputs must be a list")
    return BlitzPolicyAction(
        piece=str(data["piece"]),
        rot=int(data["rot"]),
        row=int(data["row"]),
        col=int(data["col"]),
        inputs=tuple(str(key) for key in inputs),
        source=str(data["source"]),
        route_name=None if data.get("route_name") is None else str(data["route_name"]),
        guaranteed=bool(data.get("guaranteed", False)),
    )


def _policy_entry_rank(entry: BlitzPolicyEntry) -> tuple[int, int, int, int, int]:
    return (
        0 if entry.loop_reentry else 1,
        entry.lock_count,
        -entry.exact_reentries,
        -entry.family_reentries,
        -entry.phase_reentries,
    )


def _visible_no_clear_candidate_locks(
    board: Board,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
    limit: int,
    offset: int = 0,
) -> tuple[LegalLock, ...]:
    if limit <= 0:
        return ()
    if offset < 0:
        raise ValueError("offset must be non-negative")
    visible = visible_player_board(board)
    candidates = [
        lock
        for lock in cached_legal_locks(
            visible,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=False,
        )
        if (
            lock.board.lock_metadata[-1].lines_cleared == 0
            and (visible.hold is not None or not lock.used_hold)
            and _occupies_only_region(lock.board, 36)
        )
    ]
    candidates.sort(key=lambda lock: (lock.kappa, lock.frames, lock.input_sequence))
    return tuple(candidates[offset:offset + limit])


def _occupies_only_region(board: Board, start_row: int) -> bool:
    return all(not cell for row in board.grid[:start_row] for cell in row)


def _recovery_witnesses(
    line_clear_signatures: tuple[tuple[int, ...], ...],
    witness_signatures: tuple[RecoveryWitnessSignature, ...],
) -> tuple[RecoveryWitnessSignature, ...]:
    if witness_signatures:
        return witness_signatures
    return tuple((signature, ()) for signature in line_clear_signatures)


_PartitionPolicyKey = tuple[
    str,
    int,
    int,
    int,
    tuple[str, ...],
    int,
    int,
]


def _partition_policy_entries(
    board: Board,
    *,
    prefix: tuple[str, ...],
    unseen_length: int,
    horizons: tuple[int, ...],
    route_library: PcTransitionLibrary | None,
    candidate_limit: int,
    allow_hold: bool,
    handling: HandlingProfile,
    geometry_nodes: int,
    verification_nodes: int,
    max_partition_tails: int | None,
    recovery_line_clear_signatures: tuple[tuple[int, ...], ...],
    recovery_witness_signatures: tuple[RecoveryWitnessSignature, ...],
    verification_states: int,
    generic_recovery_fallback: bool,
) -> dict[_PartitionPolicyKey, BlitzPolicyEntry]:
    best_by_key: dict[_PartitionPolicyKey, BlitzPolicyEntry] = {}
    for horizon in horizons:
        try:
            policy = build_visible_boundary_legal_guarantee_policy(
                (board,),
                unseen_length=unseen_length,
                max_locks=horizon,
                route_library=route_library,
                candidate_limit=candidate_limit,
                allow_hold=allow_hold,
                handling=handling,
                geometry_nodes=geometry_nodes,
                verification_nodes=verification_nodes,
                max_tail_count=max_partition_tails,
                tail_prefix=prefix,
                entry_limit=candidate_limit,
                recovery_line_clear_signatures=recovery_line_clear_signatures,
                recovery_witness_signatures=recovery_witness_signatures,
                verification_states=verification_states,
                generic_recovery_fallback=generic_recovery_fallback,
            )
        except ValueError as exc:
            if (
                "unseen_length must be at least" not in str(exc)
                and "exceeds max_tail_count" not in str(exc)
            ):
                raise
            continue
        for entry in policy.entries:
            key = _partition_policy_key(entry)
            previous = best_by_key.get(key)
            if previous is None or _policy_entry_rank(entry) < _policy_entry_rank(previous):
                best_by_key[key] = entry
    return best_by_key


def _partition_policy_key(entry: BlitzPolicyEntry) -> _PartitionPolicyKey:
    return (
        entry.action.piece,
        entry.action.rot,
        entry.action.row,
        entry.action.col,
        entry.action.inputs,
        entry.lock_count,
        entry.lines_cleared,
    )


def _aggregate_partition_entry(
    observation: PcRouteObservation,
    entries: list[BlitzPolicyEntry],
) -> BlitzPolicyEntry:
    first = entries[0]
    loop_reentry = all(entry.loop_reentry for entry in entries)
    return BlitzPolicyEntry(
        observation=observation,
        action=BlitzPolicyAction(
            piece=first.action.piece,
            rot=first.action.rot,
            row=first.action.row,
            col=first.action.col,
            inputs=first.action.inputs,
            source="partitioned-finite-horizon-legal-pc",
            route_name=None,
            guaranteed=True,
        ),
        lock_count=first.lock_count,
        lines_cleared=first.lines_cleared,
        start_bag_index=observation.next_queue_bag_index,
        recovery="loop-reentry" if loop_reentry else "pc",
        loop_reentry=loop_reentry,
        exact_reentries=sum(entry.exact_reentries for entry in entries),
        family_reentries=sum(entry.family_reentries for entry in entries),
        phase_reentries=sum(entry.phase_reentries for entry in entries),
    )


def _observation_from_board(board: Board) -> PcRouteObservation:
    current = board.current.piece if board.current is not None else None
    return PcRouteObservation(
        current=current,
        hold=board.hold,
        preview=tuple(board._queue[:5]),
        next_queue_bag_index=board.pieces_dealt % 7,
    )


def _board_from_observation(observation: PcRouteObservation) -> Board:
    queue = []
    if observation.current is not None:
        queue.append(observation.current)
    queue.extend(observation.preview)
    board = Board(queue)
    board.hold = observation.hold
    board.pieces_dealt = observation.next_queue_bag_index
    return board


def _target_lock_from_observation(
    board: Board,
    target: PcTarget,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
) -> LegalLock | None:
    from .patterns import _target_lock

    return _target_lock(board, target, allow_hold=allow_hold, handling=handling)


def _candidate_legal_recovery_for_all_tails(
    board: Board,
    lock: LegalLock,
    tails: tuple[tuple[str, ...], ...],
    *,
    max_locks: int,
    route_library: PcTransitionLibrary | None,
    allow_hold: bool,
    handling: HandlingProfile,
    verification_nodes: int,
    recovery_line_clear_signatures: tuple[tuple[int, ...], ...],
    recovery_witness_signatures: tuple[RecoveryWitnessSignature, ...],
    verification_states: int,
    generic_recovery_fallback: bool,
) -> dict[str, int | bool] | None:
    from .oracle import solve_oracle_pc_completion

    visible = visible_player_board(board)
    exact_reentries = 0
    family_reentries = 0
    phase_reentries = 0
    loop_reentries = 0
    for tail in tails:
        full = clone_board(visible)
        full._queue.extend(tail)
        after = replay_inputs(full, lock.input_sequence, handling=handling)
        plan = None
        witnesses = _recovery_witnesses(
            recovery_line_clear_signatures,
            recovery_witness_signatures,
        )
        for line_clear_signature, surface_signature in witnesses:
            plan = solve_line_clear_sequence_pc(
                after,
                line_clear_signature,
                surface_signature=surface_signature,
                max_locks=max_locks - 1,
                allow_hold=allow_hold,
                handling=handling,
                max_nodes=verification_nodes,
                max_seen=verification_states,
            )
            if plan is not None:
                break
        if plan is None and (
            generic_recovery_fallback or not witnesses
        ):
            plan = solve_oracle_pc_completion(
                after,
                max_locks=max_locks - 1,
                allow_hold=allow_hold,
                handling=handling,
                max_nodes=verification_nodes,
            )
        if plan is None:
            return None
        if route_library is None:
            continue
        recovered = plan.locks[-1].board
        classification = route_library.classify_boundary_observation(
            _observation_from_board(recovered)
        )
        if classification.exact_routes:
            exact_reentries += 1
        if classification.family_routes:
            family_reentries += 1
        if classification.phase_routes:
            phase_reentries += 1
        if classification.reenters_loop:
            loop_reentries += 1
    return {
        "exact_reentries": exact_reentries,
        "family_reentries": family_reentries,
        "phase_reentries": phase_reentries,
        "loop_reentry": bool(tails) and loop_reentries == len(tails),
    }
