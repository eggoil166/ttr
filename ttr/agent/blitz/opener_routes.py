"""Loading the committed PCO opener route libraries.

The libraries themselves are built offline by ``build_opener_routes.py`` and
committed under ``data/blitz``. This module is the *play-time* half: where they
live, and how a caller turns them into the two ``PcTransitionLibrary`` objects
``RecoveryConfig`` wants.

It exists so that switching the committed opener on is configuration rather
than a code edit. Before it, the only loader was inside ``probe_pc_funnel.py``
and it reached into the build script for the paths, so nothing shipping could
use the feature without importing a generator.

**The opener stays off unless a caller asks for it.** Nothing here is called
from ``RecoveryConfig``'s defaults; ``opener_route_library`` and
``completion_route_library`` remain None until something passes them, and a
default ``RecoveryConfig()`` is byte-for-byte the policy it was before the
committed-opener work started.

Both stages hold the I on piece 1, so a configuration with
``RecoveryConfig.allow_hold=False`` cannot complete a route from either
library. See ``build_opener_routes``'s module docstring for what it does
instead of nothing.
"""

from __future__ import annotations

from pathlib import Path

from .patterns import PcTransitionLibrary, load_pc_routes_json

# Where build_opener_routes.py writes, and therefore where the committed
# artefacts are. Defined here rather than in the generator because the play
# path must not have to import a build script to find its own data; the
# generator imports these back.
OPENER_SETUP_ROUTE_PATH = Path("data/blitz/pco_setup_routes.json")
OPENER_COMPLETION_ROUTE_PATH = Path("data/blitz/pco_completion_routes.json")
OPENER_ROUTE_COVERAGE_PATH = Path("data/blitz/pco_route_coverage.json")


def load_opener_route_libraries(
    setup_path: str | Path | None = None,
    completion_path: str | Path | None = None,
) -> tuple[PcTransitionLibrary, PcTransitionLibrary]:
    """The (setup, completion) libraries, loaded from disk.

    Around 18 MB of JSON between them, so a caller sweeping many seeds should
    load once and share the result rather than calling this per seed.

    The two are loaded together on purpose. Stage 2 is reachable only from a
    residue stage 1 built, and a stage-1 library with no completions behind it
    spends six pieces per bag building a residue nothing finishes -- strictly
    worse than leaving the opener off. Callers that genuinely want one stage
    can still pass the libraries to ``RecoveryConfig`` independently; this
    helper does not make that the easy path.
    """
    setup = load_pc_routes_json(
        OPENER_SETUP_ROUTE_PATH if setup_path is None else setup_path
    )
    completion = load_pc_routes_json(
        OPENER_COMPLETION_ROUTE_PATH if completion_path is None else completion_path
    )
    return PcTransitionLibrary(setup), PcTransitionLibrary(completion)


# The chain libraries: a second perfect clear, from the bag-phase-5 empty board
# the opener lands on. Built by ``build_chain_routes.py``.
OPENER_CHAIN_BRIDGE_ROUTE_PATH = Path("data/blitz/pco_chain_bridge_routes.json")
OPENER_CHAIN_FINISH_ROUTE_PATH = Path("data/blitz/pco_chain_finish_routes.json")
OPENER_CHAIN_COVERAGE_PATH = Path("data/blitz/pco_chain_coverage.json")


def load_chained_route_libraries(
    setup_path: str | Path | None = None,
    completion_path: str | Path | None = None,
    bridge_path: str | Path | None = None,
    finish_path: str | Path | None = None,
) -> tuple[PcTransitionLibrary, PcTransitionLibrary]:
    """The opener libraries with the chain's routes folded in.

    Two libraries, not four, because the runtime has two slots: one consulted
    at every empty board and one at every residue. The chain's bridge belongs
    in the first and its setup and completion in the second, which is the same
    handoff the opener already uses -- ``_commit_library_route`` fires at every
    empty board, not only the game's first, and that is the whole reason
    chaining needs no new runtime path.

    **Opener routes go in first, and that is load-bearing.** Candidates are
    tried in library order and the first that runs is committed. The opener's
    routes carry exact five-deep keys and the chain's carry preview prefixes,
    so ``PcTransitionLibrary`` already returns exact matches ahead of prefix
    matches -- but the file order agrees with it rather than relying on it, so
    a chain route can never displace an opener route that also matched.
    """
    setup, completion = load_opener_route_libraries(setup_path, completion_path)
    bridges = load_pc_routes_json(
        OPENER_CHAIN_BRIDGE_ROUTE_PATH if bridge_path is None else bridge_path
    )
    finishes = load_pc_routes_json(
        OPENER_CHAIN_FINISH_ROUTE_PATH if finish_path is None else finish_path
    )
    return (
        PcTransitionLibrary(setup.routes + bridges),
        PcTransitionLibrary(completion.routes + finishes),
    )


# The 4 + 6 chain libraries: a second perfect clear built on the leftovers of
# bag 2 and finished out of bag 3. Written by ``build_leftover_routes.py``.
# Distinct from the OPENER_CHAIN_* paths above, which are the earlier
# bridge/finish attempt those constants still name.
LEFTOVER_STAGE_A_ROUTE_PATH = Path("data/blitz/pco_leftover_stage_a_routes.json")
LEFTOVER_STAGE_B_ROUTE_PATH = Path("data/blitz/pco_leftover_stage_b_routes.json")
LEFTOVER_COVERAGE_PATH = Path("data/blitz/pco_leftover_coverage.json")


def load_leftover_route_libraries(
    stage_a_path: str | Path | None = None,
    stage_b_path: str | Path | None = None,
) -> tuple[PcTransitionLibrary, PcTransitionLibrary]:
    """The (stage A, stage B) chain libraries, loaded from disk.

    Around 38 MB of JSON, dominated by stage B's 44,944 routes -- one per
    (shape, bag-3 ordering) over eleven shapes. A caller sweeping seeds should
    load once and share, as with the opener's.

    Loaded together for the same reason the opener's two are: stage B is
    reachable only from a residue stage A built, and stage A alone spends four
    pieces per landing building a shape nothing finishes. That is worse than
    leaving the chain off, because those four placements are chosen for the
    shape rather than for the stack.
    """
    stage_a = load_pc_routes_json(
        LEFTOVER_STAGE_A_ROUTE_PATH if stage_a_path is None else stage_a_path
    )
    stage_b = load_pc_routes_json(
        LEFTOVER_STAGE_B_ROUTE_PATH if stage_b_path is None else stage_b_path
    )
    return PcTransitionLibrary(stage_a), PcTransitionLibrary(stage_b)
