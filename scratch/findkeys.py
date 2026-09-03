import itertools
from collections import Counter
from build_chain_routes import build_stage_route, multiset_tilings, _stage_board
from build_leftover_routes import mask_cells, _LANDING_PHASE
for SHAPE in (1083389575680, 1083372929536):
    cells = mask_cells(SHAPE); til = multiset_tilings(cells, 4)
    hits = []; loose = []
    keys = [(h, "".join(t)) for h in "IJLOSTZ" for t in itertools.permutations("IJLOSTZ", 3)]
    for hold, t in keys:
        b = _stage_board(t[0], hold, t[1:], _LANDING_PHASE, 0)
        r = build_stage_route(b, cells, til, filled=frozenset(), name="p", locks=4,
                              preview_depth=2, pieces=Counter(hold + t), final_uses_hold=True)
        if r:
            hits.append((hold, t))
        elif build_stage_route(b, cells, til, filled=frozenset(), name="p", locks=4, preview_depth=2):
            loose.append((hold, t))
        if len(hits) >= 6 and len(loose) >= 3:
            break
    print(SHAPE, "constrained:", hits[:6], flush=True)
    print(SHAPE, "loose only :", loose[:3], flush=True)
