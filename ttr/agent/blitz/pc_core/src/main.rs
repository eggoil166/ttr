use std::collections::VecDeque;
use std::collections::{HashMap, HashSet};
use std::env;
use std::fmt::Write;

type Mask = u128;

const BOARD_ROWS: i8 = 40;
const BOARD_COLS: usize = 10;
const SPAWN_ROW: i8 = 18;
const SPAWN_COL: i8 = 4;
const ALL_PIECES: [Piece; 7] = [
    Piece::I,
    Piece::O,
    Piece::T,
    Piece::S,
    Piece::Z,
    Piece::J,
    Piece::L,
];

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum Piece {
    I,
    O,
    T,
    S,
    Z,
    J,
    L,
}

impl Piece {
    fn from_char(value: char) -> Option<Self> {
        match value {
            'I' => Some(Self::I),
            'O' => Some(Self::O),
            'T' => Some(Self::T),
            'S' => Some(Self::S),
            'Z' => Some(Self::Z),
            'J' => Some(Self::J),
            'L' => Some(Self::L),
            _ => None,
        }
    }

    fn as_char(self) -> char {
        match self {
            Self::I => 'I',
            Self::O => 'O',
            Self::T => 'T',
            Self::S => 'S',
            Self::Z => 'Z',
            Self::J => 'J',
            Self::L => 'L',
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Placement {
    rot: u8,
    row: i8,
    col: i8,
    mask: Mask,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ActiveState {
    rot: u8,
    row: i8,
    col: i8,
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct State {
    mask: Mask,
    current: Option<Piece>,
    hold: Option<Piece>,
    queue: Vec<Piece>,
}

#[derive(Clone, Copy, Debug)]
struct FirstAction {
    piece: Piece,
    rot: u8,
    row: i8,
    col: i8,
    used_hold: bool,
    mask_after: Mask,
    current_after: Option<Piece>,
    hold_after: Option<Piece>,
    consumed_queue: usize,
    lines_cleared: u8,
}

#[derive(Clone, Debug)]
struct RankedAction {
    action: FirstAction,
    goal_locks: u8,
    goal_lines: u8,
    signature: Vec<u8>,
    tested_tails: usize,
    successes: usize,
    states: usize,
    exhausted: bool,
}

#[derive(Clone, Debug)]
struct LockStep {
    piece: Piece,
    rot: u8,
    row: i16,
    col: i8,
    used_hold: bool,
    lines_cleared: u8,
}

#[derive(Clone, Debug)]
struct SolvedPlan {
    goal_locks: u8,
    goal_lines: u8,
    signature: Vec<u8>,
    tested_tails: usize,
    states: usize,
    exhausted: bool,
    locks: Vec<LockStep>,
}

#[derive(Clone, Debug)]
struct Completion {
    locks: Vec<LockStep>,
    end_state: State,
}

#[derive(Clone, Debug)]
struct ChainedPlan {
    plan: SolvedPlan,
    end_state: State,
}

#[derive(Clone, Debug)]
struct ChainSearchResult {
    pcs: usize,
    lines: usize,
    locks: usize,
    plans: Vec<SolvedPlan>,
    final_state: State,
    stopped_reason: &'static str,
}

#[derive(Clone, Debug)]
struct BridgeNode {
    state: State,
    locks: Vec<LockStep>,
}

#[derive(Clone, Debug)]
struct BridgeSearchResult {
    bridge_locks: Vec<LockStep>,
    pc_plan: Option<SolvedPlan>,
    final_state: State,
    checked: usize,
    expanded: usize,
    depth: usize,
    stopped_reason: &'static str,
}

#[derive(Clone, Debug)]
struct BridgeRankCandidate {
    first_lock: LockStep,
    tested_tails: usize,
    solved_tails: usize,
    checked: usize,
    expanded: usize,
    total_bridge_locks: usize,
    total_pc_locks: usize,
}

#[derive(Clone, Debug)]
struct BeliefRankCandidate {
    first_lock: LockStep,
    tested_tails: usize,
    solved_tails: usize,
    groups: usize,
    nodes: usize,
    terminal_checks: usize,
    exhausted: bool,
}

#[derive(Default)]
struct BeliefStats {
    nodes: usize,
    terminal_checks: usize,
    exhausted: bool,
}

impl RankedAction {
    fn probability_key(&self) -> (usize, usize) {
        (self.successes, self.tested_tails)
    }
}

struct Context {
    region_lines: u8,
    max_states: usize,
    include_soft_drop: bool,
    states: usize,
    exhausted: bool,
    memo: HashMap<(State, u8, u8, usize), bool>,
    placements: HashMap<(Piece, u8, Mask, bool), Vec<Placement>>,
    active_states: HashMap<(Piece, u8), Vec<ActiveState>>,
}

impl Context {
    fn new(region_lines: u8, max_states: usize, include_soft_drop: bool) -> Self {
        Self {
            region_lines,
            max_states,
            include_soft_drop,
            states: 0,
            exhausted: false,
            memo: HashMap::new(),
            placements: HashMap::new(),
            active_states: HashMap::new(),
        }
    }

    fn placements_for(&mut self, piece: Piece, occupied: Mask) -> Vec<Placement> {
        // Not cached by `occupied`: the board mask is ~unique per search node, so
        // an occupied-keyed cache never hits across nodes yet grows to millions
        // of entries. We recompute from the per-piece reachable active states
        // (which *are* cached) instead.
        if self.include_soft_drop {
            legal_soft_drop_placements(piece, occupied, self.region_lines)
        } else {
            let active_states = self.active_states_for(piece);
            legal_hard_drop_placements_from_states(
                piece,
                occupied,
                self.region_lines,
                &active_states,
            )
        }
    }

    fn active_states_for(&mut self, piece: Piece) -> Vec<ActiveState> {
        if let Some(states) = self.active_states.get(&(piece, self.region_lines)) {
            return states.clone();
        }
        let states = reachable_active_states(piece, self.region_lines);
        self.active_states
            .insert((piece, self.region_lines), states.clone());
        states
    }

    fn search_context_with_caches(&self) -> Self {
        Self {
            region_lines: self.region_lines,
            max_states: self.max_states,
            include_soft_drop: self.include_soft_drop,
            states: 0,
            exhausted: false,
            memo: HashMap::new(),
            placements: self.placements.clone(),
            active_states: self.active_states.clone(),
        }
    }

    fn absorb_placement_caches(&mut self, other: &Self) {
        self.placements = other.placements.clone();
        self.active_states = other.active_states.clone();
    }
}

#[derive(Clone, Debug)]
struct Args {
    current: Piece,
    hold: Option<Piece>,
    preview: Vec<Piece>,
    bag_index: usize,
    initial_mask: Mask,
    max_locks: u8,
    max_lines: u8,
    tail_limit: usize,
    candidate_limit: usize,
    max_states: usize,
    signatures: Vec<Vec<u8>>,
    include_soft_drop: bool,
    chain_pcs: usize,
    branch_limit: usize,
    total_locks: usize,
    bridge_locks: usize,
    bridge_beam: usize,
    bridge_candidate_limit: usize,
    bridge_check_limit: usize,
    bridge_check_min_depth: usize,
    bridge_tail_length: usize,
    bridge_first_candidate_limit: usize,
    belief_depth: usize,
    belief_tail_length: usize,
    belief_tail_prefix: Vec<Piece>,
    belief_node_limit: usize,
}

fn main() {
    match run() {
        Ok(output) => println!("{output}"),
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    }
}

fn run() -> Result<String, String> {
    let mut raw = env::args().skip(1);
    let command = raw.next().unwrap_or_else(|| "help".to_string());
    if command == "help" || command == "--help" || command == "-h" {
        return Ok(usage());
    }
    if command != "rank"
        && command != "solve"
        && command != "chain"
        && command != "bridge"
        && command != "bridge_rank"
        && command != "belief_rank"
    {
        return Err(format!("unknown command {command:?}\n{}", usage()));
    }
    let args = parse_args(raw.collect())?;
    if command == "rank" {
        let ranked = rank_boundary(&args)?;
        Ok(rank_json(&args, &ranked))
    } else if command == "solve" {
        let solved = solve_boundary(&args)?;
        Ok(solve_json(&args, &solved))
    } else if command == "chain" {
        let chained = chain_boundary(&args)?;
        Ok(chain_json(&args, &chained))
    } else if command == "bridge" {
        let bridged = bridge_boundary(&args)?;
        Ok(bridge_json(&args, &bridged))
    } else if command == "bridge_rank" {
        let ranked = bridge_rank_boundary(&args)?;
        Ok(bridge_rank_json(&args, &ranked))
    } else {
        let ranked = belief_rank_boundary(&args)?;
        Ok(belief_rank_json(&args, &ranked))
    }
}

fn usage() -> String {
    "usage: blitz_pc_core <rank|solve|chain|bridge|bridge_rank|belief_rank> --current T --hold - --preview IOSZJ --bag-index 1 [--max-locks 15] [--max-lines 6] [--tail-limit 240] [--candidate-limit 96] [--max-states 20000] [--signatures 1+1+2,2+2,1+3,4,2+2+2] [--soft-drop 0] [--chain-pcs 20] [--branch-limit 8] [--total-locks 200] [--bridge-locks 4] [--bridge-beam 200] [--bridge-candidate-limit 48] [--bridge-check-limit 200] [--bridge-check-min-depth 0] [--bridge-tail-length 0] [--bridge-first-candidate-limit 12] [--belief-depth 3] [--belief-tail-length 5] [--belief-tail-prefix JJ] [--belief-node-limit 50000]".to_string()
}

fn parse_args(tokens: Vec<String>) -> Result<Args, String> {
    let mut current = None;
    let mut hold = None;
    let mut preview = None;
    let mut bag_index = None;
    let mut initial_mask = 0;
    let mut max_locks = 15u8;
    let mut max_lines = 6u8;
    let mut tail_limit = 240usize;
    let mut candidate_limit = 96usize;
    let mut max_states = 20_000usize;
    let mut signatures = parse_signatures("1+1+2,2+2,1+3,4,2+2+2,2+1+1+2,2+2+1+1")?;
    let mut include_soft_drop = false;
    let mut chain_pcs = 20usize;
    let mut branch_limit = 8usize;
    let mut total_locks = 200usize;
    let mut bridge_locks = 4usize;
    let mut bridge_beam = 200usize;
    let mut bridge_candidate_limit = 48usize;
    let mut bridge_check_limit = 200usize;
    let mut bridge_check_min_depth = 0usize;
    let mut bridge_tail_length = 0usize;
    let mut bridge_first_candidate_limit = 12usize;
    let mut belief_depth = 3usize;
    let mut belief_tail_length = 5usize;
    let mut belief_tail_prefix = Vec::new();
    let mut belief_node_limit = 0usize;

    let mut index = 0;
    while index < tokens.len() {
        let key = &tokens[index];
        let value = tokens
            .get(index + 1)
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key.as_str() {
            "--current" => current = parse_piece_arg(value).map(Some)?,
            "--hold" => hold = Some(parse_optional_piece_arg(value)?),
            "--preview" => preview = Some(parse_piece_list(value)?),
            "--bag-index" => bag_index = Some(parse_usize(value, key)?),
            "--mask" => initial_mask = parse_mask(value, key)?,
            "--max-locks" => max_locks = parse_u8(value, key)?,
            "--max-lines" => max_lines = parse_u8(value, key)?,
            "--tail-limit" => tail_limit = parse_usize(value, key)?,
            "--candidate-limit" => candidate_limit = parse_usize(value, key)?,
            "--max-states" => max_states = parse_usize(value, key)?,
            "--signatures" => signatures = parse_signatures(value)?,
            "--soft-drop" => include_soft_drop = parse_bool(value, key)?,
            "--chain-pcs" => chain_pcs = parse_usize(value, key)?,
            "--branch-limit" => branch_limit = parse_usize(value, key)?,
            "--total-locks" => total_locks = parse_usize(value, key)?,
            "--bridge-locks" => bridge_locks = parse_usize(value, key)?,
            "--bridge-beam" => bridge_beam = parse_usize(value, key)?,
            "--bridge-candidate-limit" => bridge_candidate_limit = parse_usize(value, key)?,
            "--bridge-check-limit" => bridge_check_limit = parse_usize(value, key)?,
            "--bridge-check-min-depth" => bridge_check_min_depth = parse_usize(value, key)?,
            "--bridge-tail-length" => bridge_tail_length = parse_usize(value, key)?,
            "--bridge-first-candidate-limit" => {
                bridge_first_candidate_limit = parse_usize(value, key)?
            }
            "--belief-depth" => belief_depth = parse_usize(value, key)?,
            "--belief-tail-length" => belief_tail_length = parse_usize(value, key)?,
            "--belief-tail-prefix" => belief_tail_prefix = parse_piece_list(value)?,
            "--belief-node-limit" => belief_node_limit = parse_usize(value, key)?,
            _ => return Err(format!("unknown argument {key:?}")),
        }
        index += 2;
    }

    let current = current.ok_or_else(|| "--current is required".to_string())?;
    let preview = preview.ok_or_else(|| "--preview is required".to_string())?;
    let bag_index = bag_index.ok_or_else(|| "--bag-index is required".to_string())?;
    if bag_index >= 7 {
        return Err("--bag-index must be in [0, 6]".to_string());
    }
    if preview.len() > 512 {
        return Err("--preview is unexpectedly long".to_string());
    }
    if max_lines == 0 || max_lines > 12 {
        return Err("--max-lines must be in [1, 12]".to_string());
    }
    if usize::from(max_lines) * BOARD_COLS > 120 {
        return Err("--max-lines exceeds u128 mask capacity".to_string());
    }

    Ok(Args {
        current,
        hold: hold.unwrap_or(None),
        preview,
        bag_index,
        initial_mask,
        max_locks,
        max_lines,
        tail_limit,
        candidate_limit,
        max_states,
        signatures,
        include_soft_drop,
        chain_pcs,
        branch_limit,
        total_locks,
        bridge_locks,
        bridge_beam,
        bridge_candidate_limit,
        bridge_check_limit,
        bridge_check_min_depth,
        bridge_tail_length,
        bridge_first_candidate_limit,
        belief_depth,
        belief_tail_length,
        belief_tail_prefix,
        belief_node_limit,
    })
}

fn parse_piece_arg(value: &str) -> Result<Piece, String> {
    let mut chars = value.chars();
    let piece = chars
        .next()
        .and_then(Piece::from_char)
        .ok_or_else(|| format!("invalid piece {value:?}"))?;
    if chars.next().is_some() {
        return Err(format!("invalid piece {value:?}"));
    }
    Ok(piece)
}

fn parse_optional_piece_arg(value: &str) -> Result<Option<Piece>, String> {
    if value == "-" || value.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    parse_piece_arg(value).map(Some)
}

fn parse_piece_list(value: &str) -> Result<Vec<Piece>, String> {
    value.chars().map(parse_piece_char).collect()
}

fn parse_piece_char(value: char) -> Result<Piece, String> {
    Piece::from_char(value).ok_or_else(|| format!("invalid piece {value:?}"))
}

fn parse_u8(value: &str, key: &str) -> Result<u8, String> {
    value
        .parse::<u8>()
        .map_err(|_| format!("{key} must be an integer"))
}

fn parse_usize(value: &str, key: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|_| format!("{key} must be an integer"))
}

fn parse_bool(value: &str, key: &str) -> Result<bool, String> {
    match value {
        "1" | "true" | "True" | "yes" | "on" => Ok(true),
        "0" | "false" | "False" | "no" | "off" => Ok(false),
        _ => Err(format!("{key} must be a boolean")),
    }
}

fn parse_mask(value: &str, key: &str) -> Result<Mask, String> {
    let trimmed = value.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        return Mask::from_str_radix(hex, 16).map_err(|_| format!("{key} must be a u128 mask"));
    }
    trimmed
        .parse::<Mask>()
        .map_err(|_| format!("{key} must be a u128 mask"))
}

fn parse_signatures(value: &str) -> Result<Vec<Vec<u8>>, String> {
    if value == "any" || value.trim().is_empty() {
        return Ok(Vec::new());
    }
    value
        .split(',')
        .filter(|item| !item.trim().is_empty())
        .map(|signature| {
            signature
                .split('+')
                .map(|part| {
                    part.parse::<u8>()
                        .map_err(|_| format!("invalid line-clear signature {signature:?}"))
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect()
}

fn rank_boundary(args: &Args) -> Result<Vec<RankedAction>, String> {
    let mut ranked = Vec::new();
    for (goal_locks, goal_lines, signature) in goal_specs(args) {
        let queue_needed = usize::from(goal_locks)
            .saturating_add(1)
            .saturating_sub(args.preview.len());
        let tails = generate_tails_for_args(args, queue_needed)?;
        if tails.is_empty() {
            continue;
        }
        let first_actions = candidate_actions(
            first_actions(args, goal_locks, goal_lines),
            args.candidate_limit,
        );
        for action in first_actions {
            let Some(next_signature_index) = advance_signature(&signature, 0, action.lines_cleared)
            else {
                continue;
            };
            let next_remaining_lines = goal_lines.saturating_sub(action.lines_cleared);
            let mut context = Context::new(goal_lines, args.max_states, args.include_soft_drop);
            let mut successes = 0usize;
            for tail in &tails {
                let mut full_queue = args.preview.clone();
                full_queue.extend_from_slice(tail);
                let after_queue = full_queue
                    .get(action.consumed_queue..)
                    .unwrap_or(&[])
                    .to_vec();
                let state = State {
                    mask: action.mask_after,
                    current: action.current_after,
                    hold: action.hold_after,
                    queue: after_queue,
                };
                if has_completion(
                    state,
                    goal_locks.saturating_sub(1),
                    next_remaining_lines,
                    next_signature_index,
                    &signature,
                    &mut context,
                ) {
                    successes += 1;
                }
                if context.exhausted {
                    break;
                }
            }
            if successes > 0 {
                ranked.push(RankedAction {
                    action,
                    goal_locks,
                    goal_lines,
                    signature: signature.clone(),
                    tested_tails: tails.len(),
                    successes,
                    states: context.states,
                    exhausted: context.exhausted,
                });
            }
        }
    }

    ranked.sort_by(|left, right| compare_ranked(left, right));
    Ok(ranked)
}

fn solve_boundary(args: &Args) -> Result<Vec<SolvedPlan>, String> {
    let mut solved = Vec::new();
    for (goal_locks, goal_lines, signature) in goal_specs(args) {
        let queue_needed = usize::from(goal_locks)
            .saturating_add(1)
            .saturating_sub(args.preview.len());
        let tails = generate_tails_for_args(args, queue_needed)?;
        if tails.is_empty() {
            continue;
        }
        let first_actions = candidate_actions(
            first_actions(args, goal_locks, goal_lines),
            args.candidate_limit,
        );
        for action in first_actions {
            let Some(next_signature_index) = advance_signature(&signature, 0, action.lines_cleared)
            else {
                continue;
            };
            let next_remaining_lines = goal_lines.saturating_sub(action.lines_cleared);
            let mut context = Context::new(goal_lines, args.max_states, args.include_soft_drop);
            let mut tested_tails = 0usize;
            let mut found_locks = None;
            for tail in &tails {
                tested_tails += 1;
                let mut full_queue = args.preview.clone();
                full_queue.extend_from_slice(tail);
                let after_queue = full_queue
                    .get(action.consumed_queue..)
                    .unwrap_or(&[])
                    .to_vec();
                let mut locks = vec![lock_step_from_action(&action, goal_lines)];
                if action.mask_after == 0
                    && next_remaining_lines == 0
                    && signature_complete(&signature, next_signature_index)
                {
                    found_locks = Some(locks);
                    break;
                }
                let state = State {
                    mask: action.mask_after,
                    current: action.current_after,
                    hold: action.hold_after,
                    queue: after_queue,
                };
                if let Some(mut suffix) = find_completion(
                    state,
                    goal_locks.saturating_sub(1),
                    next_remaining_lines,
                    next_signature_index,
                    &signature,
                    &mut context,
                ) {
                    locks.append(&mut suffix);
                    found_locks = Some(locks);
                    break;
                }
                if context.exhausted {
                    break;
                }
            }
            if let Some(locks) = found_locks {
                solved.push(SolvedPlan {
                    goal_locks,
                    goal_lines,
                    signature: signature.clone(),
                    tested_tails,
                    states: context.states,
                    exhausted: context.exhausted,
                    locks,
                });
            }
        }
    }

    solved.sort_by(|left, right| compare_solved(left, right));
    Ok(solved)
}

fn chain_boundary(args: &Args) -> Result<ChainSearchResult, String> {
    let state = State {
        mask: args.initial_mask,
        current: Some(args.current),
        hold: args.hold,
        queue: args.preview.clone(),
    };
    let mut memo = HashMap::new();
    Ok(chain_search_state(
        state,
        args,
        args.chain_pcs,
        args.total_locks,
        &mut memo,
    ))
}

fn chain_search_state(
    state: State,
    args: &Args,
    remaining_pcs: usize,
    remaining_locks: usize,
    memo: &mut HashMap<(State, usize, usize), ChainSearchResult>,
) -> ChainSearchResult {
    if remaining_pcs == 0 {
        return ChainSearchResult {
            pcs: 0,
            lines: 0,
            locks: 0,
            plans: Vec::new(),
            final_state: state,
            stopped_reason: "max_pcs",
        };
    }
    if remaining_locks == 0 {
        return ChainSearchResult {
            pcs: 0,
            lines: 0,
            locks: 0,
            plans: Vec::new(),
            final_state: state,
            stopped_reason: "max_total_locks",
        };
    }
    if state.current.is_none() {
        return ChainSearchResult {
            pcs: 0,
            lines: 0,
            locks: 0,
            plans: Vec::new(),
            final_state: state,
            stopped_reason: "queue_exhausted",
        };
    }
    let key = (state.clone(), remaining_pcs, remaining_locks);
    if let Some(cached) = memo.get(&key) {
        return cached.clone();
    }

    let plans = pc_plans_for_state(&state, args, remaining_locks);
    let mut best: Option<ChainSearchResult> = None;
    let mut accepted = 0usize;
    for chained in plans {
        let plan_locks = chained.plan.locks.len();
        if plan_locks == 0 || plan_locks > remaining_locks {
            continue;
        }
        accepted += 1;
        let child = chain_search_state(
            chained.end_state.clone(),
            args,
            remaining_pcs - 1,
            remaining_locks - plan_locks,
            memo,
        );
        let mut combined_plans = Vec::with_capacity(child.plans.len() + 1);
        combined_plans.push(chained.plan.clone());
        combined_plans.extend(child.plans.clone());
        let candidate = ChainSearchResult {
            pcs: 1 + child.pcs,
            lines: usize::from(chained.plan.goal_lines) + child.lines,
            locks: plan_locks + child.locks,
            plans: combined_plans,
            final_state: child.final_state,
            stopped_reason: child.stopped_reason,
        };
        if best
            .as_ref()
            .map(|current| better_chain(&candidate, current))
            .unwrap_or(true)
        {
            best = Some(candidate);
        }
        if args.branch_limit > 0 && accepted >= args.branch_limit {
            break;
        }
    }
    let result = best.unwrap_or(ChainSearchResult {
        pcs: 0,
        lines: 0,
        locks: 0,
        plans: Vec::new(),
        final_state: state,
        stopped_reason: "no_pc",
    });
    memo.insert(key, result.clone());
    result
}

fn bridge_boundary(args: &Args) -> Result<BridgeSearchResult, String> {
    let initial = State {
        mask: args.initial_mask,
        current: Some(args.current),
        hold: args.hold,
        queue: args.preview.clone(),
    };
    let mut placement_context = Context::new(args.max_lines, args.max_states, args.include_soft_drop);
    let mut pc_cache = HashMap::new();
    Ok(bridge_search_from_state(
        initial,
        args,
        args.bridge_locks,
        args.bridge_check_min_depth,
        &mut placement_context,
        &mut pc_cache,
    ))
}

fn bridge_search_from_state(
    initial: State,
    args: &Args,
    max_bridge_locks: usize,
    check_min_depth: usize,
    placement_context: &mut Context,
    pc_cache: &mut HashMap<State, Option<ChainedPlan>>,
) -> BridgeSearchResult {
    let mut frontier = vec![BridgeNode {
        state: initial.clone(),
        locks: Vec::new(),
    }];
    let mut seen = HashSet::new();
    seen.insert(initial.clone());
    let mut checked = 0usize;
    let mut expanded = 0usize;

    for depth in 0..=max_bridge_locks {
        frontier.sort_by_key(|node| bridge_node_rank(node, args));
        if depth >= check_min_depth {
            let check_limit = if args.bridge_check_limit == 0 {
                frontier.len()
            } else {
                args.bridge_check_limit.min(frontier.len())
            };
            for node in frontier.iter().take(check_limit) {
                checked += 1;
                let chained = if let Some(cached) = pc_cache.get(&node.state) {
                    cached.clone()
                } else {
                    let value = pc_completion_for_bridge_state(&node.state, args);
                    pc_cache.insert(node.state.clone(), value.clone());
                    value
                };
                if let Some(chained) = chained {
                    return BridgeSearchResult {
                        bridge_locks: node.locks.clone(),
                        pc_plan: Some(chained.plan),
                        final_state: chained.end_state,
                        checked,
                        expanded,
                        depth,
                        stopped_reason: "found",
                    };
                }
            }
        }
        if depth >= max_bridge_locks {
            break;
        }

        let mut candidates = Vec::new();
        for node in &frontier {
            let mut successors = bridge_successors(node, args, placement_context);
            expanded += successors.len();
            candidates.append(&mut successors);
        }
        candidates.sort_by_key(|node| bridge_node_rank(node, args));

        let mut next_frontier = Vec::new();
        for candidate in candidates {
            if !seen.insert(candidate.state.clone()) {
                continue;
            }
            next_frontier.push(candidate);
            if args.bridge_beam > 0 && next_frontier.len() >= args.bridge_beam {
                break;
            }
        }
        frontier = next_frontier;
        if frontier.is_empty() {
            return BridgeSearchResult {
                bridge_locks: Vec::new(),
                pc_plan: None,
                final_state: initial,
                checked,
                expanded,
                depth,
                stopped_reason: "no_bridge_states",
            };
        }
    }

    BridgeSearchResult {
        bridge_locks: Vec::new(),
        pc_plan: None,
        final_state: initial,
        checked,
        expanded,
        depth: max_bridge_locks,
        stopped_reason: "no_pc",
    }
}

fn bridge_rank_boundary(args: &Args) -> Result<Vec<BridgeRankCandidate>, String> {
    if args.bridge_first_candidate_limit == 0 {
        return Ok(Vec::new());
    }
    let tails = generate_tails_for_args(args, args.bridge_tail_length)?;
    if tails.is_empty() {
        return Ok(Vec::new());
    }
    let initial = State {
        mask: args.initial_mask,
        current: Some(args.current),
        hold: args.hold,
        queue: args.preview.clone(),
    };
    let root = BridgeNode {
        state: initial,
        locks: Vec::new(),
    };
    let mut first_args = args.clone();
    first_args.bridge_candidate_limit = args.bridge_first_candidate_limit;
    let mut context = Context::new(args.max_lines, args.max_states, args.include_soft_drop);
    let first_nodes = diverse_bridge_first_nodes(
        bridge_successors_unlimited(&root, &first_args, &mut context),
        args.bridge_first_candidate_limit,
    );
    let mut pc_cache: HashMap<State, Option<ChainedPlan>> = HashMap::new();
    let mut ranked = Vec::new();
    for node in first_nodes {
        let Some(first_lock) = node.locks.last().cloned() else {
            continue;
        };
        let mut candidate = BridgeRankCandidate {
            first_lock,
            tested_tails: tails.len(),
            solved_tails: 0,
            checked: 0,
            expanded: 0,
            total_bridge_locks: 0,
            total_pc_locks: 0,
        };
        for tail in &tails {
            let mut state = node.state.clone();
            state.queue.extend_from_slice(tail);
            let result = bridge_search_from_state(
                state,
                args,
                args.bridge_locks.saturating_sub(1),
                args.bridge_check_min_depth.saturating_sub(1),
                &mut context,
                &mut pc_cache,
            );
            candidate.checked += result.checked;
            candidate.expanded += result.expanded;
            if let Some(plan) = result.pc_plan {
                candidate.solved_tails += 1;
                candidate.total_bridge_locks += result.bridge_locks.len();
                candidate.total_pc_locks += plan.locks.len();
            }
        }
        ranked.push(candidate);
    }
    ranked.sort_by(|left, right| compare_bridge_ranked(left, right));
    Ok(ranked)
}

fn belief_rank_boundary(args: &Args) -> Result<Vec<BeliefRankCandidate>, String> {
    if args.belief_depth == 0 || args.candidate_limit == 0 || args.max_locks == 0 {
        return Ok(Vec::new());
    }
    let tails = generate_tails_for_args_with_prefix(
        args,
        args.belief_tail_length,
        &args.belief_tail_prefix,
    )?;
    if tails.is_empty() {
        return Ok(Vec::new());
    }

    let visible_initial = State {
        mask: args.initial_mask,
        current: Some(args.current),
        hold: args.hold,
        queue: args.preview.clone(),
    };
    let mut full_states = Vec::with_capacity(tails.len());
    for tail in &tails {
        let mut queue = args.preview.clone();
        queue.extend_from_slice(tail);
        full_states.push(State {
            mask: args.initial_mask,
            current: Some(args.current),
            hold: args.hold,
            queue,
        });
    }

    let mut context = Context::new(args.max_lines, args.max_states, args.include_soft_drop);
    let first_nodes = belief_candidate_nodes(
        &visible_initial,
        args,
        &mut context,
        args.candidate_limit,
    );
    let mut ranked = Vec::new();
    let mut best_solved = 0usize;
    for node in first_nodes {
        let Some(first_lock) = node.locks.last().cloned() else {
            continue;
        };
        let mut after_states = Vec::with_capacity(full_states.len());
        let mut applies = true;
        for state in &full_states {
            if let Some(after) = apply_lock_step_to_state(state, &first_lock, args, &mut context) {
                after_states.push(after);
            } else {
                applies = false;
                break;
            }
        }
        if !applies {
            continue;
        }
        let groups = group_by_visible_state(&after_states, args);
        let mut memo: HashMap<(Vec<State>, usize, usize), usize> = HashMap::new();
        let mut terminal_cache: HashMap<(State, usize), bool> = HashMap::new();
        let mut stats = BeliefStats::default();
        let mut solved = 0usize;
        for group_index in 0..groups.len() {
            let remaining_possible: usize = groups[group_index..].iter().map(Vec::len).sum();
            if solved + remaining_possible < best_solved {
                break;
            }
            solved += belief_solve_group(
                &groups[group_index],
                args,
                usize::from(args.max_locks.saturating_sub(1)),
                args.belief_depth.saturating_sub(1),
                &mut context,
                &mut memo,
                &mut terminal_cache,
                &mut stats,
            );
        }
        best_solved = best_solved.max(solved);
        ranked.push(BeliefRankCandidate {
            first_lock,
            tested_tails: tails.len(),
            solved_tails: solved,
            groups: groups.len(),
            nodes: stats.nodes,
            terminal_checks: stats.terminal_checks,
            exhausted: stats.exhausted,
        });
    }
    ranked.sort_by(|left, right| compare_belief_ranked(left, right));
    Ok(ranked)
}

fn belief_solve_group(
    boards: &[State],
    args: &Args,
    remaining_locks: usize,
    decision_depth: usize,
    context: &mut Context,
    memo: &mut HashMap<(Vec<State>, usize, usize), usize>,
    terminal_cache: &mut HashMap<(State, usize), bool>,
    stats: &mut BeliefStats,
) -> usize {
    if boards.is_empty() {
        return 0;
    }
    if belief_work_exhausted(args, stats) {
        stats.exhausted = true;
        return 0;
    }
    let key_states: Vec<_> = boards
        .iter()
        .map(|state| truncated_state(state, remaining_locks + args.preview.len() + 2))
        .collect();
    let key = (key_states, remaining_locks, decision_depth);
    if let Some(cached) = memo.get(&key) {
        return *cached;
    }
    stats.nodes += 1;

    let terminal = terminal_pc_count(boards, args, remaining_locks, terminal_cache, stats);
    if terminal == boards.len() || decision_depth == 0 || remaining_locks == 0 || stats.exhausted {
        memo.insert(key, terminal);
        return terminal;
    }

    let visible = visible_state_key(&boards[0], args);
    let recursive_limit = args.branch_limit.min(args.candidate_limit).max(1);
    let candidates = belief_candidate_nodes(&visible, args, context, recursive_limit);
    let mut best = terminal;
    for node in candidates {
        let Some(lock) = node.locks.last().cloned() else {
            continue;
        };
        let mut after_states = Vec::with_capacity(boards.len());
        let mut applies = true;
        for board in boards {
            if let Some(after) = apply_lock_step_to_state(board, &lock, args, context) {
                after_states.push(after);
            } else {
                applies = false;
                break;
            }
        }
        if !applies {
            continue;
        }
        let groups = group_by_visible_state(&after_states, args);
        let mut solved = 0usize;
        for group_index in 0..groups.len() {
            let remaining_possible: usize = groups[group_index..].iter().map(Vec::len).sum();
            if solved + remaining_possible <= best {
                break;
            }
            solved += belief_solve_group(
                &groups[group_index],
                args,
                remaining_locks.saturating_sub(1),
                decision_depth.saturating_sub(1),
                context,
                memo,
                terminal_cache,
                stats,
            );
        }
        best = best.max(solved);
        if best == boards.len() || stats.exhausted {
            break;
        }
    }

    memo.insert(key, best);
    best
}

fn terminal_pc_count(
    boards: &[State],
    args: &Args,
    remaining_locks: usize,
    terminal_cache: &mut HashMap<(State, usize), bool>,
    stats: &mut BeliefStats,
) -> usize {
    let mut successes = 0usize;
    for state in boards {
        if stats.exhausted {
            break;
        }
        if belief_terminal_pc(state, args, remaining_locks, terminal_cache, stats) {
            successes += 1;
        }
    }
    successes
}

fn belief_terminal_pc(
    state: &State,
    args: &Args,
    remaining_locks: usize,
    terminal_cache: &mut HashMap<(State, usize), bool>,
    stats: &mut BeliefStats,
) -> bool {
    if state.mask == 0 {
        return true;
    }
    if remaining_locks == 0 || state.current.is_none() {
        return false;
    }
    let key = (
        truncated_state(state, remaining_locks + args.preview.len() + 2),
        remaining_locks,
    );
    if let Some(cached) = terminal_cache.get(&key) {
        return *cached;
    }
    if belief_work_exhausted(args, stats) {
        stats.exhausted = true;
        return false;
    }
    stats.terminal_checks += 1;
    let found = has_pc_completion_for_state(state, args, remaining_locks);
    terminal_cache.insert(key, found);
    found
}

fn belief_work_exhausted(args: &Args, stats: &BeliefStats) -> bool {
    args.belief_node_limit > 0
        && stats.nodes.saturating_add(stats.terminal_checks) >= args.belief_node_limit
}

fn belief_candidate_nodes(
    visible: &State,
    args: &Args,
    context: &mut Context,
    limit: usize,
) -> Vec<BridgeNode> {
    if limit == 0 {
        return Vec::new();
    }
    let root = BridgeNode {
        state: visible.clone(),
        locks: Vec::new(),
    };
    diverse_bridge_first_nodes(bridge_successors_unlimited(&root, args, context), limit)
}

fn apply_lock_step_to_state(
    state: &State,
    lock: &LockStep,
    args: &Args,
    context: &mut Context,
) -> Option<State> {
    let target_row = lock.row - (40 - i16::from(args.max_lines));
    if target_row < i16::from(i8::MIN) || target_row > i16::from(i8::MAX) {
        return None;
    }
    for (piece, used_hold, next_current, next_hold, next_queue) in piece_choices_with_hold(state) {
        if piece != lock.piece || used_hold != lock.used_hold {
            continue;
        }
        for placement in context.placements_for(piece, state.mask) {
            if placement.rot != lock.rot
                || i16::from(placement.row) != target_row
                || placement.col != lock.col
                || placement.mask & state.mask != 0
            {
                continue;
            }
            let (after_mask, _cleared) = clear_full_rows(state.mask | placement.mask, args.max_lines);
            if !mask_fits_region(after_mask, args.max_lines) {
                return None;
            }
            return Some(State {
                mask: after_mask,
                current: next_current,
                hold: next_hold,
                queue: next_queue,
            });
        }
    }
    None
}

fn group_by_visible_state(states: &[State], args: &Args) -> Vec<Vec<State>> {
    let mut groups: HashMap<State, Vec<State>> = HashMap::new();
    for state in states {
        groups
            .entry(visible_state_key(state, args))
            .or_default()
            .push(state.clone());
    }
    let mut grouped: Vec<_> = groups.into_values().collect();
    grouped.sort_by_key(|group| visible_state_key(&group[0], args));
    grouped
}

fn visible_state_key(state: &State, args: &Args) -> State {
    truncated_state(state, args.preview.len())
}

fn truncated_state(state: &State, queue_len: usize) -> State {
    State {
        mask: state.mask,
        current: state.current,
        hold: state.hold,
        queue: state.queue.iter().take(queue_len).copied().collect(),
    }
}

fn pc_completion_for_bridge_state(state: &State, args: &Args) -> Option<ChainedPlan> {
    pc_plans_for_state(state, args, usize::from(args.max_locks))
        .into_iter()
        .next()
}

fn has_pc_completion_for_state(
    state: &State,
    args: &Args,
    remaining_locks_budget: usize,
) -> bool {
    let Some(current) = state.current else {
        return false;
    };
    let local_max_locks = args.max_locks.min(remaining_locks_budget.min(255) as u8);
    let mut preview = state.queue.clone();
    let sentinel_queue_len = usize::from(local_max_locks)
        + if state.hold.is_none() { 1 } else { 0 };
    while preview.len() < sentinel_queue_len {
        preview.push(Piece::I);
    }
    let local_args = Args {
        current,
        hold: state.hold,
        preview,
        bag_index: 0,
        initial_mask: state.mask,
        max_locks: local_max_locks,
        max_lines: args.max_lines,
        tail_limit: 1,
        candidate_limit: args.branch_limit.min(args.candidate_limit).max(1),
        max_states: args.max_states,
        signatures: args.signatures.clone(),
        include_soft_drop: args.include_soft_drop,
        chain_pcs: args.chain_pcs,
        branch_limit: args.branch_limit,
        total_locks: args.total_locks,
        bridge_locks: args.bridge_locks,
        bridge_beam: args.bridge_beam,
        bridge_candidate_limit: args.bridge_candidate_limit,
        bridge_check_limit: args.bridge_check_limit,
        bridge_check_min_depth: args.bridge_check_min_depth,
        bridge_tail_length: args.bridge_tail_length,
        bridge_first_candidate_limit: args.bridge_first_candidate_limit,
        belief_depth: args.belief_depth,
        belief_tail_length: args.belief_tail_length,
        belief_tail_prefix: args.belief_tail_prefix.clone(),
        belief_node_limit: args.belief_node_limit,
    };
    for (goal_locks, goal_lines, signature) in goal_specs(&local_args) {
        let first_actions = candidate_actions(
            first_actions(&local_args, goal_locks, goal_lines),
            local_args.candidate_limit,
        );
        let mut cache_context = Context::new(
            goal_lines,
            local_args.max_states,
            local_args.include_soft_drop,
        );
        for action in first_actions {
            let Some(next_signature_index) = advance_signature(&signature, 0, action.lines_cleared)
            else {
                continue;
            };
            let next_remaining_lines = goal_lines.saturating_sub(action.lines_cleared);
            if action.mask_after == 0
                && next_remaining_lines == 0
                && signature_complete(&signature, next_signature_index)
            {
                return true;
            }
            let after_queue = local_args
                .preview
                .get(action.consumed_queue..)
                .unwrap_or(&[])
                .to_vec();
            let mut context = cache_context.search_context_with_caches();
            if has_completion(
                State {
                    mask: action.mask_after,
                    current: action.current_after,
                    hold: action.hold_after,
                    queue: after_queue,
                },
                goal_locks.saturating_sub(1),
                next_remaining_lines,
                next_signature_index,
                &signature,
                &mut context,
            ) {
                return true;
            }
            cache_context.absorb_placement_caches(&context);
        }
    }
    false
}

fn bridge_goal_specs(mask: Mask, args: &Args) -> Vec<(u8, u8, Vec<u8>)> {
    let filled = mask.count_ones() as u8;
    let mut goals = Vec::new();
    if args.signatures.is_empty() {
        for (locks, lines) in pc_goals(filled, args.max_locks, args.max_lines) {
            if mask_fits_region(mask, lines) {
                goals.push((locks, lines, Vec::new()));
            }
        }
        return goals;
    }
    for signature in &args.signatures {
        let lines = signature.iter().copied().sum::<u8>();
        if lines == 0 || lines > args.max_lines || !mask_fits_region(mask, lines) {
            continue;
        }
        let cells = lines * BOARD_COLS as u8;
        if cells <= filled || (cells - filled) % 4 != 0 {
            continue;
        }
        let locks = (cells - filled) / 4;
        if locks <= args.max_locks {
            goals.push((locks, lines, signature.clone()));
        }
    }
    goals.sort_by_key(|item| (item.0, item.1, item.2.clone()));
    goals
}

fn bridge_successors(
    node: &BridgeNode,
    args: &Args,
    context: &mut Context,
) -> Vec<BridgeNode> {
    let mut successors = bridge_successors_unlimited(node, args, context);
    successors.sort_by_key(|node| bridge_node_rank(node, args));
    if args.bridge_candidate_limit > 0 && successors.len() > args.bridge_candidate_limit {
        successors.truncate(args.bridge_candidate_limit);
    }
    successors
}

fn bridge_successors_unlimited(
    node: &BridgeNode,
    args: &Args,
    context: &mut Context,
) -> Vec<BridgeNode> {
    let mut successors = Vec::new();
    for (piece, used_hold, next_current, next_hold, next_queue) in piece_choices_with_hold(&node.state)
    {
        for placement in context.placements_for(piece, node.state.mask) {
            if placement.mask & node.state.mask != 0 {
                continue;
            }
            let (after_mask, cleared) =
                clear_full_rows(node.state.mask | placement.mask, args.max_lines);
            if after_mask == 0 || !mask_fits_region(after_mask, args.max_lines) {
                continue;
            }
            let mut locks = node.locks.clone();
            locks.push(lock_step_from_placement(
                piece,
                used_hold,
                placement,
                args.max_lines,
                cleared,
            ));
            successors.push(BridgeNode {
                state: State {
                    mask: after_mask,
                    current: next_current,
                    hold: next_hold,
                    queue: next_queue.clone(),
                },
                locks,
            });
        }
    }
    successors.sort_by_key(|node| bridge_node_rank(node, args));
    successors
}

fn diverse_bridge_first_nodes(nodes: Vec<BridgeNode>, limit: usize) -> Vec<BridgeNode> {
    if limit == 0 || nodes.len() <= limit {
        return nodes;
    }
    let mut selected = Vec::new();
    let mut used = HashSet::new();
    let prefix = limit.div_ceil(4).min(nodes.len());
    for index in 0..prefix {
        if used.insert(index) {
            selected.push(nodes[index].clone());
        }
    }

    let mut sources: HashMap<(Piece, bool), Vec<usize>> = HashMap::new();
    for (index, node) in nodes.iter().enumerate() {
        let Some(lock) = node.locks.last() else {
            continue;
        };
        sources
            .entry((lock.piece, lock.used_hold))
            .or_default()
            .push(index);
    }
    let mut source_keys: Vec<_> = sources.keys().copied().collect();
    source_keys.sort_by_key(|key| sources[key][0]);
    let per_source = limit.div_ceil(source_keys.len().max(1)).max(1);
    for source in &source_keys {
        let Some(source_indices) = sources.get(source) else {
            continue;
        };
        let mut local_groups: HashMap<(u8, i8), Vec<usize>> = HashMap::new();
        for index in source_indices {
            let Some(lock) = nodes[*index].locks.last() else {
                continue;
            };
            let band = (lock.col + 20).div_euclid(2);
            local_groups.entry((lock.rot, band)).or_default().push(*index);
        }
        let mut local_keys: Vec<_> = local_groups.keys().copied().collect();
        local_keys.sort_by_key(|key| local_groups[key][0]);
        let mut added = 0usize;
        let mut round = 0usize;
        while added < per_source && selected.len() < limit {
            let before = added;
            for key in &local_keys {
                let Some(group) = local_groups.get(key) else {
                    continue;
                };
                if group.is_empty() {
                    continue;
                }
                let index = group[round % group.len()];
                if used.insert(index) {
                    selected.push(nodes[index].clone());
                    added += 1;
                    if added >= per_source || selected.len() >= limit {
                        break;
                    }
                }
            }
            if added == before {
                break;
            }
            round += 1;
        }
    }
    if selected.len() < limit {
        for (index, node) in nodes.into_iter().enumerate() {
            if used.insert(index) {
                selected.push(node);
                if selected.len() >= limit {
                    break;
                }
            }
        }
    }
    selected
}

fn bridge_node_rank(node: &BridgeNode, args: &Args) -> (u8, u8, u8, u8, u8, usize, Mask) {
    let goals = bridge_goal_specs(node.state.mask, args);
    let (goal_missing, goal_locks, goal_lines) = goals
        .first()
        .map(|(locks, lines, _signature)| (0, *locks, *lines))
        .unwrap_or((1, u8::MAX, u8::MAX));
    let sealed = sealed_empty_count(node.state.mask, args.max_lines);
    let (_column_holes, max_height, bumpiness) = mask_rank(node.state.mask, args.max_lines);
    (
        goal_missing,
        goal_locks,
        sealed,
        max_height,
        bumpiness,
        node.locks.len(),
        node.state.mask ^ Mask::from(goal_lines),
    )
}

fn pc_plans_for_state(
    state: &State,
    args: &Args,
    remaining_locks_budget: usize,
) -> Vec<ChainedPlan> {
    let Some(current) = state.current else {
        return Vec::new();
    };
    let local_args = Args {
        current,
        hold: state.hold,
        preview: state.queue.clone(),
        bag_index: 0,
        initial_mask: state.mask,
        max_locks: args.max_locks.min(remaining_locks_budget.min(255) as u8),
        max_lines: args.max_lines,
        tail_limit: 1,
        candidate_limit: args.candidate_limit,
        max_states: args.max_states,
        signatures: args.signatures.clone(),
        include_soft_drop: args.include_soft_drop,
        chain_pcs: args.chain_pcs,
        branch_limit: args.branch_limit,
        total_locks: args.total_locks,
        bridge_locks: args.bridge_locks,
        bridge_beam: args.bridge_beam,
        bridge_candidate_limit: args.bridge_candidate_limit,
        bridge_check_limit: args.bridge_check_limit,
        bridge_check_min_depth: args.bridge_check_min_depth,
        bridge_tail_length: args.bridge_tail_length,
        bridge_first_candidate_limit: args.bridge_first_candidate_limit,
        belief_depth: args.belief_depth,
        belief_tail_length: args.belief_tail_length,
        belief_tail_prefix: args.belief_tail_prefix.clone(),
        belief_node_limit: args.belief_node_limit,
    };
    let mut solved = Vec::new();
    for (goal_locks, goal_lines, signature) in goal_specs(&local_args) {
        let first_actions = candidate_actions(
            first_actions(&local_args, goal_locks, goal_lines),
            local_args.candidate_limit,
        );
        for action in first_actions {
            let Some(next_signature_index) = advance_signature(&signature, 0, action.lines_cleared)
            else {
                continue;
            };
            let next_remaining_lines = goal_lines.saturating_sub(action.lines_cleared);
            let mut context = Context::new(
                goal_lines,
                local_args.max_states,
                local_args.include_soft_drop,
            );
            let after_queue = local_args
                .preview
                .get(action.consumed_queue..)
                .unwrap_or(&[])
                .to_vec();
            let mut locks = vec![lock_step_from_action(&action, goal_lines)];
            let end_state = State {
                mask: action.mask_after,
                current: action.current_after,
                hold: action.hold_after,
                queue: after_queue,
            };
            let completion = if action.mask_after == 0
                && next_remaining_lines == 0
                && signature_complete(&signature, next_signature_index)
            {
                Some(Completion {
                    locks: Vec::new(),
                    end_state,
                })
            } else {
                find_completion_end(
                    end_state,
                    goal_locks.saturating_sub(1),
                    next_remaining_lines,
                    next_signature_index,
                    &signature,
                    &mut context,
                )
            };
            if let Some(mut completion) = completion {
                locks.append(&mut completion.locks);
                solved.push(ChainedPlan {
                    plan: SolvedPlan {
                        goal_locks,
                        goal_lines,
                        signature: signature.clone(),
                        tested_tails: 1,
                        states: context.states,
                        exhausted: context.exhausted,
                        locks,
                    },
                    end_state: completion.end_state,
                });
            }
        }
    }
    solved.sort_by(|left, right| compare_solved(&left.plan, &right.plan));
    let mut seen_end_states = HashSet::new();
    solved.retain(|plan| seen_end_states.insert(plan.end_state.clone()));
    solved
}

fn compare_ranked(left: &RankedAction, right: &RankedAction) -> std::cmp::Ordering {
    let left_prob = left.probability_key();
    let right_prob = right.probability_key();
    let cross_left = left_prob.0 * right_prob.1;
    let cross_right = right_prob.0 * left_prob.1;
    cross_right
        .cmp(&cross_left)
        .then_with(|| left.exhausted.cmp(&right.exhausted))
        .then_with(|| left.goal_locks.cmp(&right.goal_locks))
        .then_with(|| left.signature.cmp(&right.signature))
        .then_with(|| left.action.used_hold.cmp(&right.action.used_hold))
        .then_with(|| left.action.piece.cmp(&right.action.piece))
        .then_with(|| left.action.rot.cmp(&right.action.rot))
        .then_with(|| left.action.row.cmp(&right.action.row))
        .then_with(|| left.action.col.cmp(&right.action.col))
}

fn better_chain(candidate: &ChainSearchResult, current: &ChainSearchResult) -> bool {
    candidate
        .pcs
        .cmp(&current.pcs)
        .then_with(|| candidate.lines.cmp(&current.lines))
        .then_with(|| current.locks.cmp(&candidate.locks))
        .is_gt()
}

fn compare_bridge_ranked(
    left: &BridgeRankCandidate,
    right: &BridgeRankCandidate,
) -> std::cmp::Ordering {
    right
        .solved_tails
        .cmp(&left.solved_tails)
        .then_with(|| {
            (left.total_bridge_locks + left.total_pc_locks)
                .cmp(&(right.total_bridge_locks + right.total_pc_locks))
        })
        .then_with(|| left.first_lock.used_hold.cmp(&right.first_lock.used_hold))
        .then_with(|| left.first_lock.piece.cmp(&right.first_lock.piece))
        .then_with(|| left.first_lock.rot.cmp(&right.first_lock.rot))
        .then_with(|| left.first_lock.row.cmp(&right.first_lock.row))
        .then_with(|| left.first_lock.col.cmp(&right.first_lock.col))
}

fn compare_belief_ranked(
    left: &BeliefRankCandidate,
    right: &BeliefRankCandidate,
) -> std::cmp::Ordering {
    right
        .solved_tails
        .cmp(&left.solved_tails)
        .then_with(|| left.groups.cmp(&right.groups))
        .then_with(|| left.terminal_checks.cmp(&right.terminal_checks))
        .then_with(|| left.nodes.cmp(&right.nodes))
        .then_with(|| left.first_lock.used_hold.cmp(&right.first_lock.used_hold))
        .then_with(|| left.first_lock.piece.cmp(&right.first_lock.piece))
        .then_with(|| left.first_lock.rot.cmp(&right.first_lock.rot))
        .then_with(|| left.first_lock.row.cmp(&right.first_lock.row))
        .then_with(|| left.first_lock.col.cmp(&right.first_lock.col))
}

fn compare_solved(left: &SolvedPlan, right: &SolvedPlan) -> std::cmp::Ordering {
    let left_first = left.locks.first();
    let right_first = right.locks.first();
    left.goal_locks
        .cmp(&right.goal_locks)
        .then_with(|| left.goal_lines.cmp(&right.goal_lines))
        .then_with(|| left.signature.cmp(&right.signature))
        .then_with(|| left.exhausted.cmp(&right.exhausted))
        .then_with(|| {
            left_first
                .map(|step| step.used_hold)
                .cmp(&right_first.map(|step| step.used_hold))
        })
        .then_with(|| {
            left_first
                .map(|step| step.piece)
                .cmp(&right_first.map(|step| step.piece))
        })
        .then_with(|| {
            left_first
                .map(|step| step.rot)
                .cmp(&right_first.map(|step| step.rot))
        })
        .then_with(|| {
            left_first
                .map(|step| step.row)
                .cmp(&right_first.map(|step| step.row))
        })
        .then_with(|| {
            left_first
                .map(|step| step.col)
                .cmp(&right_first.map(|step| step.col))
        })
}

fn rank_json(args: &Args, ranked: &[RankedAction]) -> String {
    let mut output = String::new();
    let hold = args.hold.map(Piece::as_char).unwrap_or('-');
    let preview: String = args.preview.iter().map(|piece| piece.as_char()).collect();
    write!(
        &mut output,
        "{{\"current\":\"{}\",\"hold\":\"{}\",\"preview\":\"{}\",\"bag_index\":{},\"mask\":{},\"candidates\":[",
        args.current.as_char(),
        hold,
        preview,
        args.bag_index,
        args.initial_mask
    )
    .unwrap();
    for (index, item) in ranked.iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        write!(
            &mut output,
            "{{\"piece\":\"{}\",\"rot\":{},\"row\":{},\"col\":{},\"hold\":{},\"goal_locks\":{},\"goal_lines\":{},\"signature\":\"{}\",\"successes\":{},\"tested\":{},\"states\":{},\"exhausted\":{}}}",
            item.action.piece.as_char(),
            item.action.rot,
            40 - i16::from(item.goal_lines) + i16::from(item.action.row),
            item.action.col,
            item.action.used_hold,
            item.goal_locks,
            item.goal_lines,
            signature_text(&item.signature),
            item.successes,
            item.tested_tails,
            item.states,
            item.exhausted
        )
        .unwrap();
    }
    output.push_str("]}");
    output
}

fn solve_json(args: &Args, solved: &[SolvedPlan]) -> String {
    let mut output = String::new();
    let hold = args.hold.map(Piece::as_char).unwrap_or('-');
    let preview: String = args.preview.iter().map(|piece| piece.as_char()).collect();
    write!(
        &mut output,
        "{{\"current\":\"{}\",\"hold\":\"{}\",\"preview\":\"{}\",\"bag_index\":{},\"mask\":{},\"plans\":[",
        args.current.as_char(),
        hold,
        preview,
        args.bag_index,
        args.initial_mask
    )
    .unwrap();
    for (index, plan) in solved.iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        write!(
            &mut output,
            "{{\"goal_locks\":{},\"goal_lines\":{},\"signature\":\"{}\",\"tested\":{},\"states\":{},\"exhausted\":{},\"locks\":[",
            plan.goal_locks,
            plan.goal_lines,
            signature_text(&plan.signature),
            plan.tested_tails,
            plan.states,
            plan.exhausted
        )
        .unwrap();
        for (lock_index, lock) in plan.locks.iter().enumerate() {
            if lock_index > 0 {
                output.push(',');
            }
            write!(
                &mut output,
                "{{\"piece\":\"{}\",\"rot\":{},\"row\":{},\"col\":{},\"hold\":{},\"clear\":{}}}",
                lock.piece.as_char(),
                lock.rot,
                lock.row,
                lock.col,
                lock.used_hold,
                lock.lines_cleared
            )
            .unwrap();
        }
        output.push_str("]}");
    }
    output.push_str("]}");
    output
}

fn chain_json(args: &Args, result: &ChainSearchResult) -> String {
    let mut output = String::new();
    let hold = args.hold.map(Piece::as_char).unwrap_or('-');
    let preview: String = args.preview.iter().map(|piece| piece.as_char()).collect();
    let final_current = result
        .final_state
        .current
        .map(Piece::as_char)
        .unwrap_or('-');
    let final_hold = result.final_state.hold.map(Piece::as_char).unwrap_or('-');
    let final_preview: String = result
        .final_state
        .queue
        .iter()
        .take(32)
        .map(|piece| piece.as_char())
        .collect();
    write!(
        &mut output,
        "{{\"current\":\"{}\",\"hold\":\"{}\",\"preview\":\"{}\",\"bag_index\":{},\"mask\":{},\"pcs\":{},\"locks\":{},\"lines\":{},\"stopped\":\"{}\",\"final_current\":\"{}\",\"final_hold\":\"{}\",\"final_preview\":\"{}\",\"plans\":[",
        args.current.as_char(),
        hold,
        preview,
        args.bag_index,
        args.initial_mask,
        result.pcs,
        result.locks,
        result.lines,
        result.stopped_reason,
        final_current,
        final_hold,
        final_preview
    )
    .unwrap();
    for (index, plan) in result.plans.iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        write!(
            &mut output,
            "{{\"pc\":{},\"goal_locks\":{},\"goal_lines\":{},\"signature\":\"{}\",\"tested\":{},\"states\":{},\"exhausted\":{},\"locks\":[",
            index + 1,
            plan.goal_locks,
            plan.goal_lines,
            signature_text(&plan.signature),
            plan.tested_tails,
            plan.states,
            plan.exhausted
        )
        .unwrap();
        for (lock_index, lock) in plan.locks.iter().enumerate() {
            if lock_index > 0 {
                output.push(',');
            }
            write!(
                &mut output,
                "{{\"piece\":\"{}\",\"rot\":{},\"row\":{},\"col\":{},\"hold\":{},\"clear\":{}}}",
                lock.piece.as_char(),
                lock.rot,
                lock.row,
                lock.col,
                lock.used_hold,
                lock.lines_cleared
            )
            .unwrap();
        }
        output.push_str("]}");
    }
    output.push_str("]}");
    output
}

fn bridge_json(args: &Args, result: &BridgeSearchResult) -> String {
    let mut output = String::new();
    let hold = args.hold.map(Piece::as_char).unwrap_or('-');
    let preview: String = args.preview.iter().map(|piece| piece.as_char()).collect();
    let final_current = result
        .final_state
        .current
        .map(Piece::as_char)
        .unwrap_or('-');
    let final_hold = result.final_state.hold.map(Piece::as_char).unwrap_or('-');
    let final_preview: String = result
        .final_state
        .queue
        .iter()
        .take(32)
        .map(|piece| piece.as_char())
        .collect();
    write!(
        &mut output,
        "{{\"current\":\"{}\",\"hold\":\"{}\",\"preview\":\"{}\",\"bag_index\":{},\"mask\":{},\"found\":{},\"checked\":{},\"expanded\":{},\"depth\":{},\"stopped\":\"{}\",\"final_current\":\"{}\",\"final_hold\":\"{}\",\"final_preview\":\"{}\",\"bridge_locks\":[",
        args.current.as_char(),
        hold,
        preview,
        args.bag_index,
        args.initial_mask,
        result.pc_plan.is_some(),
        result.checked,
        result.expanded,
        result.depth,
        result.stopped_reason,
        final_current,
        final_hold,
        final_preview
    )
    .unwrap();
    for (index, lock) in result.bridge_locks.iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        write_lock_json(&mut output, lock);
    }
    output.push_str("],\"pc_plan\":");
    if let Some(plan) = &result.pc_plan {
        write!(
            &mut output,
            "{{\"goal_locks\":{},\"goal_lines\":{},\"signature\":\"{}\",\"tested\":{},\"states\":{},\"exhausted\":{},\"locks\":[",
            plan.goal_locks,
            plan.goal_lines,
            signature_text(&plan.signature),
            plan.tested_tails,
            plan.states,
            plan.exhausted
        )
        .unwrap();
        for (index, lock) in plan.locks.iter().enumerate() {
            if index > 0 {
                output.push(',');
            }
            write_lock_json(&mut output, lock);
        }
        output.push_str("]}");
    } else {
        output.push_str("null");
    }
    output.push('}');
    output
}

fn bridge_rank_json(args: &Args, ranked: &[BridgeRankCandidate]) -> String {
    let mut output = String::new();
    let hold = args.hold.map(Piece::as_char).unwrap_or('-');
    let preview: String = args.preview.iter().map(|piece| piece.as_char()).collect();
    write!(
        &mut output,
        "{{\"current\":\"{}\",\"hold\":\"{}\",\"preview\":\"{}\",\"bag_index\":{},\"mask\":{},\"tail_length\":{},\"tail_limit\":{},\"candidates\":[",
        args.current.as_char(),
        hold,
        preview,
        args.bag_index,
        args.initial_mask,
        args.bridge_tail_length,
        args.tail_limit
    )
    .unwrap();
    for (index, item) in ranked.iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        let solved = item.solved_tails.max(1) as f64;
        let avg_bridge = if item.solved_tails == 0 {
            0.0
        } else {
            item.total_bridge_locks as f64 / solved
        };
        let avg_pc = if item.solved_tails == 0 {
            0.0
        } else {
            item.total_pc_locks as f64 / solved
        };
        write!(
            &mut output,
            "{{\"piece\":\"{}\",\"rot\":{},\"row\":{},\"col\":{},\"hold\":{},\"clear\":{},\"solved\":{},\"tested\":{},\"checked\":{},\"expanded\":{},\"avg_bridge_locks\":{:.6},\"avg_pc_locks\":{:.6}}}",
            item.first_lock.piece.as_char(),
            item.first_lock.rot,
            item.first_lock.row,
            item.first_lock.col,
            item.first_lock.used_hold,
            item.first_lock.lines_cleared,
            item.solved_tails,
            item.tested_tails,
            item.checked,
            item.expanded,
            avg_bridge,
            avg_pc
        )
        .unwrap();
    }
    output.push_str("]}");
    output
}

fn belief_rank_json(args: &Args, ranked: &[BeliefRankCandidate]) -> String {
    let mut output = String::new();
    let hold = args.hold.map(Piece::as_char).unwrap_or('-');
    let preview: String = args.preview.iter().map(|piece| piece.as_char()).collect();
    write!(
        &mut output,
        "{{\"current\":\"{}\",\"hold\":\"{}\",\"preview\":\"{}\",\"bag_index\":{},\"mask\":{},\"tail_length\":{},\"tail_limit\":{},\"depth\":{},\"candidates\":[",
        args.current.as_char(),
        hold,
        preview,
        args.bag_index,
        args.initial_mask,
        args.belief_tail_length,
        args.tail_limit,
        args.belief_depth
    )
    .unwrap();
    for (index, item) in ranked.iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        write!(
            &mut output,
            "{{\"piece\":\"{}\",\"rot\":{},\"row\":{},\"col\":{},\"hold\":{},\"clear\":{},\"solved\":{},\"tested\":{},\"groups\":{},\"nodes\":{},\"terminal_checks\":{},\"exhausted\":{}}}",
            item.first_lock.piece.as_char(),
            item.first_lock.rot,
            item.first_lock.row,
            item.first_lock.col,
            item.first_lock.used_hold,
            item.first_lock.lines_cleared,
            item.solved_tails,
            item.tested_tails,
            item.groups,
            item.nodes,
            item.terminal_checks,
            item.exhausted
        )
        .unwrap();
    }
    output.push_str("]}");
    output
}

fn write_lock_json(output: &mut String, lock: &LockStep) {
    write!(
        output,
        "{{\"piece\":\"{}\",\"rot\":{},\"row\":{},\"col\":{},\"hold\":{},\"clear\":{}}}",
        lock.piece.as_char(),
        lock.rot,
        lock.row,
        lock.col,
        lock.used_hold,
        lock.lines_cleared
    )
    .unwrap();
}

fn goal_specs(args: &Args) -> Vec<(u8, u8, Vec<u8>)> {
    let filled = args.initial_mask.count_ones() as u8;
    if args.signatures.is_empty() {
        return pc_goals(filled, args.max_locks, args.max_lines)
            .into_iter()
            .map(|(locks, lines)| (locks, lines, Vec::new()))
            .collect();
    }
    let mut goals = Vec::new();
    for signature in &args.signatures {
        let lines = signature.iter().copied().sum::<u8>();
        if lines == 0 || lines > args.max_lines {
            continue;
        }
        if !mask_fits_region(args.initial_mask, lines) {
            continue;
        }
        let cells = lines * BOARD_COLS as u8;
        if cells <= filled || (cells - filled) % 4 != 0 {
            continue;
        }
        let locks = (cells - filled) / 4;
        if locks <= args.max_locks {
            goals.push((locks, lines, signature.clone()));
        }
    }
    goals
}

fn pc_goals(filled: u8, max_locks: u8, max_lines: u8) -> Vec<(u8, u8)> {
    let mut goals = Vec::new();
    for locks in 1..=max_locks {
        let cells = filled + locks * 4;
        if cells % BOARD_COLS as u8 != 0 {
            continue;
        }
        let lines = cells / BOARD_COLS as u8;
        if lines > 0 && lines <= max_lines {
            goals.push((locks, lines));
        }
    }
    goals
}

fn mask_fits_region(mask: Mask, region_lines: u8) -> bool {
    if region_lines as usize * BOARD_COLS >= 128 {
        return true;
    }
    let region_mask = (1u128 << (usize::from(region_lines) * BOARD_COLS)) - 1;
    mask & !region_mask == 0
}

fn signature_text(signature: &[u8]) -> String {
    if signature.is_empty() {
        return "any".to_string();
    }
    signature
        .iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join("+")
}

fn first_actions(args: &Args, goal_locks: u8, goal_lines: u8) -> Vec<FirstAction> {
    let mut actions = Vec::new();
    for (piece, used_hold, current_after, hold_after, consumed_queue) in first_piece_choices(args) {
        for placement in
            legal_placements(piece, args.initial_mask, goal_lines, args.include_soft_drop)
        {
            let locked_mask = args.initial_mask | placement.mask;
            let (mask_after, cleared) = clear_full_rows(locked_mask, goal_lines);
            if cleared > goal_lines {
                continue;
            }
            let next_remaining_lines = goal_lines - cleared;
            if mask_after == 0 && next_remaining_lines == 0 {
                actions.push(FirstAction {
                    piece,
                    rot: placement.rot,
                    row: placement.row,
                    col: placement.col,
                    used_hold,
                    mask_after,
                    current_after,
                    hold_after,
                    consumed_queue,
                    lines_cleared: cleared,
                });
                continue;
            }
            if goal_locks <= 1 {
                continue;
            }
            if mask_after.count_ones() as u8 + (goal_locks - 1) * 4
                != next_remaining_lines * BOARD_COLS as u8
            {
                continue;
            }
            actions.push(FirstAction {
                piece,
                rot: placement.rot,
                row: placement.row,
                col: placement.col,
                used_hold,
                mask_after,
                current_after,
                hold_after,
                consumed_queue,
                lines_cleared: cleared,
            });
        }
    }
    actions.sort_by_key(|action| {
        (
            mask_rank(action.mask_after, goal_lines),
            action.used_hold,
            action.piece,
            action.rot,
            action.row,
            action.col,
        )
    });
    actions
}

fn candidate_actions(actions: Vec<FirstAction>, per_source_limit: usize) -> Vec<FirstAction> {
    if per_source_limit == 0 {
        return Vec::new();
    }
    let mut groups: HashMap<(bool, Piece), Vec<FirstAction>> = HashMap::new();
    for action in actions {
        groups
            .entry((action.used_hold, action.piece))
            .or_default()
            .push(action);
    }
    let mut keys: Vec<_> = groups.keys().copied().collect();
    keys.sort();
    let mut selected = Vec::new();
    for key in keys {
        let Some(group) = groups.get(&key) else {
            continue;
        };
        let mut seen = HashSet::new();
        let prefix = per_source_limit.div_ceil(2).min(group.len());
        for index in 0..prefix {
            if seen.insert(index) {
                selected.push(group[index]);
            }
        }
        let remaining = per_source_limit.saturating_sub(seen.len());
        if remaining == 0 || group.len() <= prefix {
            continue;
        }
        if remaining == 1 {
            let index = group.len() - 1;
            if seen.insert(index) {
                selected.push(group[index]);
            }
            continue;
        }
        for offset in 0..remaining {
            let index = (offset * (group.len() - 1)) / (remaining - 1);
            if seen.insert(index) {
                selected.push(group[index]);
            }
        }
    }
    selected
}

fn first_piece_choices(args: &Args) -> Vec<(Piece, bool, Option<Piece>, Option<Piece>, usize)> {
    let mut choices = Vec::new();
    let next_current = args.preview.first().copied();
    choices.push((args.current, false, next_current, args.hold, 1));
    if let Some(hold_piece) = args.hold {
        choices.push((hold_piece, true, next_current, Some(args.current), 1));
    } else if args.preview.len() >= 2 {
        choices.push((
            args.preview[0],
            true,
            Some(args.preview[1]),
            Some(args.current),
            2,
        ));
    }
    choices
}

fn lock_step_from_action(action: &FirstAction, region_lines: u8) -> LockStep {
    LockStep {
        piece: action.piece,
        rot: action.rot,
        row: board_row(action.row, region_lines),
        col: action.col,
        used_hold: action.used_hold,
        lines_cleared: action.lines_cleared,
    }
}

fn lock_step_from_placement(
    piece: Piece,
    used_hold: bool,
    placement: Placement,
    region_lines: u8,
    lines_cleared: u8,
) -> LockStep {
    LockStep {
        piece,
        rot: placement.rot,
        row: board_row(placement.row, region_lines),
        col: placement.col,
        used_hold,
        lines_cleared,
    }
}

fn board_row(local_row: i8, region_lines: u8) -> i16 {
    40 - i16::from(region_lines) + i16::from(local_row)
}

fn has_completion(
    state: State,
    remaining_locks: u8,
    remaining_lines: u8,
    signature_index: usize,
    signature: &[u8],
    context: &mut Context,
) -> bool {
    if state.mask == 0 && remaining_lines == 0 && signature_complete(signature, signature_index) {
        return true;
    }
    if remaining_locks == 0 || remaining_lines == 0 || state.current.is_none() {
        return false;
    }
    if context.states >= context.max_states {
        context.exhausted = true;
        return false;
    }
    if state.mask.count_ones() as u8 + remaining_locks * 4 != remaining_lines * BOARD_COLS as u8 {
        return false;
    }
    let key = (
        State {
            mask: state.mask,
            current: state.current,
            hold: state.hold,
            queue: state
                .queue
                .iter()
                .take(usize::from(remaining_locks) + 1)
                .copied()
                .collect(),
        },
        remaining_locks,
        remaining_lines,
        signature_index,
    );
    if let Some(cached) = context.memo.get(&key) {
        return *cached;
    }
    context.states += 1;
    if relaxed_available_count(&state, remaining_locks) < usize::from(remaining_locks) {
        context.memo.insert(key, false);
        return false;
    }

    let choices = piece_choices(&state);
    for (piece, next_current, next_hold, next_queue) in choices {
        for placement in context.placements_for(piece, state.mask) {
            if placement.mask & state.mask != 0 {
                continue;
            }
            let (after_mask, cleared) =
                clear_full_rows(state.mask | placement.mask, context.region_lines);
            if cleared > remaining_lines {
                continue;
            }
            let Some(next_signature_index) = advance_signature(signature, signature_index, cleared)
            else {
                continue;
            };
            let next_remaining_lines = remaining_lines - cleared;
            if after_mask == 0
                && next_remaining_lines == 0
                && signature_complete(signature, next_signature_index)
            {
                context.memo.insert(key, true);
                return true;
            }
            if remaining_locks <= 1 {
                continue;
            }
            if after_mask.count_ones() as u8 + (remaining_locks - 1) * 4
                != next_remaining_lines * BOARD_COLS as u8
            {
                continue;
            }
            if has_completion(
                State {
                    mask: after_mask,
                    current: next_current,
                    hold: next_hold,
                    queue: next_queue.clone(),
                },
                remaining_locks - 1,
                next_remaining_lines,
                next_signature_index,
                signature,
                context,
            ) {
                context.memo.insert(key, true);
                return true;
            }
        }
    }
    context.memo.insert(key, false);
    false
}

fn find_completion(
    state: State,
    remaining_locks: u8,
    remaining_lines: u8,
    signature_index: usize,
    signature: &[u8],
    context: &mut Context,
) -> Option<Vec<LockStep>> {
    if state.mask == 0 && remaining_lines == 0 && signature_complete(signature, signature_index) {
        return Some(Vec::new());
    }
    if remaining_locks == 0 || remaining_lines == 0 || state.current.is_none() {
        return None;
    }
    if context.states >= context.max_states {
        context.exhausted = true;
        return None;
    }
    if state.mask.count_ones() as u8 + remaining_locks * 4 != remaining_lines * BOARD_COLS as u8 {
        return None;
    }
    let key = (
        State {
            mask: state.mask,
            current: state.current,
            hold: state.hold,
            queue: state
                .queue
                .iter()
                .take(usize::from(remaining_locks) + 1)
                .copied()
                .collect(),
        },
        remaining_locks,
        remaining_lines,
        signature_index,
    );
    if context.memo.get(&key).copied() == Some(false) {
        return None;
    }
    context.states += 1;
    if relaxed_available_count(&state, remaining_locks) < usize::from(remaining_locks) {
        context.memo.insert(key, false);
        return None;
    }

    let choices = piece_choices_with_hold(&state);
    for (piece, used_hold, next_current, next_hold, next_queue) in choices {
        for placement in context.placements_for(piece, state.mask) {
            if placement.mask & state.mask != 0 {
                continue;
            }
            let (after_mask, cleared) =
                clear_full_rows(state.mask | placement.mask, context.region_lines);
            if cleared > remaining_lines {
                continue;
            }
            let Some(next_signature_index) = advance_signature(signature, signature_index, cleared)
            else {
                continue;
            };
            let next_remaining_lines = remaining_lines - cleared;
            let step = lock_step_from_placement(
                piece,
                used_hold,
                placement,
                context.region_lines,
                cleared,
            );
            if after_mask == 0
                && next_remaining_lines == 0
                && signature_complete(signature, next_signature_index)
            {
                context.memo.insert(key, true);
                return Some(vec![step]);
            }
            if remaining_locks <= 1 {
                continue;
            }
            if after_mask.count_ones() as u8 + (remaining_locks - 1) * 4
                != next_remaining_lines * BOARD_COLS as u8
            {
                continue;
            }
            if let Some(mut suffix) = find_completion(
                State {
                    mask: after_mask,
                    current: next_current,
                    hold: next_hold,
                    queue: next_queue.clone(),
                },
                remaining_locks - 1,
                next_remaining_lines,
                next_signature_index,
                signature,
                context,
            ) {
                let mut locks = Vec::with_capacity(suffix.len() + 1);
                locks.push(step);
                locks.append(&mut suffix);
                context.memo.insert(key, true);
                return Some(locks);
            }
        }
    }
    context.memo.insert(key, false);
    None
}

fn find_completion_end(
    state: State,
    remaining_locks: u8,
    remaining_lines: u8,
    signature_index: usize,
    signature: &[u8],
    context: &mut Context,
) -> Option<Completion> {
    if state.mask == 0 && remaining_lines == 0 && signature_complete(signature, signature_index) {
        return Some(Completion {
            locks: Vec::new(),
            end_state: state,
        });
    }
    if remaining_locks == 0 || remaining_lines == 0 || state.current.is_none() {
        return None;
    }
    if context.states >= context.max_states {
        context.exhausted = true;
        return None;
    }
    if state.mask.count_ones() as u8 + remaining_locks * 4 != remaining_lines * BOARD_COLS as u8 {
        return None;
    }
    let key = (
        State {
            mask: state.mask,
            current: state.current,
            hold: state.hold,
            queue: state
                .queue
                .iter()
                .take(usize::from(remaining_locks) + 1)
                .copied()
                .collect(),
        },
        remaining_locks,
        remaining_lines,
        signature_index,
    );
    if context.memo.get(&key).copied() == Some(false) {
        return None;
    }
    context.states += 1;
    if relaxed_available_count(&state, remaining_locks) < usize::from(remaining_locks) {
        context.memo.insert(key, false);
        return None;
    }

    let choices = piece_choices_with_hold(&state);
    for (piece, used_hold, next_current, next_hold, next_queue) in choices {
        for placement in context.placements_for(piece, state.mask) {
            if placement.mask & state.mask != 0 {
                continue;
            }
            let (after_mask, cleared) =
                clear_full_rows(state.mask | placement.mask, context.region_lines);
            if cleared > remaining_lines {
                continue;
            }
            let Some(next_signature_index) = advance_signature(signature, signature_index, cleared)
            else {
                continue;
            };
            let next_remaining_lines = remaining_lines - cleared;
            let step = lock_step_from_placement(
                piece,
                used_hold,
                placement,
                context.region_lines,
                cleared,
            );
            let next_state = State {
                mask: after_mask,
                current: next_current,
                hold: next_hold,
                queue: next_queue.clone(),
            };
            if after_mask == 0
                && next_remaining_lines == 0
                && signature_complete(signature, next_signature_index)
            {
                context.memo.insert(key, true);
                return Some(Completion {
                    locks: vec![step],
                    end_state: next_state,
                });
            }
            if remaining_locks <= 1 {
                continue;
            }
            if after_mask.count_ones() as u8 + (remaining_locks - 1) * 4
                != next_remaining_lines * BOARD_COLS as u8
            {
                continue;
            }
            if let Some(mut suffix) = find_completion_end(
                next_state,
                remaining_locks - 1,
                next_remaining_lines,
                next_signature_index,
                signature,
                context,
            ) {
                let mut locks = Vec::with_capacity(suffix.locks.len() + 1);
                locks.push(step);
                locks.append(&mut suffix.locks);
                context.memo.insert(key, true);
                return Some(Completion {
                    locks,
                    end_state: suffix.end_state,
                });
            }
        }
    }
    context.memo.insert(key, false);
    None
}

fn advance_signature(signature: &[u8], index: usize, cleared: u8) -> Option<usize> {
    if signature.is_empty() || cleared == 0 {
        return Some(index);
    }
    if signature.get(index).copied() == Some(cleared) {
        Some(index + 1)
    } else {
        None
    }
}

fn signature_complete(signature: &[u8], index: usize) -> bool {
    signature.is_empty() || index == signature.len()
}

fn piece_choices(state: &State) -> Vec<(Piece, Option<Piece>, Option<Piece>, Vec<Piece>)> {
    piece_choices_with_hold(state)
        .into_iter()
        .map(|(piece, _used_hold, current, hold, queue)| (piece, current, hold, queue))
        .collect()
}

fn piece_choices_with_hold(
    state: &State,
) -> Vec<(Piece, bool, Option<Piece>, Option<Piece>, Vec<Piece>)> {
    let Some(current) = state.current else {
        return Vec::new();
    };
    let mut choices = Vec::new();
    if let Some(next) = state.queue.first().copied() {
        choices.push((
            current,
            false,
            Some(next),
            state.hold,
            state.queue[1..].to_vec(),
        ));
    }
    if let Some(hold) = state.hold {
        if let Some(next) = state.queue.first().copied() {
            choices.push((
                hold,
                true,
                Some(next),
                Some(current),
                state.queue[1..].to_vec(),
            ));
        }
    } else if state.queue.len() >= 2 {
        choices.push((
            state.queue[0],
            true,
            Some(state.queue[1]),
            Some(current),
            state.queue[2..].to_vec(),
        ));
    }
    choices
}

fn relaxed_available_count(state: &State, needed: u8) -> usize {
    let mut count = 0;
    if state.current.is_some() {
        count += 1;
    }
    if state.hold.is_some() {
        count += 1;
    }
    count + state.queue.iter().take(usize::from(needed)).count()
}

fn legal_hard_drop_placements(piece: Piece, occupied: Mask, region_lines: u8) -> Vec<Placement> {
    let active_states = reachable_active_states(piece, region_lines);
    legal_hard_drop_placements_from_states(piece, occupied, region_lines, &active_states)
}

fn legal_placements(
    piece: Piece,
    occupied: Mask,
    region_lines: u8,
    include_soft_drop: bool,
) -> Vec<Placement> {
    if include_soft_drop {
        legal_soft_drop_placements(piece, occupied, region_lines)
    } else {
        legal_hard_drop_placements(piece, occupied, region_lines)
    }
}

fn reachable_active_states(piece: Piece, region_lines: u8) -> Vec<ActiveState> {
    let start = ActiveState {
        rot: 0,
        row: spawn_local_row(region_lines),
        col: SPAWN_COL,
    };
    if !valid_active_above_region(piece, start) {
        return Vec::new();
    }

    let mut queue = VecDeque::new();
    let mut seen = HashSet::new();
    seen.insert(start);
    queue.push_back(start);

    while let Some(state) = queue.pop_front() {
        for next in active_successors(piece, state, region_lines) {
            if seen.insert(next) {
                queue.push_back(next);
            }
        }
    }

    let mut states: Vec<_> = seen.into_iter().collect();
    states.sort_by_key(|state| (state.rot, state.row, state.col));
    states
}

fn legal_hard_drop_placements_from_states(
    piece: Piece,
    occupied: Mask,
    region_lines: u8,
    active_states: &[ActiveState],
) -> Vec<Placement> {
    // Hot path (~millions of calls): avoid a per-call HashMap allocation. Each
    // (rot,row,col) maps to a unique placement, so dedup with a sort+dedup and
    // cache the mask_rank sort key (computed once per element, not per compare).
    let mut placements: Vec<Placement> = Vec::with_capacity(active_states.len());
    for state in active_states {
        if let Some(placement) = hard_drop_placement(piece, *state, occupied, region_lines) {
            placements.push(placement);
        }
    }
    placements.sort_unstable_by_key(|placement| (placement.rot, placement.row, placement.col));
    placements.dedup_by_key(|placement| (placement.rot, placement.row, placement.col));
    placements.sort_by_cached_key(|placement| {
        (
            mask_rank(placement.mask, region_lines),
            placement.rot,
            placement.row,
            placement.col,
        )
    });
    placements
}

fn legal_soft_drop_placements(piece: Piece, occupied: Mask, region_lines: u8) -> Vec<Placement> {
    let active_states = reachable_soft_drop_active_states(piece, occupied, region_lines);
    let hard = legal_hard_drop_placements(piece, occupied, region_lines);
    let soft =
        legal_hard_drop_placements_from_states(piece, occupied, region_lines, &active_states);
    let mut seen: HashSet<_> = hard
        .iter()
        .map(|placement| (placement.rot, placement.row, placement.col))
        .collect();
    let mut placements = hard;
    for placement in soft {
        if seen.insert((placement.rot, placement.row, placement.col)) {
            placements.push(placement);
        }
    }
    placements
}

fn reachable_soft_drop_active_states(
    piece: Piece,
    occupied: Mask,
    region_lines: u8,
) -> Vec<ActiveState> {
    let start = ActiveState {
        rot: 0,
        row: spawn_local_row(region_lines),
        col: SPAWN_COL,
    };
    if !valid_active(piece, start, occupied, region_lines) {
        return Vec::new();
    }

    let mut queue = VecDeque::new();
    let mut seen = HashSet::new();
    seen.insert(start);
    queue.push_back(start);

    while let Some(state) = queue.pop_front() {
        for next in soft_drop_active_successors(piece, state, occupied, region_lines) {
            if seen.insert(next) {
                queue.push_back(next);
            }
        }
    }

    let mut states: Vec<_> = seen.into_iter().collect();
    states.sort_by_key(|state| (state.rot, state.row, state.col));
    states
}

fn spawn_local_row(region_lines: u8) -> i8 {
    SPAWN_ROW - (BOARD_ROWS - region_lines as i8)
}

fn active_successors(piece: Piece, state: ActiveState, region_lines: u8) -> Vec<ActiveState> {
    let mut successors = Vec::with_capacity(5);
    push_valid_active(
        &mut successors,
        piece,
        ActiveState {
            col: state.col - 1,
            ..state
        },
        region_lines,
    );
    push_valid_active(
        &mut successors,
        piece,
        ActiveState {
            col: state.col + 1,
            ..state
        },
        region_lines,
    );
    for delta in [1u8, 3, 2] {
        if let Some(rotated) = rotate_active(piece, state, delta, region_lines) {
            successors.push(rotated);
        }
    }
    successors
}

fn soft_drop_active_successors(
    piece: Piece,
    state: ActiveState,
    occupied: Mask,
    region_lines: u8,
) -> Vec<ActiveState> {
    let mut successors = Vec::with_capacity(6);
    push_valid_soft_active(
        &mut successors,
        piece,
        ActiveState {
            col: state.col - 1,
            ..state
        },
        occupied,
        region_lines,
    );
    push_valid_soft_active(
        &mut successors,
        piece,
        ActiveState {
            col: state.col + 1,
            ..state
        },
        occupied,
        region_lines,
    );
    for delta in [1u8, 3, 2] {
        if let Some(rotated) = rotate_soft_active(piece, state, delta, occupied, region_lines) {
            successors.push(rotated);
        }
    }
    if let Some(dropped) = sonic_drop_active(piece, state, occupied, region_lines) {
        successors.push(dropped);
    }
    successors
}

fn push_valid_active(
    output: &mut Vec<ActiveState>,
    piece: Piece,
    candidate: ActiveState,
    region_lines: u8,
) {
    if within_active_bounds(candidate, region_lines) && valid_active_above_region(piece, candidate)
    {
        output.push(candidate);
    }
}

fn push_valid_soft_active(
    output: &mut Vec<ActiveState>,
    piece: Piece,
    candidate: ActiveState,
    occupied: Mask,
    region_lines: u8,
) {
    if within_active_bounds(candidate, region_lines)
        && valid_active(piece, candidate, occupied, region_lines)
    {
        output.push(candidate);
    }
}

fn rotate_active(
    piece: Piece,
    state: ActiveState,
    delta: u8,
    region_lines: u8,
) -> Option<ActiveState> {
    let next_rot = (state.rot + delta) % 4;
    for &(dr, dc) in kicks(piece, state.rot, next_rot) {
        let candidate = ActiveState {
            rot: next_rot,
            row: state.row + dr,
            col: state.col + dc,
        };
        if within_active_bounds(candidate, region_lines)
            && valid_active_above_region(piece, candidate)
        {
            return Some(candidate);
        }
    }
    None
}

fn rotate_soft_active(
    piece: Piece,
    state: ActiveState,
    delta: u8,
    occupied: Mask,
    region_lines: u8,
) -> Option<ActiveState> {
    let next_rot = (state.rot + delta) % 4;
    for &(dr, dc) in kicks(piece, state.rot, next_rot) {
        let candidate = ActiveState {
            rot: next_rot,
            row: state.row + dr,
            col: state.col + dc,
        };
        if within_active_bounds(candidate, region_lines)
            && valid_active(piece, candidate, occupied, region_lines)
        {
            return Some(candidate);
        }
    }
    None
}

fn sonic_drop_active(
    piece: Piece,
    state: ActiveState,
    occupied: Mask,
    region_lines: u8,
) -> Option<ActiveState> {
    let mut candidate = state;
    loop {
        let next = ActiveState {
            row: candidate.row + 1,
            ..candidate
        };
        if !within_active_bounds(next, region_lines)
            || !valid_active(piece, next, occupied, region_lines)
        {
            break;
        }
        candidate = next;
    }
    if candidate == state {
        None
    } else {
        Some(candidate)
    }
}

fn within_active_bounds(state: ActiveState, region_lines: u8) -> bool {
    let min_row = spawn_local_row(region_lines) - 8;
    state.row >= min_row
        && state.row <= region_lines as i8
        && state.col >= -4
        && state.col <= BOARD_COLS as i8 + 4
}

fn valid_active_above_region(piece: Piece, state: ActiveState) -> bool {
    for (dr, dc) in cells(piece, state.rot) {
        let row = state.row + dr;
        let col = state.col + dc;
        if col < 0 || col >= BOARD_COLS as i8 {
            return false;
        }
        if row >= 0 {
            return false;
        }
    }
    true
}

fn valid_active(piece: Piece, state: ActiveState, occupied: Mask, region_lines: u8) -> bool {
    for (dr, dc) in cells(piece, state.rot) {
        let row = state.row + dr;
        let col = state.col + dc;
        if col < 0 || col >= BOARD_COLS as i8 {
            return false;
        }
        if row >= region_lines as i8 {
            return false;
        }
        if row >= 0 && occupied & bit(row as u8, col as u8) != 0 {
            return false;
        }
    }
    true
}

fn hard_drop_placement(
    piece: Piece,
    state: ActiveState,
    occupied: Mask,
    region_lines: u8,
) -> Option<Placement> {
    if !valid_active(piece, state, occupied, region_lines) {
        return None;
    }
    let mut lock = state;
    loop {
        let next = ActiveState {
            row: lock.row + 1,
            ..lock
        };
        if !valid_active(piece, next, occupied, region_lines) {
            break;
        }
        lock = next;
    }
    let mask = locked_mask(piece, lock, region_lines)?;
    if mask & occupied != 0 {
        return None;
    }
    Some(Placement {
        rot: lock.rot,
        row: lock.row,
        col: lock.col,
        mask,
    })
}

fn locked_mask(piece: Piece, state: ActiveState, region_lines: u8) -> Option<Mask> {
    let mut mask = 0;
    for (dr, dc) in cells(piece, state.rot) {
        let row = state.row + dr;
        let col = state.col + dc;
        if row < 0 || row >= region_lines as i8 || col < 0 || col >= BOARD_COLS as i8 {
            return None;
        }
        mask |= bit(row as u8, col as u8);
    }
    Some(mask)
}

fn kicks(piece: Piece, from_rot: u8, to_rot: u8) -> &'static [(i8, i8)] {
    if piece == Piece::O {
        return &[(0, 0)];
    }
    let key = (from_rot % 4, to_rot % 4);
    if piece == Piece::I {
        return match key {
            (0, 1) => &[(0, 0), (0, 1), (0, -2), (1, -2), (-2, 1)],
            (1, 0) => &[(0, 0), (0, -1), (0, 2), (2, -1), (-1, 2)],
            (1, 2) => &[(0, 0), (0, -1), (0, 2), (-2, -1), (1, 2)],
            (2, 1) => &[(0, 0), (0, -2), (0, 1), (-1, -2), (2, 1)],
            (2, 3) => &[(0, 0), (0, 2), (0, -1), (-1, 2), (2, -1)],
            (3, 2) => &[(0, 0), (0, 1), (0, -2), (-2, 1), (1, -2)],
            (3, 0) => &[(0, 0), (0, 1), (0, -2), (2, 1), (-1, -2)],
            (0, 3) => &[(0, 0), (0, -1), (0, 2), (1, 2), (-2, -1)],
            (0, 2) => &[(0, 0), (-1, 0)],
            (1, 3) => &[(0, 0), (0, 1)],
            (2, 0) => &[(0, 0), (1, 0)],
            (3, 1) => &[(0, 0), (0, -1)],
            _ => &[(0, 0)],
        };
    }
    match key {
        (0, 1) => &[(0, 0), (0, -1), (-1, -1), (2, 0), (2, -1)],
        (1, 0) => &[(0, 0), (0, 1), (1, 1), (-2, 0), (-2, 1)],
        (1, 2) => &[(0, 0), (0, 1), (1, 1), (-2, 0), (-2, 1)],
        (2, 1) => &[(0, 0), (0, -1), (-1, -1), (2, 0), (2, -1)],
        (2, 3) => &[(0, 0), (0, 1), (-1, 1), (2, 0), (2, 1)],
        (3, 2) => &[(0, 0), (0, -1), (1, -1), (-2, 0), (-2, -1)],
        (3, 0) => &[(0, 0), (0, -1), (1, -1), (-2, 0), (-2, -1)],
        (0, 3) => &[(0, 0), (0, 1), (-1, 1), (2, 0), (2, 1)],
        (0, 2) => &[(0, 0), (-1, 0), (-1, 1), (-1, -1), (0, 1), (0, -1)],
        (1, 3) => &[(0, 0), (0, 1), (-2, 1), (-1, 1), (-2, 0), (-1, 0)],
        (2, 0) => &[(0, 0), (1, 0), (1, -1), (1, 1), (0, -1), (0, 1)],
        (3, 1) => &[(0, 0), (0, -1), (-2, -1), (-1, -1), (-2, 0), (-1, 0)],
        _ => &[(0, 0)],
    }
}

#[cfg(test)]
fn generate_placements(piece: Piece, region_lines: u8) -> Vec<Placement> {
    let mut seen = HashSet::new();
    let mut placements = Vec::new();
    for rot in 0..4u8 {
        for row in -4..(region_lines as i8 + 4) {
            for col in -4..(BOARD_COLS as i8 + 4) {
                let mut mask = 0;
                let mut ok = true;
                for (dr, dc) in cells(piece, rot) {
                    let cell_row = row + dr;
                    let cell_col = col + dc;
                    if cell_row < 0
                        || cell_row >= region_lines as i8
                        || cell_col < 0
                        || cell_col >= BOARD_COLS as i8
                    {
                        ok = false;
                        break;
                    }
                    mask |= bit(cell_row as u8, cell_col as u8);
                }
                if ok && seen.insert((rot, row, col)) {
                    placements.push(Placement {
                        rot,
                        row,
                        col,
                        mask,
                    });
                }
            }
        }
    }
    placements.sort_by_key(|placement| {
        (
            mask_rank(placement.mask, region_lines),
            placement.rot,
            placement.row,
            placement.col,
        )
    });
    placements
}

fn cells(piece: Piece, rot: u8) -> [(i8, i8); 4] {
    match (piece, rot % 4) {
        (Piece::I, 0) => [(0, -1), (0, 0), (0, 1), (0, 2)],
        (Piece::I, 1) => [(-1, 1), (0, 1), (1, 1), (2, 1)],
        (Piece::I, 2) => [(1, 2), (1, 1), (1, 0), (1, -1)],
        (Piece::I, 3) => [(2, 0), (1, 0), (0, 0), (-1, 0)],
        (Piece::O, 0) => [(-1, 0), (-1, 1), (0, 0), (0, 1)],
        (Piece::O, 1) => [(-1, 1), (0, 1), (-1, 0), (0, 0)],
        (Piece::O, 2) => [(0, 1), (0, 0), (-1, 1), (-1, 0)],
        (Piece::O, 3) => [(0, 0), (-1, 0), (0, 1), (-1, 1)],
        (Piece::T, 0) => [(-1, 0), (0, -1), (0, 0), (0, 1)],
        (Piece::T, 1) => [(0, 1), (-1, 0), (0, 0), (1, 0)],
        (Piece::T, 2) => [(1, 0), (0, 1), (0, 0), (0, -1)],
        (Piece::T, 3) => [(0, -1), (1, 0), (0, 0), (-1, 0)],
        (Piece::S, 0) => [(-1, 0), (-1, 1), (0, -1), (0, 0)],
        (Piece::S, 1) => [(0, 1), (1, 1), (-1, 0), (0, 0)],
        (Piece::S, 2) => [(1, 0), (1, -1), (0, 1), (0, 0)],
        (Piece::S, 3) => [(0, -1), (-1, -1), (1, 0), (0, 0)],
        (Piece::Z, 0) => [(-1, -1), (-1, 0), (0, 0), (0, 1)],
        (Piece::Z, 1) => [(-1, 1), (0, 1), (0, 0), (1, 0)],
        (Piece::Z, 2) => [(1, 1), (1, 0), (0, 0), (0, -1)],
        (Piece::Z, 3) => [(1, -1), (0, -1), (0, 0), (-1, 0)],
        (Piece::J, 0) => [(-1, -1), (0, -1), (0, 0), (0, 1)],
        (Piece::J, 1) => [(-1, 1), (-1, 0), (0, 0), (1, 0)],
        (Piece::J, 2) => [(1, 1), (0, 1), (0, 0), (0, -1)],
        (Piece::J, 3) => [(1, -1), (1, 0), (0, 0), (-1, 0)],
        (Piece::L, 0) => [(-1, 1), (0, -1), (0, 0), (0, 1)],
        (Piece::L, 1) => [(1, 1), (-1, 0), (0, 0), (1, 0)],
        (Piece::L, 2) => [(1, -1), (0, 1), (0, 0), (0, -1)],
        (Piece::L, 3) => [(-1, -1), (1, 0), (0, 0), (-1, 0)],
        _ => unreachable!(),
    }
}

fn bit(row: u8, col: u8) -> Mask {
    1u128 << (usize::from(row) * BOARD_COLS + usize::from(col))
}

#[cfg(test)]
fn grounded(piece_mask: Mask, occupied_mask: Mask, region_lines: u8) -> bool {
    for row in 0..region_lines {
        for col in 0..BOARD_COLS as u8 {
            let cell = bit(row, col);
            if piece_mask & cell == 0 {
                continue;
            }
            if row + 1 == region_lines {
                return true;
            }
            let below = bit(row + 1, col);
            if occupied_mask & below != 0 && piece_mask & below == 0 {
                return true;
            }
        }
    }
    false
}

fn clear_full_rows(mask: Mask, region_lines: u8) -> (Mask, u8) {
    let mut cleared = 0u8;
    let mut rows = Vec::new();
    for row in 0..region_lines {
        let bits = row_bits(mask, row);
        if bits == (1u16 << BOARD_COLS) - 1 {
            cleared += 1;
        } else {
            rows.push(bits);
        }
    }
    if cleared == 0 {
        return (mask, 0);
    }
    let mut next_mask = 0;
    let mut output_row = cleared;
    for bits in rows {
        for col in 0..BOARD_COLS {
            if bits & (1u16 << col) != 0 {
                next_mask |= bit(output_row, col as u8);
            }
        }
        output_row += 1;
    }
    (next_mask, cleared)
}

fn row_bits(mask: Mask, row: u8) -> u16 {
    ((mask >> (usize::from(row) * BOARD_COLS)) & ((1u128 << BOARD_COLS) - 1)) as u16
}

fn mask_rank(mask: Mask, region_lines: u8) -> (u8, u8, u8) {
    let mut heights = [0u8; BOARD_COLS];
    let mut holes = 0u8;
    for col in 0..BOARD_COLS as u8 {
        let mut top = None;
        for row in 0..region_lines {
            if mask & bit(row, col) != 0 {
                top = Some(row);
                break;
            }
        }
        if let Some(top_row) = top {
            heights[col as usize] = region_lines - top_row;
            for row in top_row..region_lines {
                if mask & bit(row, col) == 0 {
                    holes = holes.saturating_add(1);
                }
            }
        }
    }
    let max_height = heights.into_iter().max().unwrap_or(0);
    let bumpiness = heights
        .windows(2)
        .map(|pair| pair[0].abs_diff(pair[1]))
        .fold(0u8, |sum, value| sum.saturating_add(value));
    (holes, max_height, bumpiness)
}

fn sealed_empty_count(mask: Mask, region_lines: u8) -> u8 {
    if region_lines == 0 {
        return 0;
    }
    let mut queue = VecDeque::new();
    let mut seen = HashSet::new();
    for col in 0..BOARD_COLS as u8 {
        if mask & bit(0, col) == 0 {
            let cell = (0u8, col);
            seen.insert(cell);
            queue.push_back(cell);
        }
    }
    while let Some((row, col)) = queue.pop_front() {
        let neighbors = [
            row.checked_sub(1).map(|next| (next, col)),
            if row + 1 < region_lines {
                Some((row + 1, col))
            } else {
                None
            },
            col.checked_sub(1).map(|next| (row, next)),
            if usize::from(col) + 1 < BOARD_COLS {
                Some((row, col + 1))
            } else {
                None
            },
        ];
        for neighbor in neighbors.into_iter().flatten() {
            if mask & bit(neighbor.0, neighbor.1) != 0 || !seen.insert(neighbor) {
                continue;
            }
            queue.push_back(neighbor);
        }
    }

    let mut sealed = 0u8;
    for row in 0..region_lines {
        for col in 0..BOARD_COLS as u8 {
            if mask & bit(row, col) == 0 && !seen.contains(&(row, col)) {
                sealed = sealed.saturating_add(1);
            }
        }
    }
    sealed
}

fn generate_tails_for_args(args: &Args, length: usize) -> Result<Vec<Vec<Piece>>, String> {
    generate_tails_for_args_with_prefix(args, length, &[])
}

fn generate_tails_for_args_with_prefix(
    args: &Args,
    length: usize,
    prefix: &[Piece],
) -> Result<Vec<Vec<Piece>>, String> {
    if prefix.len() > length {
        return Ok(Vec::new());
    }
    let previous_piece = if args.hold.is_none() && args.bag_index > 0 {
        Some((args.bag_index - 1, args.current))
    } else {
        None
    };
    let limit = if prefix.is_empty() {
        args.tail_limit
    } else {
        usize::MAX
    };
    let mut tails = generate_tails_with_previous(
        &args.preview,
        args.bag_index,
        length,
        limit,
        previous_piece,
    )?;
    if !prefix.is_empty() {
        tails.retain(|tail| tail.starts_with(prefix));
        if args.tail_limit > 0 && tails.len() > args.tail_limit {
            tails = even_tail_sample(tails, args.tail_limit);
        }
    }
    Ok(tails)
}

#[cfg(test)]
fn generate_tails(
    preview: &[Piece],
    bag_index: usize,
    length: usize,
    limit: usize,
) -> Result<Vec<Vec<Piece>>, String> {
    generate_tails_with_previous(preview, bag_index, length, limit, None)
}

fn generate_tails_with_previous(
    preview: &[Piece],
    bag_index: usize,
    length: usize,
    limit: usize,
    previous_piece: Option<(usize, Piece)>,
) -> Result<Vec<Vec<Piece>>, String> {
    if length == 0 {
        return Ok(vec![Vec::new()]);
    }
    if limit == 0 {
        return Ok(Vec::new());
    }
    let mut known: HashMap<(usize, usize), Piece> = HashMap::new();
    if let Some((previous_index, piece)) = previous_piece {
        let bag = previous_index / 7;
        let slot = previous_index % 7;
        known.insert((bag, slot), piece);
    }
    for (offset, piece) in preview.iter().copied().enumerate() {
        let absolute = bag_index + offset;
        let bag = absolute / 7;
        let slot = absolute % 7;
        if let Some(previous) = known.insert((bag, slot), piece) {
            if previous != piece {
                return Err("duplicate known bag slot".to_string());
            }
        }
    }
    for bag in 0..=((bag_index + preview.len() + length) / 7 + 1) {
        let mut used = HashSet::new();
        for slot in 0..7 {
            if let Some(piece) = known.get(&(bag, slot)) {
                if !used.insert(*piece) {
                    return Err("known preview repeats a piece within one bag".to_string());
                }
            }
        }
    }

    let start = bag_index + preview.len();
    let mut results = Vec::new();
    let mut prefix = Vec::new();
    let mut assigned: HashMap<(usize, usize), Piece> = HashMap::new();
    let generation_limit = if length <= 8 { usize::MAX } else { limit };
    generate_tails_rec(
        start,
        length,
        generation_limit,
        &known,
        &mut assigned,
        &mut prefix,
        &mut results,
    );
    if results.len() <= limit {
        return Ok(results);
    }
    Ok(even_tail_sample(results, limit))
}

fn even_tail_sample(tails: Vec<Vec<Piece>>, limit: usize) -> Vec<Vec<Piece>> {
    if limit == 0 || tails.is_empty() {
        return Vec::new();
    }
    if tails.len() <= limit {
        return tails;
    }
    (0..limit)
        .map(|index| tails[(index * tails.len()) / limit].clone())
        .collect()
}

fn generate_tails_rec(
    absolute_slot: usize,
    remaining: usize,
    limit: usize,
    known: &HashMap<(usize, usize), Piece>,
    assigned: &mut HashMap<(usize, usize), Piece>,
    prefix: &mut Vec<Piece>,
    results: &mut Vec<Vec<Piece>>,
) {
    if results.len() >= limit {
        return;
    }
    if remaining == 0 {
        results.push(prefix.clone());
        return;
    }
    let bag = absolute_slot / 7;
    let slot = absolute_slot % 7;
    if let Some(piece) = known.get(&(bag, slot)).copied() {
        prefix.push(piece);
        generate_tails_rec(
            absolute_slot + 1,
            remaining - 1,
            limit,
            known,
            assigned,
            prefix,
            results,
        );
        prefix.pop();
        return;
    }

    let mut used = HashSet::new();
    for candidate_slot in 0..7 {
        if let Some(piece) = known.get(&(bag, candidate_slot)) {
            used.insert(*piece);
        }
        if let Some(piece) = assigned.get(&(bag, candidate_slot)) {
            used.insert(*piece);
        }
    }
    for piece in ALL_PIECES {
        if used.contains(&piece) {
            continue;
        }
        assigned.insert((bag, slot), piece);
        prefix.push(piece);
        generate_tails_rec(
            absolute_slot + 1,
            remaining - 1,
            limit,
            known,
            assigned,
            prefix,
            results,
        );
        prefix.pop();
        assigned.remove(&(bag, slot));
        if results.len() >= limit {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_clear_collapses_rows() {
        let full_bottom = (0..BOARD_COLS).fold(0, |mask, col| mask | bit(1, col as u8));
        let upper_cell = bit(0, 4);
        let (after, cleared) = clear_full_rows(full_bottom | upper_cell, 2);
        assert_eq!(cleared, 1);
        assert_eq!(after, bit(1, 4));
    }

    #[test]
    fn tails_respect_known_bag_pieces() {
        let preview = parse_piece_list("IZOZT").unwrap();
        let tails = generate_tails(&preview, 5, 2, 20).unwrap();
        assert!(!tails.is_empty());
        for tail in tails {
            assert_ne!(tail[0], Piece::O);
            assert_ne!(tail[0], Piece::Z);
            assert_ne!(tail[0], Piece::T);
        }
    }

    #[test]
    fn boundary_tails_respect_current_piece_slot() {
        let args = Args {
            current: Piece::T,
            hold: None,
            preview: parse_piece_list("OSILZ").unwrap(),
            bag_index: 1,
            initial_mask: 0,
            max_locks: 10,
            max_lines: 4,
            tail_limit: 20,
            candidate_limit: 8,
            max_states: 500,
            signatures: parse_signatures("any").unwrap(),
            include_soft_drop: false,
            chain_pcs: 4,
            branch_limit: 4,
            total_locks: 40,
            bridge_locks: 1,
            bridge_beam: 20,
            bridge_candidate_limit: 8,
            bridge_check_limit: 20,
            bridge_check_min_depth: 0,
            bridge_tail_length: 0,
            bridge_first_candidate_limit: 4,
            belief_depth: 1,
            belief_tail_length: 1,
            belief_tail_prefix: Vec::new(),
            belief_node_limit: 0,
        };

        let tails = generate_tails_for_args(&args, 1).unwrap();

        assert!(!tails.is_empty());
        assert!(tails.iter().all(|tail| tail == &vec![Piece::J]));
    }

    #[test]
    fn rank_returns_json_for_simple_boundary() {
        let args = Args {
            current: Piece::L,
            hold: None,
            preview: parse_piece_list("IOSZJ").unwrap(),
            bag_index: 1,
            initial_mask: 0,
            max_locks: 10,
            max_lines: 4,
            tail_limit: 8,
            candidate_limit: 16,
            max_states: 500,
            signatures: parse_signatures("1+1+2,2+2,1+3,4").unwrap(),
            include_soft_drop: false,
            chain_pcs: 4,
            branch_limit: 2,
            total_locks: 40,
            bridge_locks: 4,
            bridge_beam: 200,
            bridge_candidate_limit: 48,
            bridge_check_limit: 200,
            bridge_check_min_depth: 0,
            bridge_tail_length: 0,
            bridge_first_candidate_limit: 12,
            belief_depth: 3,
            belief_tail_length: 5,
            belief_tail_prefix: Vec::new(),
            belief_node_limit: 0,
        };
        let ranked = rank_boundary(&args).unwrap();
        let json = rank_json(&args, &ranked);
        assert!(json.contains("\"candidates\""));
    }

    #[test]
    fn rank_accepts_partial_mask_for_continuation() {
        let initial = bit(3, 0) | bit(3, 1) | bit(3, 2) | bit(3, 3);
        let args = Args {
            current: Piece::I,
            hold: None,
            preview: parse_piece_list("OTJLS").unwrap(),
            bag_index: 2,
            initial_mask: initial,
            max_locks: 9,
            max_lines: 4,
            tail_limit: 4,
            candidate_limit: 12,
            max_states: 500,
            signatures: parse_signatures("4").unwrap(),
            include_soft_drop: false,
            chain_pcs: 4,
            branch_limit: 2,
            total_locks: 40,
            bridge_locks: 4,
            bridge_beam: 200,
            bridge_candidate_limit: 48,
            bridge_check_limit: 200,
            bridge_check_min_depth: 0,
            bridge_tail_length: 0,
            bridge_first_candidate_limit: 12,
            belief_depth: 3,
            belief_tail_length: 5,
            belief_tail_prefix: Vec::new(),
            belief_node_limit: 0,
        };
        let ranked = rank_boundary(&args).unwrap();
        let json = rank_json(&args, &ranked);
        assert!(json.contains("\"mask\""));
    }

    #[test]
    fn bridge_finds_direct_pc_reentry() {
        let args = Args {
            current: Piece::O,
            hold: None,
            preview: parse_piece_list("OOOOOOOOOOO").unwrap(),
            bag_index: 1,
            initial_mask: 0,
            max_locks: 10,
            max_lines: 4,
            tail_limit: 1,
            candidate_limit: 8,
            max_states: 5000,
            signatures: parse_signatures("2+2").unwrap(),
            include_soft_drop: false,
            chain_pcs: 4,
            branch_limit: 2,
            total_locks: 40,
            bridge_locks: 0,
            bridge_beam: 20,
            bridge_candidate_limit: 8,
            bridge_check_limit: 20,
            bridge_check_min_depth: 0,
            bridge_tail_length: 0,
            bridge_first_candidate_limit: 12,
            belief_depth: 3,
            belief_tail_length: 5,
            belief_tail_prefix: Vec::new(),
            belief_node_limit: 0,
        };

        let result = bridge_boundary(&args).unwrap();

        assert_eq!(result.stopped_reason, "found");
        assert!(result.bridge_locks.is_empty());
        assert_eq!(result.pc_plan.unwrap().locks.len(), 10);
    }

    #[test]
    fn bridge_rank_scores_first_locks() {
        let args = Args {
            current: Piece::O,
            hold: None,
            preview: parse_piece_list("OOOOOOOOOOO").unwrap(),
            bag_index: 1,
            initial_mask: 0,
            max_locks: 10,
            max_lines: 4,
            tail_limit: 1,
            candidate_limit: 8,
            max_states: 5000,
            signatures: parse_signatures("2+2").unwrap(),
            include_soft_drop: false,
            chain_pcs: 4,
            branch_limit: 2,
            total_locks: 40,
            bridge_locks: 1,
            bridge_beam: 20,
            bridge_candidate_limit: 8,
            bridge_check_limit: 20,
            bridge_check_min_depth: 0,
            bridge_tail_length: 0,
            bridge_first_candidate_limit: 4,
            belief_depth: 3,
            belief_tail_length: 5,
            belief_tail_prefix: Vec::new(),
            belief_node_limit: 0,
        };

        let ranked = bridge_rank_boundary(&args).unwrap();
        let json = bridge_rank_json(&args, &ranked);

        assert!(!ranked.is_empty());
        assert_eq!(ranked[0].tested_tails, 1);
        assert_eq!(ranked[0].solved_tails, 1);
        assert!(json.contains("\"avg_pc_locks\""));
    }

    #[test]
    fn belief_rank_scores_adaptive_first_locks() {
        let args = Args {
            current: Piece::O,
            hold: None,
            preview: parse_piece_list("OOOOOOOOOOO").unwrap(),
            bag_index: 1,
            initial_mask: 0,
            max_locks: 10,
            max_lines: 4,
            tail_limit: 1,
            candidate_limit: 8,
            max_states: 5000,
            signatures: parse_signatures("2+2").unwrap(),
            include_soft_drop: false,
            chain_pcs: 4,
            branch_limit: 4,
            total_locks: 40,
            bridge_locks: 1,
            bridge_beam: 20,
            bridge_candidate_limit: 8,
            bridge_check_limit: 20,
            bridge_check_min_depth: 0,
            bridge_tail_length: 0,
            bridge_first_candidate_limit: 4,
            belief_depth: 1,
            belief_tail_length: 0,
            belief_tail_prefix: Vec::new(),
            belief_node_limit: 0,
        };

        let ranked = belief_rank_boundary(&args).unwrap();
        let json = belief_rank_json(&args, &ranked);

        assert!(!ranked.is_empty());
        assert_eq!(ranked[0].tested_tails, 1);
        assert_eq!(ranked[0].solved_tails, 1);
        assert!(json.contains("\"terminal_checks\""));
    }

    #[test]
    fn belief_terminal_finds_known_suffix_pc() {
        let args = Args {
            current: Piece::T,
            hold: None,
            preview: parse_piece_list("OSILZJJOL").unwrap(),
            bag_index: 1,
            initial_mask: 0,
            max_locks: 10,
            max_lines: 4,
            tail_limit: 1,
            candidate_limit: 96,
            max_states: 5000,
            signatures: parse_signatures("any").unwrap(),
            include_soft_drop: false,
            chain_pcs: 4,
            branch_limit: 96,
            total_locks: 40,
            bridge_locks: 1,
            bridge_beam: 20,
            bridge_candidate_limit: 8,
            bridge_check_limit: 20,
            bridge_check_min_depth: 0,
            bridge_tail_length: 0,
            bridge_first_candidate_limit: 4,
            belief_depth: 1,
            belief_tail_length: 0,
            belief_tail_prefix: Vec::new(),
            belief_node_limit: 0,
        };
        let state = State {
            mask: 7_518_289_920,
            current: Some(Piece::O),
            hold: None,
            queue: parse_piece_list("SILZJJOL").unwrap(),
        };

        assert!(has_pc_completion_for_state(&state, &args, 9));
    }

    #[test]
    fn legal_hard_drop_placements_are_grounded_geometric_placements() {
        for piece in ALL_PIECES {
            let geometric_keys: HashSet<_> = generate_placements(piece, 4)
                .into_iter()
                .map(|placement| (placement.rot, placement.row, placement.col))
                .collect();
            let legal = legal_hard_drop_placements(piece, 0, 4);
            assert!(!legal.is_empty(), "{piece:?}");
            for placement in legal {
                assert!(
                    geometric_keys.contains(&(placement.rot, placement.row, placement.col)),
                    "{piece:?} {placement:?}"
                );
                assert!(grounded(placement.mask, 0, 4));
            }
        }
    }

    #[test]
    fn soft_drop_placements_include_hard_drop_placements() {
        for piece in ALL_PIECES {
            let hard: HashSet<_> = legal_hard_drop_placements(piece, 0, 4)
                .into_iter()
                .map(|placement| (placement.rot, placement.row, placement.col))
                .collect();
            let soft: HashSet<_> = legal_soft_drop_placements(piece, 0, 4)
                .into_iter()
                .map(|placement| (placement.rot, placement.row, placement.col))
                .collect();
            assert!(hard.is_subset(&soft), "{piece:?}");
        }
    }
}
