//! Staged move picker for search.
//!
//! Order: TT move -> good captures (MVV-LVA + captHist) -> quiets (history-scored,
//!        including main/cont/pawn/etc.) -> bad captures.
//!
//! Killer/counter stages were removed — quiet ordering relies on history alone
//! (SF pattern, validated by SPRT commit e28c78a).
//!
//! Evasion order: TT move -> evasions (captures scored above quiets).
//!
//! No legality checks — returns pseudo-legal moves; search caller does legality.

use crate::attacks::*;
use crate::bitboard::*;
use crate::board::Board;
use crate::eval::see_value;
use crate::movegen::{generate_captures_into, generate_evasions_into, generate_quiets_into, MoveList};
use crate::see::{see_ge_cached, SeePins};
use crate::types::*;

const MAX_HISTORY: i32 = 16384;

/// Bitboard type alias for threat computation.
pub type Threats = u64;

/// History tables shared across the search.
/// Continuation history, SHARED by every search thread through one `Arc`
/// (relaxed atomics: each entry is an independent counter read and written as
/// a whole clamped value, so no publish ordering is involved and a concurrent
/// update can lose a step, never the clamp). Kept separate from the per-thread
/// tables below: main/capture history is what makes Lazy-SMP threads search
/// different trees (sharing all three lost 16 Elo, #3590), whereas the
/// continuation table is move-pattern knowledge that every thread can reuse.
pub struct ContHist {
    pub t: [[[[std::sync::atomic::AtomicI16; 64]; CONT_PLANES]; 64]; CONT_PLANES],
}

impl ContHist {
    pub fn shared_zeroed() -> std::sync::Arc<ContHist> {
        unsafe {
            let layout = std::alloc::Layout::new::<ContHist>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut ContHist;
            if ptr.is_null() { std::alloc::handle_alloc_error(layout); }
            std::sync::Arc::from(Box::from_raw(ptr))
        }
    }
    fn for_each(&self, f: impl Fn(&std::sync::atomic::AtomicI16)) {
        for a in self.t.iter() { for b in a.iter() { for c in b.iter() { for v in c.iter() { f(v); } } } }
    }
    pub fn clear(&self) { self.for_each(|v| v.store(0, std::sync::atomic::Ordering::Relaxed)); }
    /// Age every entry. Shared: main calls this once per go, helpers never do.
    pub fn age(&self, factor: i32, divisor: i32) {
        self.for_each(|v| v.store((v.load(std::sync::atomic::Ordering::Relaxed) as i32 * factor / divisor) as i16, std::sync::atomic::Ordering::Relaxed));
    }
    #[cfg(test)]
    pub fn assert_clear_for_test(&self) {
        self.for_each(|v| assert_eq!(v.load(std::sync::atomic::Ordering::Relaxed), 0, "continuation history was not cleared"));
    }
}

pub struct History {
    /// Main history: [from_threatened][to_threatened][from][to]
    /// Threat-aware 4D indexing — separate history for moves escaping/entering threats.
    /// i16 storage: the gravity update keeps every entry within ±MAX_HISTORY
    /// (16384), so i16 is exact, and it halves the table from 64 KB to 32 KB.
    /// The 4D read in quiet scoring is scattered (threat bits × from × to), and
    /// at 64 KB the table alone exceeded L1D; perf showed that read as the
    /// hottest cache-miss site in `next_slow`.
    pub main: [[[[i16; 64]; 64]; 2]; 2],
    /// Capture history: [piece 0-11][to][captured_type 0-6]
    /// captured_type uses 0-6 scheme (0=empty, 1=pawn, ..., 6=king).
    /// int16 values (i32 causes different gravity behavior).
    pub capture: [[[i16; 7]; 64]; CONT_PLANES],
    /// Expected static-eval change of a quiet move: [piece 0-11][to], in
    /// 1/16 cp, relative to `eval_gain_mean`. Trained from the evals the search
    /// computes anyway, so a quiet is rated before it has ever failed or cut.
    pub eval_gain: [[i16; 64]; CONT_PLANES],
    /// Running mean of that change over all quiets, in 1/1024 cp. Entries are
    /// deviations from it, so an untrained entry (0) means "average move" and
    /// the net's tempo bias drops out.
    pub eval_gain_mean: i32,
    /// The same for captures, on top of what the victim is worth:
    /// [piece 0-11][to][captured_type 0-6], in 1/16 cp, relative to
    /// `capture_gain_mean`. Tells a capture that keeps its material from one
    /// the eval already sees being answered.
    pub capture_gain: [[[i16; 7]; 64]; CONT_PLANES],
    /// Running mean of (eval change - victim value) over captures, 1/1024 cp.
    pub capture_gain_mean: i32,
}

/// All-zero stand-ins for a continuation plane / pawn-history row that does
/// not exist at this node (see `generate_and_score_quiets`).
static ZERO_CONT_PLANE: [[std::sync::atomic::AtomicI16; 64]; CONT_PLANES] =
    [const { [const { std::sync::atomic::AtomicI16::new(0) }; 64] }; CONT_PLANES];
static ZERO_PAWN_PLANE: [[i16; 64]; CONT_PLANES] = [[0; 64]; CONT_PLANES];

impl History {
    /// Get main history score for a move given enemy threat bitboard.
    #[inline(always)]
    pub fn main_score(&self, from: u8, to: u8, threats: Threats) -> i32 {
        if crate::search::FEAT_4D_HISTORY.load(std::sync::atomic::Ordering::Relaxed) {
            let ft = ((threats >> from) & 1) as usize;
            let tt = ((threats >> to) & 1) as usize;
            self.main[ft][tt][from as usize][to as usize] as i32
        } else {
            self.main[0][0][from as usize][to as usize] as i32
        }
    }

    /// Get mutable reference to main history entry for a move given enemy threats.
    #[inline(always)]
    pub fn main_entry(&mut self, from: u8, to: u8, threats: Threats) -> &mut i16 {
        if crate::search::FEAT_4D_HISTORY.load(std::sync::atomic::Ordering::Relaxed) {
            let ft = ((threats >> from) & 1) as usize;
            let tt = ((threats >> to) & 1) as usize;
            &mut self.main[ft][tt][from as usize][to as usize]
        } else {
            &mut self.main[0][0][from as usize][to as usize]
        }
    }

    /// Allocate a zeroed History directly on the heap. The struct is ~1.4MB;
    /// `new()` builds it via stack array literals, which overflows the default
    /// test-thread stack. All fields are valid when zeroed (NO_MOVE == 0).
    pub fn boxed_zeroed() -> Box<History> {
        unsafe {
            let layout = std::alloc::Layout::new::<History>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut History;
            if ptr.is_null() { std::alloc::handle_alloc_error(layout); }
            Box::from_raw(ptr)
        }
    }

    pub fn clear(&mut self) {
        self.main = [[[[0; 64]; 64]; 2]; 2];
        self.capture = [[[0i16; 7]; 64]; CONT_PLANES];
        self.eval_gain = [[0; 64]; CONT_PLANES];
        self.eval_gain_mean = 0;
        self.capture_gain = [[[0; 7]; 64]; CONT_PLANES];
        self.capture_gain_mean = 0;
    }

    /// Copy all table contents from `src`. Used to seed Lazy SMP
    /// helpers with the main thread's accumulated history at spawn
    /// time, so helpers don't start every search with empty ordering
    /// info. Arrays of POD types — compiles to memcpy on the heap, no
    /// stack alloc.
    pub fn copy_from(&mut self, src: &History) {
        self.main = src.main;
        self.capture = src.capture;
        self.eval_gain = src.eval_gain;
        self.eval_gain_mean = src.eval_gain_mean;
        self.capture_gain = src.capture_gain;
        self.capture_gain_mean = src.capture_gain_mean;
    }

    /// Learn from a quiet move that changed the mover's static eval by `gain`
    /// cp. The clamp keeps one tactical swing from dominating the mean and
    /// keeps every entry inside i16 (|deviation| <= 800 cp = 12800 units).
    #[inline]
    pub fn update_eval_gain(&mut self, piece: usize, to: u8, gain: i32) {
        Self::learn_gain(&mut self.eval_gain[piece][to as usize], &mut self.eval_gain_mean, gain);
    }

    /// Learn from a capture that changed the mover's static eval by `gain` cp
    /// more than its victim's value (`victim_eval_value`).
    #[inline]
    pub fn update_capture_gain(&mut self, piece: usize, to: u8, victim: usize, gain: i32) {
        Self::learn_gain(&mut self.capture_gain[piece][to as usize][victim], &mut self.capture_gain_mean, gain);
    }

    #[inline]
    fn learn_gain(entry: &mut i16, mean: &mut i32, gain: i32) {
        let gain = gain.clamp(-400, 400);
        let deviation = gain - (*mean >> 10);
        *mean += deviation;
        let v = *entry as i32;
        *entry = (v + (deviation * 16 - v) / 8) as i16;
    }

    /// Age all history tables by multiplying by factor/divisor (e.g. 4/5 = 0.80).
    /// Preserves useful information from prior searches while letting new data dominate.
    pub fn age(&mut self, factor: i32, divisor: i32) {
        for t0 in self.main.iter_mut() {
            for t1 in t0.iter_mut() {
                for row in t1.iter_mut() {
                    for v in row.iter_mut() { *v = (*v as i32 * factor / divisor) as i16; }
                }
            }
        }
        for plane in self.capture.iter_mut() {
            for row in plane.iter_mut() {
                for v in row.iter_mut() { *v = (*v as i32 * factor / divisor) as i16; }
            }
        }
    }

    /// Update main history with gravity (bonus capped, decayed toward zero).
    /// Computed in i32 and stored as i16: with |entry| <= MAX_HISTORY and
    /// |clamped| <= MAX_HISTORY the result is again within ±MAX_HISTORY, so
    /// the narrowing is exact (no clamp needed, unlike `update_cont_history`).
    pub fn update_history(entry: &mut i16, bonus: i32) {
        let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        let val = *entry as i32;
        let new_val = val + clamped - val * clamped.abs() / MAX_HISTORY;
        debug_assert!(new_val.abs() <= MAX_HISTORY);
        *entry = new_val as i16;
    }

    /// Update continuation history (i16 entries) with gravity.
    /// Uses same formula as update_history but with i16 values and MAX_HISTORY divisor.
    /// Plain (per-thread) gravity update — used by capture history.
    pub fn update_cont_history(entry: &mut i16, bonus: i32) {
        let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        let val = *entry as i32;
        let new_val = val + clamped - val * clamped.abs() / MAX_HISTORY;
        *entry = new_val.clamp(-32000, 32000) as i16;
    }

    /// Same gravity update against a SHARED atomic entry (continuation history).
    pub fn update_shared_cont(entry: &std::sync::atomic::AtomicI16, bonus: i32) {
        let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        let val = entry.load(std::sync::atomic::Ordering::Relaxed) as i32;
        let new_val = val + clamped - val * clamped.abs() / MAX_HISTORY;
        entry.store(new_val.clamp(-32000, 32000) as i16, std::sync::atomic::Ordering::Relaxed);
    }

    /// Update cont-hist with gravity factor derived from a combined "base"
    /// score (typically cont_hist + main_hist / 2). A cont-hist blend
    /// technique from Stormphrax — gravity uses the move's combined signal strength
    /// instead of just the cell's own value, so cont-hist can converge
    /// even when main_hist already encodes the move's quality.
    ///
    /// `cur` is the caller's ALREADY-LOADED value of `entry`. It is passed in
    /// rather than re-loaded because the caller also needs it to build `base`,
    /// and this table is shared across threads: two loads of one shared entry
    /// can straddle another thread's store, which would compute the gravity
    /// pull-back from one value and apply the increment to a different one.
    /// Gravity is self-limiting only when the pull-back is proportional to the
    /// value being written, so the two must be the same read. Before the tables
    /// were shared both reads were per-thread and equal by construction; taking
    /// the caller's value restores that by construction and drops one atomic
    /// load from a hot path. Threads=1 is bit-identical either way.
    pub fn update_cont_history_with_base(entry: &std::sync::atomic::AtomicI16, cur: i32, base: i32, bonus: i32) {
        let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
        let new_val = cur + clamped - base * clamped.abs() / MAX_HISTORY;
        entry.store(new_val.clamp(-32000, 32000) as i16, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Number of continuation-history *planes* — the size of `cont_hist`'s FIRST
/// dimension, which selects the sub-table by the PRIOR move.
///
/// Every cont-hist read and write derives its sub-table from
/// `moved_piece_stack[ply]`, so this constant is the single source of truth for
/// the bound check at each of those sites. Bound-check against this constant
/// (or `cont_hist.len()`), never a literal `13`: a plane-count change that
/// missed even one hardcoded site would silently drop writes into the new
/// planes rather than failing loudly.
pub const CONT_PLANES: usize = 12;

/// Map a Coda piece (0-11, color*6+pt) to packed history piece index (0-11).
/// NO_PIECE (12) is the out-of-range sentinel on the per-ply move stack.
#[inline(always)]
pub fn go_piece(p: Piece) -> usize {
    debug_assert!(p < 12, "go_piece called with NO_PIECE");
    p as usize
}

/// Map a piece type (0-5: PAWN..KING) to captured type index (1-6).
/// 0=empty, 1=pawn, 2=knight, 3=bishop, 4=rook, 5=queen, 6=king.
/// Coda PieceType: 0=PAWN, 1=KNIGHT, 2=BISHOP, 3=ROOK, 4=QUEEN, 5=KING.
/// Mapping: pt + 1.
#[inline(always)]
pub fn captured_type(pt: PieceType) -> usize {
    debug_assert!(pt <= 5, "captured_type called with NO_PIECE_TYPE");
    (pt + 1) as usize
}

/// MovePicker stages.
///
/// Discriminants are explicit so that the four "picking" stages
/// (GoodCaptures, Quiets, BadCaptures, Evasions) form a single contiguous
/// range starting at PICK_BASE. The hot-path check in `next()` becomes
/// `(stage as u8).wrapping_sub(PICK_BASE) < 4` — a single subtract+compare
/// instead of an OR of four equalities.
#[derive(PartialEq, Eq, Clone, Copy)]
#[repr(u8)]
enum Stage {
    // Non-picking transitions
    TTMove = 0,
    GenerateCaptures = 1,
    GenerateQuiets = 2,
    Done = 3,
    EvasionTTMove = 4,
    GenerateEvasions = 5,
    RootOrdered = 6,

    // Picking stages — contiguous range [PICK_BASE..PICK_BASE+4)
    GoodCaptures = 16,
    Quiets = 17,
    BadCaptures = 18,
    Evasions = 19,
}

const PICK_BASE: u8 = Stage::GoodCaptures as u8;

pub struct MovePicker {
    stage: Stage,
    tt_move: Move,
    // Pointer to the History struct (lives for the duration of search)
    history: *const History,
    // Deferred continuation-history lookup context (resolved only when
    // quiets or evasions are actually scored, skipping work on TT/good-capture cutoffs).
    cont: *const ContHist,
    ply_stack: *const crate::search::PlyState,
    stack_len: usize,
    ply: usize,
    pawn_hist_ptr: Option<*const [[i16; 64]; CONT_PLANES]>,
    // Main moves list and scores. Bad captures are packed into the tail
    // `[bad_start..MAX_MOVES]` in forward generation order, halving MovePicker's
    // stack footprint (~3.24 KB -> ~1.65 KB).
    moves: MoveList,
    scores: [std::mem::MaybeUninit<i32>; 256],
    index: usize,
    bad_start: usize,
    pub skip_quiet: bool,
    threats: Threats, // enemy attack bitboard for threat-aware history
    checkers: Bitboard,
    pinned: Bitboard,
    // NMP threat square (-1 = none)
    pub threat_sq: i32,
}

impl MovePicker {
    /// Resolve continuation-history sub-table pointers at plies 1, 2, 4, 6 back.
    #[inline]
    fn resolve_cont_hist_subs(&self) -> [Option<*const [[std::sync::atomic::AtomicI16; 64]; CONT_PLANES]>; 4] {
        let mut subs: [Option<*const [[std::sync::atomic::AtomicI16; 64]; CONT_PLANES]>; 4] = [None; 4];
        let offsets = [1usize, 2, 4, 6];
        let cont = unsafe { &*self.cont };
        for (i, &off) in offsets.iter().enumerate() {
            if self.ply >= off && self.ply - off < self.stack_len {
                let st = unsafe { &*self.ply_stack.add(self.ply - off) };
                let prior_piece = st.moved_piece as usize;
                let prior_to = st.moved_to as usize;
                if prior_piece < CONT_PLANES && prior_to < 64 {
                    subs[i] = Some(&cont.t[prior_piece][prior_to] as *const [[std::sync::atomic::AtomicI16; 64]; CONT_PLANES]);
                }
            }
        }
        subs
    }

    /// Create a new MovePicker for main search (non-evasion).
    pub fn new(
        _board: &Board,
        tt_move: Move,
        ply: usize,
        checkers: Bitboard,
        pinned: Bitboard,
        history: &History,
        cont: &ContHist,
        _prev_move: Move,
        pawn_hist: Option<&[[i16; 64]; CONT_PLANES]>,
        threats: Threats,
        ply_stack: &[crate::search::PlyState],
    ) -> Self {
        let pawn_hist_ptr = pawn_hist.map(|ph| ph as *const [[i16; 64]; CONT_PLANES]);

        MovePicker {
            stage: Stage::TTMove,
            tt_move,
            history: history as *const History,
            cont: cont as *const ContHist,
            ply_stack: ply_stack.as_ptr(),
            stack_len: ply_stack.len(),
            ply,
            pawn_hist_ptr,
            moves: MoveList::new(),
            scores: unsafe { std::mem::MaybeUninit::uninit().assume_init() },
            index: 0,
            bad_start: crate::movegen::MAX_MOVES,
            skip_quiet: false,
            threats,
            checkers,
            pinned,
            threat_sq: -1,
        }
    }

    /// Create a MovePicker for evasion mode (when in check).
    pub fn new_evasion(
        tt_move: Move,
        ply: usize,
        checkers: Bitboard,
        pinned: Bitboard,
        history: &History,
        cont: &ContHist,
        _prev_move: Move,
        pawn_hist: Option<&[[i16; 64]; CONT_PLANES]>,
        threats: Threats,
        ply_stack: &[crate::search::PlyState],
    ) -> Self {
        let pawn_hist_ptr = pawn_hist.map(|ph| ph as *const [[i16; 64]; CONT_PLANES]);

        MovePicker {
            stage: Stage::EvasionTTMove,
            tt_move,
            history: history as *const History,
            cont: cont as *const ContHist,
            ply_stack: ply_stack.as_ptr(),
            stack_len: ply_stack.len(),
            ply,
            pawn_hist_ptr,
            moves: MoveList::new(),
            scores: unsafe { std::mem::MaybeUninit::uninit().assume_init() },
            index: 0,
            bad_start: crate::movegen::MAX_MOVES,
            skip_quiet: false,
            threats,
            checkers,
            pinned,
            threat_sq: -1,
        }
    }

    /// Get the next move to try. Returns NO_MOVE when exhausted.
    /// No legality checks — caller must check legality.
    /// Get next move in staged order.
    ///
    /// Fast path: when we're in one of the four picking stages
    /// (GoodCaptures/Quiets/BadCaptures/Evasions) AND there are moves left,
    /// return pick_best directly. Steady-state move iteration sits here for
    /// most calls; bypassing the 13-arm Stage match saves the bounds-check +
    /// indirect-jump pair on every call.
    #[inline(always)]
    pub fn next(&mut self, board: &Board) -> Move {
        let mut pins = SeePins::empty();
        self.next_with_pins(board, &mut pins)
    }

    #[inline(always)]
    pub fn next_with_pins(&mut self, board: &Board, see_pins: &mut SeePins) -> Move {
        // Picking stages have contiguous discriminants — see Stage definition.
        if self.index < self.moves.len
            && (self.stage as u8).wrapping_sub(PICK_BASE) < 4
        {
            return self.pick_best();
        }
        self.next_slow(board, see_pins)
    }

    #[inline(never)]
    fn next_slow(&mut self, board: &Board, see_pins: &mut SeePins) -> Move {
        loop {
            match self.stage {
                Stage::TTMove => {
                    self.stage = Stage::GenerateCaptures;
                    // Validate is_legal in addition to is_pseudo_legal: pseudo-legal
                    // accepts king-into-attacked-square + pinned-piece-off-line,
                    // and Coda's make_move doesn't verify king safety. Without
                    // is_legal, an illegal TT move can reach pv_table[0][0] and
                    // be emitted as bestmove — this has cost a real game by
                    // forfeit.
                    if self.tt_move != NO_MOVE
                        && is_pseudo_legal(board, self.tt_move)
                        && board.is_legal(self.tt_move, self.pinned, self.checkers)
                    {
                        return self.tt_move;
                    }
                }

                Stage::GenerateCaptures => {
                    self.generate_and_score_captures(board, see_pins);
                    self.stage = Stage::GoodCaptures;
                    self.index = 0;
                }

                Stage::GoodCaptures => {
                    // TT move already filtered during scoring
                    if self.index < self.moves.len {
                        return self.pick_best();
                    }
                    if self.skip_quiet {
                        self.stage = Stage::BadCaptures;
                        self.restore_bad_captures();
                    } else {
                        self.stage = Stage::GenerateQuiets;
                    }
                }

                Stage::GenerateQuiets => {
                    self.generate_and_score_quiets(board, see_pins);
                    self.stage = Stage::Quiets;
                }

                Stage::Quiets => {
                    // TT move already filtered during scoring.
                    if self.index < self.moves.len {
                        return self.pick_best();
                    }
                    self.stage = Stage::BadCaptures;
                    self.restore_bad_captures();
                }

                Stage::BadCaptures => {
                    // TT move already filtered during capture scoring
                    if self.index < self.moves.len {
                        return self.pick_best();
                    }
                    self.stage = Stage::Done;
                }

                Stage::Done => {
                    return NO_MOVE;
                }

                // Evasion stages
                Stage::EvasionTTMove => {
                    self.stage = Stage::GenerateEvasions;
                    if self.tt_move != NO_MOVE && is_pseudo_legal(board, self.tt_move)
                        && board.is_legal(self.tt_move, self.pinned, self.checkers) {
                            return self.tt_move;
                        }
                }

                Stage::GenerateEvasions => {
                    self.generate_and_score_evasions(board);
                    self.stage = Stage::Evasions;
                }

                Stage::Evasions => {
                    // TT move already filtered during evasion scoring
                    if self.index < self.moves.len {
                        return self.pick_best();
                    }
                    self.stage = Stage::Done;
                }

                Stage::RootOrdered => {
                    if self.index < self.moves.len {
                        let mv = self.moves.get(self.index);
                        self.index += 1;
                        return mv;
                    }
                    self.stage = Stage::Done;
                }
            }
        }
    }

    /// Re-order root moves (after the pinned first move) descending by
    /// cumulative node count spent on each move in prior iterations.
    /// Stable sort preserves MovePicker ordering for ties / 0-node moves.
    /// Runs at ply 0 only (zero cost at interior nodes and zero extra locals
    /// in negamax).
    #[inline(never)]
    pub fn prepare_root_order(
        &mut self,
        board: &Board,
        root_move_nodes: &[u64],
        root_idx: fn(Move) -> usize,
    ) {
        let mut buf = [NO_MOVE; crate::movegen::MAX_MOVES];
        let mut len = 0usize;
        loop {
            let mv = self.next(board);
            if mv == NO_MOVE {
                break;
            }
            if len < buf.len() {
                buf[len] = mv;
                len += 1;
            }
        }
        let start = if len > 0 && self.tt_move != NO_MOVE && buf[0] == self.tt_move {
            1
        } else {
            0
        };
        if len > start + 1 {
            let has_counts = buf[start..len].iter().any(|&m| root_move_nodes[root_idx(m)] > 0);
            if has_counts {
                buf[start..len].sort_by(|&a, &b| {
                    root_move_nodes[root_idx(b)].cmp(&root_move_nodes[root_idx(a)])
                });
            }
        }
        self.moves.clear();
        for &mv in &buf[..len] {
            self.moves.push(mv);
        }
        self.index = 0;
        self.stage = Stage::RootOrdered;
    }

    /// Generate all captures, partition into good (SEE >= 0) and bad (SEE < 0).
    /// Bad captures are staged in a leaf-local buffer and copied into the tail
    /// `[bad_start..MAX_MOVES]` in exact forward generation order so MovePicker's
    /// persistent frame does not carry separate bad-capture arrays across recursion.
    #[inline(never)]
    fn generate_and_score_captures(&mut self, board: &Board, see_pins: &mut SeePins) {
        self.moves.clear();
        generate_captures_into(board, &mut self.moves);
        let generated = self.moves.len;
        let mut kept = 0usize;
        let mut bad_moves: [std::mem::MaybeUninit<Move>; 256] =
            unsafe { std::mem::MaybeUninit::uninit().assume_init() };
        let mut bad_scores: [std::mem::MaybeUninit<i32>; 256] =
            unsafe { std::mem::MaybeUninit::uninit().assume_init() };
        let mut bad_len = 0usize;

        let history = unsafe { &*self.history };
        let see_hist_scale = crate::search::CAPT_SEE_HIST_SCALE.load(std::sync::atomic::Ordering::Relaxed);

        for i in 0..generated {
            let m = self.moves.get(i);
            if m == self.tt_move {
                continue;
            }
            let capt_hist = capt_hist_score_static(board, history, m);
            let cap_score = mvv_lva(board, m) + capt_hist + capture_gain_score(board, history, m);
            let see_threshold = -capt_hist * see_hist_scale / MAX_HISTORY;
            if !see_ge_cached(board, m, see_threshold, see_pins) {
                if bad_len < 256 {
                    bad_moves[bad_len].write(m);
                    bad_scores[bad_len].write(cap_score);
                    bad_len += 1;
                }
            } else {
                self.moves.set(kept, m);
                self.scores[kept].write(cap_score);
                kept += 1;
            }
        }
        let max_bad = crate::movegen::MAX_MOVES - kept;
        let stored_bad = bad_len.min(max_bad);
        let bad_start = crate::movegen::MAX_MOVES - stored_bad;
        for j in 0..stored_bad {
            self.moves.set_slot(bad_start + j, unsafe { bad_moves[j].assume_init() });
            self.scores[bad_start + j].write(unsafe { bad_scores[j].assume_init() });
        }
        self.bad_start = bad_start;
        self.moves.len = kept;
        self.index = 0;
    }

    /// Generate and score quiets. TT move is filtered out.
    fn generate_and_score_quiets(&mut self, board: &Board, see_pins: &mut SeePins) {
        let mut dc_candidates: Bitboard = 0;
        let checking_sqs: [Bitboard; 6] = {
            let opponent = if board.side_to_move == 0 { 1u8 } else { 0u8 };
            let their_king_bb = board.pieces[KING as usize] & board.colors[opponent as usize];
            if their_king_bb != 0 {
                dc_candidates = board.discovered_check_candidates();
                let their_king_sq = their_king_bb.trailing_zeros();
                let occ = board.occupied();
                let bishop = bishop_attacks(their_king_sq, occ);
                let rook = rook_attacks(their_king_sq, occ);
                [
                    pawn_attacks(opponent, their_king_sq), // PAWN
                    knight_attacks(their_king_sq),         // KNIGHT
                    bishop,                                // BISHOP
                    rook,                                  // ROOK
                    bishop | rook,                         // QUEEN
                    0, // KING (can't give direct check)
                ]
            } else {
                [0; 6]
            }
        };

        self.moves.clear();
        generate_quiets_into(board, &mut self.moves);
        self.moves.remove(self.tt_move);
        if self.moves.len > self.bad_start {
            // Only reachable in synthetic >256 pseudo-legal-move positions.
            self.bad_start = self.moves.len;
        }
        let n = self.moves.len;

        let history = unsafe { &*self.history };

        // Per-node invariants hoisted out of the scoring loop: atomic
        // tunable loads and board-derived bitboards. Pure loads with no
        // side effects — the per-move scoring arithmetic is unchanged.
        use std::sync::atomic::Ordering;
        let cm = crate::search::tp10(&crate::search::CONT_HIST_MULT_10X);
        let cont_weights = [cm, cm, 1i32, 1]; // ply-1, ply-2, ply-4, ply-6
        let pw = crate::search::tp10(&crate::search::PAWN_HIST_MULT_10X);
        let null_threat_escape_bonus = crate::search::NULL_THREAT_ESCAPE_BONUS.load(Ordering::Relaxed);
        let escape_bonus_q = crate::search::ESCAPE_BONUS_Q.load(Ordering::Relaxed);
        let escape_bonus_r = crate::search::ESCAPE_BONUS_R.load(Ordering::Relaxed);
        let escape_bonus_minor = crate::search::ESCAPE_BONUS_MINOR.load(Ordering::Relaxed);
        // Indexed by min(pt, 7): pawn/king/NO_PIECE_TYPE get 0.
        let escape_bonus_by_pt: [i32; 8] = [
            0, escape_bonus_minor, escape_bonus_minor, escape_bonus_r, escape_bonus_q, 0, 0, 0,
        ];
        let gain_weight = crate::search::QUIET_GAIN_MULT.load(Ordering::Relaxed);
        let quiet_check_bonus = crate::search::QUIET_CHECK_BONUS.load(Ordering::Relaxed);
        let quiet_check_see_margin = crate::search::QUIET_CHECK_SEE_MARGIN.load(Ordering::Relaxed);
        let kf_bonus = crate::search::KNIGHT_FORK_BONUS.load(Ordering::Relaxed);
        // Threat-lift numerator, hoisted: QUIET_CHECK_BONUS * SCALE/100 (at
        // most 30000 * 2, so `offense_base * t` stays far inside i32).
        let offense_base =
            quiet_check_bonus * crate::search::OFFENSE_SCALE_PCT.load(Ordering::Relaxed) / 100;
        let offense_mover_w = crate::search::OFFENSE_MOVER_W_PCT.load(Ordering::Relaxed);
        let us = board.side_to_move;
        let them = 1 - us;
        let occ = board.colors[us as usize] | board.colors[them as usize];
        let their_bb = board.colors[them as usize];
        let enemy_q = board.pieces[QUEEN as usize] & their_bb;
        let enemy_r = board.pieces[ROOK as usize] & their_bb;
        let enemy_m = (board.pieces[BISHOP as usize] | board.pieces[KNIGHT as usize]) & their_bb;
        let enemy_non_pawns = enemy_q | enemy_r | enemy_m;
        let their_pawns = board.pieces[PAWN as usize] & their_bb;
        let enemy_pawn_attacks = if them == WHITE {
            ((their_pawns & !FILE_A) << 7) | ((their_pawns & !FILE_H) << 9)
        } else {
            ((their_pawns & !FILE_A) >> 9) | ((their_pawns & !FILE_H) >> 7)
        };
        const _: () = assert!(see_value(KNIGHT) == see_value(BISHOP));
        let mover_terms: [i32; 5] = [
            see_value(PAWN) * offense_mover_w / 100,
            see_value(KNIGHT) * offense_mover_w / 100,
            see_value(BISHOP) * offense_mover_w / 100,
            see_value(ROOK) * offense_mover_w / 100,
            see_value(QUEEN) * offense_mover_w / 100,
        ];

        // Reverse-attack reachability masks from enemy non-pawns on current `occ`.
        // For any quiet slider move (from -> to) whose `from` does not lie in the
        // enemy non-pawns' attack mask on `occ`, removing `from` cannot unblock any
        // ray from any enemy non-pawn, so `to`'s threat tier is answered directly
        // by bit-tests against these masks without a per-move slider magic lookup.
        let our_bb = board.colors[us as usize];
        let use_diag = enemy_non_pawns != 0 && n > 6
            && ((board.pieces[BISHOP as usize] | board.pieces[QUEEN as usize]) & our_bb) != 0;
        let use_orth = enemy_non_pawns != 0 && n > 6
            && ((board.pieces[ROOK as usize] | board.pieces[QUEEN as usize]) & our_bb) != 0;
        let mut diag_q = 0u64;
        let mut diag_r = 0u64;
        let mut diag_all = 0u64;
        if use_diag {
            let mut bb = enemy_q;
            while bb != 0 { diag_q |= bishop_attacks(pop_lsb(&mut bb), occ); }
            let mut bb = enemy_r;
            while bb != 0 { diag_r |= bishop_attacks(pop_lsb(&mut bb), occ); }
            let mut bb = enemy_m;
            let mut diag_m = 0u64;
            while bb != 0 { diag_m |= bishop_attacks(pop_lsb(&mut bb), occ); }
            diag_all = diag_q | diag_r | diag_m;
        }
        let mut orth_q = 0u64;
        let mut orth_r = 0u64;
        let mut orth_all = 0u64;
        if use_orth {
            let mut bb = enemy_q;
            while bb != 0 { orth_q |= rook_attacks(pop_lsb(&mut bb), occ); }
            let mut bb = enemy_r;
            while bb != 0 { orth_r |= rook_attacks(pop_lsb(&mut bb), occ); }
            let mut bb = enemy_m;
            let mut orth_m = 0u64;
            while bb != 0 { orth_m |= rook_attacks(pop_lsb(&mut bb), occ); }
            orth_all = orth_q | orth_r | orth_m;
        }
        let queen_q = diag_q | orth_q;
        let queen_r = diag_r | orth_r;
        let queen_all = diag_all | orth_all;

        // Everything the per-move loop reads from `self` is fixed for this
        // generation, so it is resolved once here. A look-back ply with no
        // continuation plane, or a missing pawn-history row, reads an
        // all-zero plane instead of branching per move: the term adds 0
        // either way.
        let threats = self.threats;
        let threat_sq = self.threat_sq;
        let main_4d = crate::search::FEAT_4D_HISTORY.load(Ordering::Relaxed);
        let cont_hist_subs = self.resolve_cont_hist_subs();
        let cont_planes: [&[[std::sync::atomic::AtomicI16; 64]; CONT_PLANES]; 4] =
            std::array::from_fn(|k| match cont_hist_subs[k] {
                Some(sub_ptr) => unsafe { &*sub_ptr },
                None => &ZERO_CONT_PLANE,
            });
        let pawn_plane: &[[i16; 64]; CONT_PLANES] = match self.pawn_hist_ptr {
            Some(ph_ptr) => unsafe { &*ph_ptr },
            None => &ZERO_PAWN_PLANE,
        };

        for i in 0..n {
            let m = self.moves.get(i);

            let from = move_from(m);
            let to = move_to(m);
            let piece = board.piece_at(from);
            // Hoisted: piece_type_at(from) was previously recomputed in up
            // to 4 score-term blocks below.
            let pt = board.piece_type_at(from);
            // A generated move always has a piece on its origin square.
            debug_assert!(piece != NO_PIECE);
            let gp = go_piece(piece);

            let mut score = if main_4d {
                let ft = ((threats >> from) & 1) as usize;
                let tt = ((threats >> to) & 1) as usize;
                history.main[ft][tt][from as usize][to as usize] as i32
            } else {
                history.main[0][0][from as usize][to as usize] as i32
            };

            // Continuation history: plies 1,2 at CONT_HIST_MULT weight, plies 4,6 at 1x weight.
            // Matches Obsidian/Alexandria/Berserk pattern (default 3).
            for (plane, &w) in cont_planes.iter().zip(cont_weights.iter()) {
                score += w * plane[gp][to as usize].load(Ordering::Relaxed) as i32;
            }

            // Pawn history (weight tunable via PAWN_HIST_MULT_10X)
            score += pw * pawn_plane[gp][to as usize] as i32;

            // Expected eval change of the move (1/16 cp units).
            score += history.eval_gain[gp][to as usize] as i32 * gain_weight / 16;

            // Null-move threat: bonus for escaping the threatened square
            if threat_sq >= 0 && from as i32 == threat_sq {
                score += null_threat_escape_bonus;
            }

            // Escape-capture bonus: bonus for moving a piece off a threatened
            // square. All four (Q/R/B/N) now tunable.
            if threats & (1u64 << from) != 0 {
                // Table instead of a match on piece type (jump table, mispredicts).
                score += escape_bonus_by_pt[pt.min(7) as usize];
            }

            // Quiet check bonus: moves that give check.
            // SEE-gated like SF: a check that loses material by more
            // than QUIET_CHECK_SEE_MARGIN is a losing sac — don't order it first.
            // Direct checks are the cheap checking_sqs lookup. Discovered
            // checks (moving a sole blocker of one of our sliders) and
            // castling checks (delivered by the rook) take the same bonus
            // and the same SEE gate; they are confirmed with the exact
            // pre-move test `gives_direct_check`, called only for the rare
            // moves that can qualify: a discovered-check candidate moving,
            // or a castle.
            let gives_check = (pt < 6 && checking_sqs[pt as usize] & (1u64 << to) != 0)
                || ((dc_candidates & (1u64 << from) != 0 || move_flags(m) == FLAG_CASTLE)
                    && board.gives_direct_check(m));
            if gives_check
                && see_ge_cached(board, m, -quiet_check_see_margin, see_pins) {
                score += quiet_check_bonus;
            }

            // Threat lift: a quiet that lands attacking an enemy
            // non-pawn piece is the quiet analogue of the check bonus above,
            // so it is priced in the check bonus's own units. With t the
            // see_value of the most valuable piece attacked from `to` and m the
            // see_value of the mover:
            //
            //     lift = QUIET_CHECK_BONUS * SCALE/100 * t / (t + m*W/100)
            //
            // t / (t + m) is the target's share of the material on the
            // exchange: one half for an even threat (t == m), rising toward 1
            // as the target dwarfs the mover (a pawn hitting a queen), falling
            // toward 0 as the mover dwarfs it (a queen hitting a minor, which
            // can usually just be defended). It is one continuous term in
            // Coda's SEE units; the bound below 1 means that at SCALE=100 a
            // threat never outranks a quiet check. W weights the mover so SPSA
            // can sharpen or flatten that contrast (see OFFENSE_SCALE_PCT).
            // Safety filter: skip if `to` is attacked by an enemy pawn (the
            // pawn recapture would be net negative for any non-pawn mover).
            // Gate on enemy non-pawns, non-king mover, and pawn-safety BEFORE
            // any slider attack lookup (both offense and knight-fork skip when
            // `to` is attacked by an enemy pawn for non-pawn movers).
            let to_bb = 1u64 << to;
            if enemy_non_pawns != 0 && pt < 5 && (pt == 0 || (enemy_pawn_attacks & to_bb) == 0) {
                let from_bb = 1u64 << from;
                let t_val = match pt {
                    0 => {
                        let hits = pawn_attacks(us, to as u32) & enemy_non_pawns;
                        if hits == 0 {
                            0
                        } else if hits & enemy_q != 0 {
                            see_value(QUEEN)
                        } else if hits & enemy_r != 0 {
                            see_value(ROOK)
                        } else {
                            see_value(KNIGHT)
                        }
                    }
                    1 => {
                        let hits = knight_attacks(to as u32) & enemy_non_pawns;
                        if hits == 0 {
                            0
                        } else {
                            // Knight-fork bonus: knight move attacking 2+ enemy
                            // non-pawn pieces from `to` is a fork.
                            if kf_bonus > 0 && (hits & (hits - 1)) != 0 {
                                score += kf_bonus;
                            }
                            if hits & enemy_q != 0 {
                                see_value(QUEEN)
                            } else if hits & enemy_r != 0 {
                                see_value(ROOK)
                            } else {
                                see_value(KNIGHT)
                            }
                        }
                    }
                    2 => {
                        if use_diag && (from_bb & diag_all) == 0 {
                            if to_bb & diag_all == 0 {
                                0
                            } else if to_bb & diag_q != 0 {
                                see_value(QUEEN)
                            } else if to_bb & diag_r != 0 {
                                see_value(ROOK)
                            } else {
                                see_value(KNIGHT)
                            }
                        } else {
                            let hits = bishop_attacks(to as u32, occ & !from_bb) & enemy_non_pawns;
                            if hits == 0 {
                                0
                            } else if hits & enemy_q != 0 {
                                see_value(QUEEN)
                            } else if hits & enemy_r != 0 {
                                see_value(ROOK)
                            } else {
                                see_value(KNIGHT)
                            }
                        }
                    }
                    3 => {
                        if use_orth && (from_bb & orth_all) == 0 {
                            if to_bb & orth_all == 0 {
                                0
                            } else if to_bb & orth_q != 0 {
                                see_value(QUEEN)
                            } else if to_bb & orth_r != 0 {
                                see_value(ROOK)
                            } else {
                                see_value(KNIGHT)
                            }
                        } else {
                            let hits = rook_attacks(to as u32, occ & !from_bb) & enemy_non_pawns;
                            if hits == 0 {
                                0
                            } else if hits & enemy_q != 0 {
                                see_value(QUEEN)
                            } else if hits & enemy_r != 0 {
                                see_value(ROOK)
                            } else {
                                see_value(KNIGHT)
                            }
                        }
                    }
                    _ => {
                        // pt == 4 (QUEEN)
                        if use_diag && use_orth && (from_bb & queen_all) == 0 {
                            if to_bb & queen_all == 0 {
                                0
                            } else if to_bb & queen_q != 0 {
                                see_value(QUEEN)
                            } else if to_bb & queen_r != 0 {
                                see_value(ROOK)
                            } else {
                                see_value(KNIGHT)
                            }
                        } else {
                            let hits = queen_attacks(to as u32, occ & !from_bb) & enemy_non_pawns;
                            if hits == 0 {
                                0
                            } else if hits & enemy_q != 0 {
                                see_value(QUEEN)
                            } else if hits & enemy_r != 0 {
                                see_value(ROOK)
                            } else {
                                see_value(KNIGHT)
                            }
                        }
                    }
                };
                if t_val != 0 {
                    score += offense_base * t_val / (t_val + mover_terms[pt as usize]);
                }
            }

            self.scores[i].write(score);
        }
        self.index = 0;
    }

    /// Generate evasion moves and score them.
    /// Captures scored above quiets. TT move filtered out.
    /// Generate and score evasions.
    ///
    fn generate_and_score_evasions(&mut self, board: &Board) {
        // In place, TT move removed up front, as in generate_and_score_quiets.
        self.moves.clear();
        generate_evasions_into(board, self.checkers, self.pinned, &mut self.moves);
        self.moves.remove(self.tt_move);
        let n = self.moves.len;

        let history = unsafe { &*self.history };

        // Per-node tunable loads hoisted out of the scoring loop (pure
        // atomic loads — quiet-branch arithmetic unchanged).
        let cm = crate::search::tp10(&crate::search::CONT_HIST_MULT_10X);
        let cont_weights = [cm, cm, 1i32, 1]; // ply-1, ply-2, ply-4, ply-6
        let pw = crate::search::tp10(&crate::search::PAWN_HIST_MULT_10X);
        let cont_hist_subs = self.resolve_cont_hist_subs();

        for i in 0..n {
            let m = self.moves.get(i);
            let from = move_from(m);
            let to = move_to(m);
            let flags = move_flags(m);

            // Test capture FIRST so capture-promotions (e.g.
            // pawn-takes-and-promotes) take the capture path rather than the
            // flat promotion score below, which would rank them BELOW ordinary
            // captures.
            let is_cap = board.is_capture(m);
            let score = if is_cap {
                // Capture (possibly also a promotion): MVV-LVA + capture
                // history. mvv_lva folds in the promotion material delta, so
                // capture-promotions rank above ordinary captures.
                //
                // The (1<<20) base makes the capture band uncrossable: quiet
                // history sums span ±80k, so a smaller offset lets a hot quiet
                // outrank a fresh capture of the checker. The constant only
                // has to dominate the mvv+captHist range, which still orders
                // moves within the band.
                (1 << 20) + mvv_lva(board, m) + capt_hist_score_static(board, history, m)
                    + capture_gain_score(board, history, m)
            } else if is_promotion(m) {
                if flags == FLAG_PROMOTE_Q {
                    9000
                } else {
                    -1000 // underpromotions
                }
            } else {
                // Quiet: history + continuation history + pawn history
                let piece = board.piece_at(from);

                let mut s = history.main_score(from, to, self.threats);

                if piece != NO_PIECE {
                    let gp = go_piece(piece);
                    for (i, &w) in cont_weights.iter().enumerate() {
                        if let Some(sub_ptr) = cont_hist_subs[i] {
                            let sub = unsafe { &*sub_ptr };
                            s += w * sub[gp][to as usize].load(std::sync::atomic::Ordering::Relaxed) as i32;
                        }
                    }
                }

                if let Some(ph_ptr) = self.pawn_hist_ptr {
                    if piece != NO_PIECE {
                        let ph = unsafe { &*ph_ptr };
                        s += pw * ph[go_piece(piece)][to as usize] as i32;
                    }
                }

                s
            };

            self.scores[i].write(score);
        }
        self.index = 0;
    }

    /// Point selection directly at the tail-stored bad captures `[bad_start..MAX_MOVES]`.
    #[inline(always)]
    fn restore_bad_captures(&mut self) {
        self.index = self.bad_start;
        self.moves.len = crate::movegen::MAX_MOVES;
    }

    /// Abandon the remaining quiets and move straight to bad captures.
    ///
    /// Called by search when LMP fires: every remaining quiet would be
    /// discarded by the caller anyway, so keeping them in the selection
    /// pool costs O(n²) pick_best scans per node. Replicates exactly the
    /// Quiets-exhausted handoff in next_slow (stage = BadCaptures +
    /// restore_bad_captures). The old `picker.skip_quiet = true` at the
    /// LMP site was dead: that flag is only consulted at the
    /// GoodCaptures → GenerateQuiets transition, which has already
    /// happened by the time LMP fires on a quiet move.
    ///
    /// Behavior note: post-LMP quiets no longer reach search at all, so
    /// they no longer inflate move_count for the bad captures that
    /// follow (previously each discarded quiet bumped move_count before
    /// the skip check, deepening LMR on late bad captures).
    ///
    /// No-op outside the Quiets stage (guard for edge orderings).
    pub fn skip_remaining_quiets(&mut self) {
        if self.stage == Stage::Quiets {
            self.stage = Stage::BadCaptures;
            self.restore_bad_captures();
        }
    }

    /// Selection sort: find best from current index, swap to front, return it.
    /// Selection sort: find best scored move and swap to front.
    fn pick_best(&mut self) -> Move {
        if self.index >= self.moves.len {
            return NO_MOVE;
        }

        let mut best_idx = self.index;
        // SAFETY (all assume_init below): scores[0..moves.len) are written
        // by the generate/restore paths before any move is exposed — see
        // the invariant on the `scores` field declaration. index < moves.len
        // is checked above and the loop bound is moves.len.
        let mut best_score = unsafe { self.scores[self.index].assume_init() };

        for i in (self.index + 1)..self.moves.len {
            let s = unsafe { self.scores[i].assume_init() };
            if s > best_score {
                best_score = s;
                best_idx = i;
            }
        }

        if best_idx != self.index {
            self.moves.swap(self.index, best_idx);
            // Swapping MaybeUninit slots is safe — no reads of the contents.
            self.scores.swap(self.index, best_idx);
        }

        let mv = self.moves.get(self.index);
        self.index += 1;
        mv
    }

}

/// Capture history score for a capture move.
/// Capture history score lookup. Public for use by QMovePicker.
#[inline]
pub fn capt_hist_score_static(board: &Board, history: &History, m: Move) -> i32 {
    let from = move_from(m);
    let to = move_to(m);
    let piece = board.piece_at(from);
    if piece == NO_PIECE {
        return 0;
    }
    let victim_pt = board.piece_type_at(to);
    let ct = if victim_pt == NO_PIECE_TYPE {
        if move_flags(m) == FLAG_EN_PASSANT {
            1 // pawn
        } else {
            0 // empty
        }
    } else {
        captured_type(victim_pt)
    };
    history.capture[go_piece(piece)][to as usize][ct] as i32
}

/// What a captured piece counts for in eval units.
#[inline]
pub fn victim_eval_value(pt: PieceType) -> i32 {
    see_value(pt) * crate::search::SEE_MATERIAL_SCALE.load(std::sync::atomic::Ordering::Relaxed) / 100
}

/// Learned eval change of a capture beyond its victim's value, in cp. 0 for
/// promotions, which the table does not learn from.
#[inline]
pub fn capture_gain_cp(board: &Board, history: &History, m: Move) -> i32 {
    let piece = board.piece_at(move_from(m));
    let victim = board.captured_piece_type(m);
    if piece == NO_PIECE || victim == NO_PIECE_TYPE || is_promotion(m) {
        return 0;
    }
    history.capture_gain[go_piece(piece)][move_to(m) as usize][captured_type(victim)] as i32 / 16
}

/// `capture_gain_cp` as an ordering term. MVV pays MVV_CAP_MULT per SEE unit of
/// victim; an expected eval cp is paid the same as an eval cp of victim.
#[inline]
fn capture_gain_score(board: &Board, history: &History, m: Move) -> i32 {
    capture_gain_cp(board, history, m) * crate::search::MVV_CAP_MULT.load(std::sync::atomic::Ordering::Relaxed) * 100
        / crate::search::SEE_MATERIAL_SCALE.load(std::sync::atomic::Ordering::Relaxed)
}

/// MVV-LVA score for a capture.
fn mvv_lva(board: &Board, m: Move) -> i32 {
    let to = move_to(m);
    let from = move_from(m);

    let mult = crate::search::MVV_CAP_MULT.load(std::sync::atomic::Ordering::Relaxed);
    let target_pt = board.piece_type_at(to);

    // Add the promotion material delta (promoted piece - pawn) so promotions
    // carry a large base bonus. Without it a non-capture promotion scores 0 in
    // MVV and hits an empty capt_hist slot, ranking BELOW any ordinary capture
    // that happens to have a small history score.
    let promo_bonus = if is_promotion(m) {
        let promoted = promotion_piece_type(m);
        (see_value(promoted) - see_value(PAWN)) * mult
    } else {
        0
    };

    if target_pt == NO_PIECE_TYPE {
        // En passant
        if move_flags(m) == FLAG_EN_PASSANT {
            return see_value(PAWN) * mult;
        }
        // Non-capture promotion: promo_bonus is the only contribution.
        return promo_bonus;
    }

    let _attacker_pt = board.piece_type_at(from);

    // MVV only (no LVA), multiplier SPSA-tunable via MVV_CAP_MULT (current default 28)
    see_value(target_pt) * mult + promo_bonus
}

/// Thorough pseudo-legality check for TT moves and defensive PV validation.
/// Must validate all special flags to prevent board corruption.
pub fn is_pseudo_legal(board: &Board, mv: Move) -> bool {
    if mv == NO_MOVE { return false; }
    let from = move_from(mv);
    let to = move_to(mv);

    // Castling: the full check — right held, our king on `from`, our rook on
    // the right's castling-rook square, king and rook paths empty, and no
    // attack on the king's start, transit or destination squares (computed
    // with king and castling rook lifted). Handled before the generic checks
    // below because in Chess960 the king may already stand on its castling
    // destination (from == to) or land on its own rook. This also defends
    // against TT-collision castles on a board where the rook has moved away
    // but a stale right is still set.
    if move_flags(mv) == FLAG_CASTLE {
        return board.castle_is_legal(board.side_to_move, from, to);
    }

    if from > 63 || to > 63 || from == to { return false; }

    let us = board.side_to_move;
    let them = flip_color(us);
    let from_bb = 1u64 << from;
    let to_bb = 1u64 << to;
    let flags = move_flags(mv);

    // Reject invalid flag values (valid: 0,1,2,4,5,6,7)
    if flags == 3 || flags > FLAG_PROMOTE_Q {
        return false;
    }

    // From square must have our piece
    if from_bb & board.colors[us as usize] == 0 {
        return false;
    }
    let pt = board.piece_type_at(from);
    if pt == NO_PIECE_TYPE { return false; }

    // Must not capture a king
    if to_bb & board.pieces[KING as usize] != 0 {
        return false;
    }

    // En passant: validate thoroughly
    //
    // EP requires that `from` is on the EP-capture
    // rank (rank 5 for white, rank 4 for black) AND on a file adjacent to
    // `to`. Without these, a TT-collision move with corrupted from + to +
    // flags (e.g. `a2→d6 FLAG_EN_PASSANT` in a position with ep_square=d6)
    // passes all other checks: `cap_sq` contains the enemy pawn and
    // destination is empty. make_move then teleports our pawn and removes
    // the enemy pawn — same 320 Elo hole class as earlier pseudo-legal bugs.
    if flags == FLAG_EN_PASSANT {
        if pt != PAWN { return false; }
        if to != board.ep_square { return false; }
        let from_rank = from >> 3;
        let required_rank = if us == WHITE { 4 } else { 3 }; // 5th rank = index 4
        if from_rank != required_rank { return false; }
        // `to` must be on the EP-target rank (6th for White, 3rd for Black)
        // and empty. A malformed ep_square can otherwise name a square
        // behind an enemy pawn on the wrong rank, or an occupied one, and
        // make_move would overwrite whatever stands there.
        let target_rank = if us == WHITE { 5 } else { 2 };
        if to >> 3 != target_rank { return false; }
        if board.occupied() & to_bb != 0 { return false; }
        let from_file = from & 7;
        let to_file = to & 7;
        if (from_file as i8 - to_file as i8).abs() != 1 { return false; }
        // Verify capture square has enemy pawn
        let cap_sq = if us == WHITE { to.wrapping_sub(8) } else { to.wrapping_add(8) };
        if cap_sq >= 64 || (1u64 << cap_sq) & board.pieces[PAWN as usize] & board.colors[them as usize] == 0 {
            return false;
        }
        return true;
    }

    // Double push check removed: FLAG_DOUBLE_PUSH=0=FLAG_NONE, detected by distance in make_move

    // Promotion: must be a pawn on the 7th rank (2nd rank for Black)
    if is_promotion(mv) {
        if pt != PAWN { return false; }
        if us == WHITE && (from >> 3) != 6 { return false; }
        if us == BLACK && (from >> 3) != 1 { return false; }
    }
    // Non-promotion pawn moves must not reach back rank (Stockfish pattern)
    if !is_promotion(mv) && pt == PAWN {
        let rank = to >> 3;
        if rank == 0 || rank == 7 { return false; }
    }

    // To square must not have our piece
    if to_bb & board.colors[us as usize] != 0 {
        return false;
    }

    // Geometric validity: verify the piece can reach the destination
    let occ = board.occupied();
    match pt {
        PAWN => {
            // Pawn moves: push, double push, or capture
            let signed_diff = to as i32 - from as i32;
            let diff = signed_diff.unsigned_abs() as i32;
            if diff != 7 && diff != 8 && diff != 9 && diff != 16 {
                return false;
            }
            // Direction check: white pawns move up (positive diff), black down (negative)
            if us == WHITE && signed_diff <= 0 { return false; }
            if us == BLACK && signed_diff >= 0 { return false; }
            // Double push: intermediate square must be empty
            if diff == 16 {
                let mid = ((from as u32 + to as u32) / 2) as u8;
                if occ & (1u64 << mid) != 0 {
                    return false;
                }
                // Must also be from starting rank
                if us == WHITE && (from >> 3) != 1 { return false; }
                if us == BLACK && (from >> 3) != 6 { return false; }
                // Destination must be empty (not a capture)
                if board.piece_type_at(to) != NO_PIECE_TYPE { return false; }
            }
            // Single push: destination must be empty
            if diff == 8
                && board.piece_type_at(to) != NO_PIECE_TYPE { return false; }
            // Capture: destination must have enemy piece and be file-adjacent
            // (EP is handled above with FLAG_EN_PASSANT and returns early)
            if diff == 7 || diff == 9 {
                // File adjacency: prevent wrap from h-file to a-file (or vice versa)
                let from_file = from & 7;
                let to_file = to & 7;
                let file_diff = (from_file as i32 - to_file as i32).unsigned_abs();
                if file_diff != 1 { return false; }
                if board.piece_type_at(to) == NO_PIECE_TYPE {
                    return false;
                }
            }
        }
        KNIGHT => {
            if knight_attacks(from as u32) & to_bb == 0 {
                return false;
            }
        }
        BISHOP => {
            if bishop_attacks(from as u32, occ) & to_bb == 0 {
                return false;
            }
        }
        ROOK => {
            if rook_attacks(from as u32, occ) & to_bb == 0 {
                return false;
            }
        }
        QUEEN => {
            if queen_attacks(from as u32, occ) & to_bb == 0 {
                return false;
            }
        }
        KING => {
            if king_attacks(from as u32) & to_bb == 0 {
                return false;
            }
        }
        _ => return false,
    }

    true
}

/// Lean capture-only picker for non-evasion quiescence search.
/// Avoids MovePicker's continuation/pawn/quiet fields and stages while
/// preserving exact TT-move legality check and MVV + 1.25× captHist ordering.
pub struct QsCapturePicker {
    stage: u8, // 0 = TTMove, 1 = GenerateCaptures, 2 = Captures, 3 = Done
    tt_move: Move,
    history: *const History,
    moves: MoveList,
    scores: [std::mem::MaybeUninit<i32>; 256],
    index: usize,
    checkers: Bitboard,
    pinned: Bitboard,
}

impl QsCapturePicker {
    #[inline(always)]
    pub fn new(
        tt_move: Move,
        history: &History,
        checkers: Bitboard,
        pinned: Bitboard,
    ) -> Self {
        QsCapturePicker {
            stage: 0,
            tt_move,
            history: history as *const History,
            moves: MoveList::new(),
            scores: unsafe { std::mem::MaybeUninit::uninit().assume_init() },
            index: 0,
            checkers,
            pinned,
        }
    }

    #[inline(always)]
    pub fn next(&mut self, board: &Board) -> Move {
        if self.stage == 2 && self.index < self.moves.len {
            return self.pick_best();
        }
        self.next_slow(board)
    }

    #[inline(never)]
    fn next_slow(&mut self, board: &Board) -> Move {
        loop {
            match self.stage {
                0 => {
                    self.stage = 1;
                    if self.tt_move != NO_MOVE
                        && is_pseudo_legal(board, self.tt_move)
                        && board.is_legal(self.tt_move, self.pinned, self.checkers)
                    {
                        return self.tt_move;
                    }
                }
                1 => {
                    self.moves.clear();
                    generate_captures_into(board, &mut self.moves);
                    let generated = self.moves.len;
                    let mut kept = 0usize;
                    let history = unsafe { &*self.history };
                    for i in 0..generated {
                        let m = self.moves.get(i);
                        if m == self.tt_move {
                            continue;
                        }
                        let capt_hist = capt_hist_score_static(board, history, m);
                        let cap_score = mvv_lva(board, m) + capt_hist * 5 / 4 + capture_gain_score(board, history, m);
                        self.moves.set(kept, m);
                        self.scores[kept].write(cap_score);
                        kept += 1;
                    }
                    self.moves.len = kept;
                    self.index = 0;
                    self.stage = 2;
                }
                2 => {
                    if self.index < self.moves.len {
                        return self.pick_best();
                    }
                    self.stage = 3;
                    return NO_MOVE;
                }
                _ => return NO_MOVE,
            }
        }
    }

    #[inline]
    fn pick_best(&mut self) -> Move {
        let mut best_idx = self.index;
        let mut best_score = unsafe { self.scores[self.index].assume_init() };
        for i in (self.index + 1)..self.moves.len {
            let s = unsafe { self.scores[i].assume_init() };
            if s > best_score {
                best_score = s;
                best_idx = i;
            }
        }
        if best_idx != self.index {
            self.moves.swap(self.index, best_idx);
            self.scores.swap(self.index, best_idx);
        }
        let mv = self.moves.get(self.index);
        self.index += 1;
        mv
    }
}

/// Capture-only picker used by ProbCut: TT move first, then captures scored by
/// the shared main-search capture scorer. Never runs in check — the old evasion
/// mode was dead code and was removed (QS in-check uses MovePicker::new_evasion).
pub struct QMovePicker {
    tt_move: Move,
    tt_stage: bool, // true = haven't tried TT move yet
    moves: MoveList,
    /// Scores parallel to `moves`. `[MaybeUninit<i32>; 256]` to skip the
    /// 1KB zero-init per picker (same memset-skip pattern as `MoveList`).
    /// Invariant: generate_and_score writes scores[i] for every i in
    /// [0..moves.len) (every branch of the scoring loop assigns), and
    /// `next` only reads within [idx..moves.len).
    scores: [std::mem::MaybeUninit<i32>; 256],
    idx: usize,
    pinned: Bitboard,
    checkers: Bitboard,
}

impl QMovePicker {
    /// Create the ProbCut capture picker: TT move first, then captures scored
    /// by MVV + captHist.
    ///
    /// Two-step construction: `new` only builds the (empty) struct, and the
    /// caller must then call `generate_and_score` on its own binding. Doing
    /// the generation inside `new` means the ~1.6KB picker is filled through
    /// a pointer and then returned by value, which the compiler lowers to a
    /// full-struct memcpy in negamax; filling it where it lives avoids that.
    #[inline(always)]
    pub fn new(
        board: &Board,
        tt_move: Move,
        // Passed in — the probcut block runs after the node-entry
        // pinned/checkers computation.
        pinned: Bitboard,
        checkers: Bitboard,
    ) -> Self {
        // Captures only. This picker's sole caller is ProbCut, which never
        // runs in check — the old in_check/evasion branch here was dead code
        // (QS in-check uses the full MovePicker::new_evasion, history-scored).
        QMovePicker {
            tt_move: if tt_move != NO_MOVE && is_pseudo_legal(board, tt_move) { tt_move } else { NO_MOVE },
            tt_stage: true,
            moves: MoveList::new(),
            // SAFETY: uninit MaybeUninit array is sound; generate_and_score
            // writes scores[i] for every i < moves.len before any read.
            scores: unsafe { std::mem::MaybeUninit::uninit().assume_init() },
            idx: 0,
            pinned,
            checkers,
        }
    }

    /// Generate the captures straight into the picker's own list and score
    /// them. Must be called exactly once, right after `new`, before `next`.
    #[inline(never)]
    pub fn generate_and_score(&mut self, board: &Board, history: &History) {
        generate_captures_into(board, &mut self.moves);

        // Score moves: MVV-LVA + captHist for captures
        for i in 0..self.moves.len {
            let mv = self.moves.get(i);
            // Skip TT move in scoring (will be tried first)
            if mv == self.tt_move {
                self.scores[i].write(i32::MIN);
                continue;
            }

            let to = move_to(mv);
            let target_pt = board.piece_type_at(to);
            let flags = move_flags(mv);

            if target_pt != NO_PIECE_TYPE || flags == FLAG_EN_PASSANT {
                // Capture: route through the SAME scorer main search uses
                // (MVV-only ×MVV_CAP_MULT + captHist, no LVA term). The old QS
                // fork used `victim*10 - attacker` MVV-LVA, left behind when
                // main search dropped LVA (65dac27); captHist's relative weight
                // was ~1.6× higher here. Unified per Stockfish, which
                // use one capture scorer for both search and QS.
                let mvv = mvv_lva(board, mv);
                let capt_hist = capt_hist_score_static(board, history, mv);
                self.scores[i].write(mvv + capt_hist);
            } else if is_promotion(mv) {
                // Non-capture promotion: kept on its ORIGINAL see_value scale,
                // deliberately. This ranks it ~25x below the main picker's
                // mvv_lva rank for the same move, which looks like forked-
                // scorer drift -- but "fixing" it to the shared scale failed
                // non-regression at -1.8 Elo (#3366, bundled with this
                // deletion). ProbCut trying promotions ahead of captures
                // evidently changes which cutoffs its verification certifies,
                // for the worse. Intentional-by-evidence; do not unify without
                // its own SPRT.
                self.scores[i].write(see_value(promotion_piece_type(mv)));
            } else {
                // Unreachable for generate_captures output; defensive score.
                self.scores[i].write(-1_000_000);
            }
        }
    }

    /// Get next move. Returns NO_MOVE when exhausted.
    pub fn next(&mut self, board: &Board) -> Move {
        // Try TT move first
        if self.tt_stage {
            self.tt_stage = false;
            if self.tt_move != NO_MOVE
                && board.is_legal(self.tt_move, self.pinned, self.checkers) {
                    return self.tt_move;
                }
        }

        while self.idx < self.moves.len {
            // Selection sort: find best remaining
            let mut best_idx = self.idx;
            // SAFETY (both assume_init): generate_and_score wrote scores[i] for
            // every i < moves.len; reads here stay within [idx..moves.len).
            let mut best_score = unsafe { self.scores[self.idx].assume_init() };
            for j in (self.idx + 1)..self.moves.len {
                let s = unsafe { self.scores[j].assume_init() };
                if s > best_score {
                    best_score = s;
                    best_idx = j;
                }
            }
            self.moves.swap(self.idx, best_idx);
            self.scores.swap(self.idx, best_idx);

            let mv = self.moves.get(self.idx);
            self.idx += 1;

            // Skip TT move (already tried)
            if mv == self.tt_move { continue; }

            // Captures-only picker: everything generated is a capture or
            // promotion, so no per-move class filter is needed.

            if board.is_legal(mv, self.pinned, self.checkers) {
                return mv;
            }
        }

        NO_MOVE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::FEAT_4D_HISTORY;
    use std::sync::atomic::Ordering;

    /// Regression test: FEAT_4D_HISTORY toggles which slice of main hist is read.
    ///
    /// When 4D is on, threats at from/to select among 4 tables:
    /// main[from_threatened][to_threatened][from][to].
    /// When 4D is off, main_score/main_entry must always hit [0][0][...],
    /// regardless of the threats bitboard.
    ///
    /// This guards the A/B experiment branch: a future change to the
    /// 4D indexing must not accidentally corrupt the 2D fallback path.
    #[test]
    fn history_4d_flag_routes_correctly() {
        let mut h = History::boxed_zeroed();
        // Give each table slot a distinct value so we can prove which branch ran.
        h.main[0][0][12][28] = 1;
        h.main[0][1][12][28] = 2;
        h.main[1][0][12][28] = 3;
        h.main[1][1][12][28] = 4;

        // Threats bitboard with BOTH from (12) and to (28) set:
        let threats: Threats = (1u64 << 12) | (1u64 << 28);

        let saved = FEAT_4D_HISTORY.load(Ordering::Relaxed);

        // 4D on: lookup must see slot [1][1] = 4.
        FEAT_4D_HISTORY.store(true, Ordering::Relaxed);
        assert_eq!(h.main_score(12, 28, threats), 4,
            "4D on: expected main[1][1][12][28]=4");
        *h.main_entry(12, 28, threats) = 40;
        assert_eq!(h.main[1][1][12][28], 40, "4D on: main_entry wrote to [1][1]");
        h.main[1][1][12][28] = 4; // restore

        // 4D off: lookup must always see slot [0][0] = 1 regardless of threats.
        FEAT_4D_HISTORY.store(false, Ordering::Relaxed);
        assert_eq!(h.main_score(12, 28, threats), 1,
            "4D off: expected main[0][0][12][28]=1");
        assert_eq!(h.main_score(12, 28, 0), 1,
            "4D off: expected main[0][0] with zero threats");
        *h.main_entry(12, 28, threats) = 10;
        assert_eq!(h.main[0][0][12][28], 10, "4D off: main_entry wrote to [0][0]");
        // The other slots must not have been touched by the 2D write path.
        assert_eq!(h.main[1][1][12][28], 4, "4D off: [1][1] unchanged");

        // Restore original flag so other tests are unaffected.
        FEAT_4D_HISTORY.store(saved, Ordering::Relaxed);
    }

    /// Positive fuzzer: every legal move in every position must pass
    /// `is_pseudo_legal`. If this fails, we're rejecting legal moves
    /// that come from TT slots, losing move-ordering
    /// information and potentially missing key moves.
    ///
    /// Also indirectly: tests that `generate_legal_moves` and
    /// `is_pseudo_legal` agree about what flags a move should have.
    #[test]
    fn fuzz_is_pseudo_legal_accepts_all_legal() {
        use crate::board::Board;
        use crate::movegen::generate_legal_moves;

        crate::init();

        const FENS: &[&str] = &[
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            // Promotion-rich
            "4k3/PPPPPPPP/8/8/8/8/pppppppp/4K3 w - - 0 1",
            // EP available
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
            // Castling rights all sides
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            // In check, evasions only
            "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
            // Double check, only king moves legal
            "rnb1kbnr/pppp1ppp/8/4p3/1P5q/P1N5/2PPPPPP/R1BQKBNR w KQkq - 2 4",
        ];

        fn next_u32(state: &mut u32) -> u32 {
            let mut x = *state;
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            *state = x; x
        }

        const PLIES: usize = 40;
        const GAMES: usize = 8;

        for (fen_idx, fen) in FENS.iter().enumerate() {
            for game in 0..GAMES {
                let seed: u32 = 0xBADF00Du32
                    .wrapping_add((fen_idx as u32).wrapping_mul(1_000_003))
                    .wrapping_add((game as u32).wrapping_mul(7919));
                let mut rng = if seed == 0 { 1 } else { seed };

                let mut board = Board::from_fen(fen);
                for ply in 0..PLIES {
                    let legal = generate_legal_moves(&board);
                    if legal.len == 0 { break; }
                    // Check every legal move is accepted.
                    for i in 0..legal.len {
                        let mv = legal.get(i);
                        if !is_pseudo_legal(&board, mv) {
                            panic!(
                                "is_pseudo_legal rejected legal move: fen_idx={} game={} ply={} \
                                 move={} (raw {:#x}) from={} to={} flags={} fen={}",
                                fen_idx, game, ply,
                                crate::types::move_to_uci(mv), mv,
                                crate::types::move_from(mv),
                                crate::types::move_to(mv),
                                crate::types::move_flags(mv),
                                board.to_fen(),
                            );
                        }
                    }
                    // Advance the game with a random legal move.
                    let mv = legal.get((next_u32(&mut rng) as usize) % legal.len);
                    board.make_move(mv);
                }
            }
        }
    }

    /// Negative fuzzer: random corrupted moves should rarely pass
    /// `is_pseudo_legal`, and when they do, they must be in the
    /// pseudo-legal generate_all_moves set. This catches cases where
    /// a crafted (e.g. TT-collision) move with wrong flags could slip
    /// through validation and corrupt the board.
    ///
    /// Strategy: take each legal move, flip various fields (flags,
    /// to-square, from-square) to create a "corrupted" move. Any that
    /// happen to be legitimately pseudo-legal must appear in
    /// generate_all_moves; others must be rejected.
    #[test]
    fn fuzz_is_pseudo_legal_rejects_corrupted() {
        use crate::board::Board;
        use crate::movegen::{generate_all_moves, generate_legal_moves};
        use crate::types::*;

        crate::init();

        const FENS: &[&str] = &[
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            // EP available (d6) — edge case for FLAG_EN_PASSANT validation
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
            // No castling rights — must reject FLAG_CASTLE moves
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        ];

        fn next_u32(state: &mut u32) -> u32 {
            let mut x = *state;
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            *state = x; x
        }

        for (fen_idx, fen) in FENS.iter().enumerate() {
            let board = Board::from_fen(fen);
            let mut seed: u32 = 0xC0FFEEu32.wrapping_add((fen_idx as u32).wrapping_mul(7919));
            let mut rng = if seed == 0 { seed = 1; seed } else { seed };

            // Build the full pseudo-legal set so we can distinguish
            // "wrong flag happens to match another legal move" from
            // "genuinely illegal move incorrectly accepted".
            let pseudo = generate_all_moves(&board);
            let mut pseudo_set: Vec<Move> = (0..pseudo.len).map(|i| pseudo.get(i)).collect();
            pseudo_set.sort();
            pseudo_set.dedup();

            let legal = generate_legal_moves(&board);

            for i in 0..legal.len {
                let mv = legal.get(i);
                let from = move_from(mv);
                let to = move_to(mv);

                // Corruption 1: random flag bit.
                for &new_flags in &[1u8, 2, 3, 4, 5, 6, 7] {
                    let orig_flags = move_flags(mv);
                    if new_flags as u16 == orig_flags { continue; }
                    // Use the underlying encoding: preserve from, to, replace flags.
                    let corrupted = (from as u16) | ((to as u16) << 6) | ((new_flags as u16) << 12);
                    if is_pseudo_legal(&board, corrupted) {
                        // Must appear in the pseudo-legal set.
                        if !pseudo_set.contains(&corrupted) {
                            panic!(
                                "is_pseudo_legal accepted corrupted move: fen_idx={} \n\
                                 orig={} (flags={}) corrupted={:#x} (flags={}) \n\
                                 not in generate_all_moves\nfen={}",
                                fen_idx, crate::types::move_to_uci(mv), orig_flags,
                                corrupted, new_flags, board.to_fen(),
                            );
                        }
                    }
                }

                // Corruption 2: random to-square.
                let random_to = (next_u32(&mut rng) % 64) as u8;
                if random_to != to {
                    let corrupted = (from as u16) | ((random_to as u16) << 6); // FLAG_NONE
                    if is_pseudo_legal(&board, corrupted) && !pseudo_set.contains(&corrupted) {
                        panic!(
                            "is_pseudo_legal accepted corrupted move (to-swap): \n\
                             fen_idx={} orig={} new_to={} corrupted={:#x}\nfen={}",
                            fen_idx, crate::types::move_to_uci(mv), random_to,
                            corrupted, board.to_fen(),
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod pseudo_legal_fuzz {
    use super::*;
    use crate::board::Board;
    use crate::movegen::{generate_captures, generate_legal_moves, generate_quiets};

    /// Differential fuzz: is_pseudo_legal(m) must agree EXACTLY with
    /// membership in the generated pseudo-legal set (captures + quiets),
    /// for every one of the 64*64*7 encodable moves, across random-playout
    /// positions. The two failure directions are both real bugs:
    ///   is_pl=true, not generated  -> TT-collision hole (corrupt move could
    ///                                 reach make_move — the 320-Elo class)
    ///   generated, is_pl=false     -> engine rejects its own legit TT move
    ///                                 (ordering loss, IIR misfire)
    /// Deterministic (fixed-seed xorshift); ~1.4k positions, ~40M probes.
    #[test]
    fn fuzz_pseudo_legal_differential() {
        crate::init();
        let mut st: u64 = 0x9E3779B97F4A7C15;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let flags_all: [u16; 7] = [0, FLAG_EN_PASSANT, FLAG_CASTLE,
            FLAG_PROMOTE_N, FLAG_PROMOTE_B, FLAG_PROMOTE_R, FLAG_PROMOTE_Q];
        let (mut positions, mut probes): (u64, u64) = (0, 0);
        for _game in 0..100 {
            let mut board = Board::startpos();
            for ply in 0..120 {
                let legal = generate_legal_moves(&board);
                if legal.len == 0 || board.halfmove >= 100 {
                    break;
                }
                let mv = legal.get((rnd() as usize) % legal.len);
                board.make_move(mv);
                if ply % 3 != 0 {
                    continue;
                }
                positions += 1;
                let mut set = std::collections::HashSet::new();
                let caps = generate_captures(&board);
                for i in 0..caps.len {
                    set.insert(caps.get(i));
                }
                let quiets = generate_quiets(&board);
                for i in 0..quiets.len {
                    set.insert(quiets.get(i));
                }
                for from in 0..64u8 {
                    for to in 0..64u8 {
                        if from == to {
                            continue;
                        }
                        for &fl in flags_all.iter() {
                            let m = crate::types::make_move(from, to, fl);
                            let a = is_pseudo_legal(&board, m);
                            let b = set.contains(&m);
                            probes += 1;
                            if a != b {
                                panic!(
                                    "PSEUDO-LEGAL MISMATCH fen='{}' mv={} flags={} is_pseudo_legal={} generated={}",
                                    board.to_fen(), move_to_uci(m), fl, a, b
                                );
                            }
                        }
                    }
                }
            }
        }
        eprintln!("pseudo-legal differential clean: {} positions, {} probes", positions, probes);
    }
}

#[cfg(test)]
mod pseudo_legal_fuzz_debug {
    use crate::board::Board;
    use crate::movegen::generate_legal_moves;
    use crate::types::*;

    #[test]
    fn debug_playout_invariant() {
        crate::init();
        let mut st: u64 = 0x9E3779B97F4A7C15;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        for game in 0..40 {
            let mut board = Board::startpos();
            let mut hist: Vec<String> = Vec::new();
            for _ply in 0..120 {
                let legal = generate_legal_moves(&board);
                if legal.len == 0 || board.halfmove >= 100 {
                    break;
                }
                let mv = legal.get((rnd() as usize) % legal.len);
                let fen_before = board.to_fen();
                let ok = board.make_move(mv);
                hist.push(move_to_uci(mv));
                assert!(ok, "make_move rejected a LEGAL move {} at '{}' (game {})",
                    move_to_uci(mv), fen_before, game);
                // Invariant: the side that just moved must not have left its
                // own king capturable (enemy king attacked while WE are to move).
                let them = flip_color(board.side_to_move); // the side that just moved
                let their_king = board.king_sq(them);
                let occ = board.occupied();
                if board.attackers_to(their_king as u32, occ)
                    & board.colors[board.side_to_move as usize] != 0
                {
                    panic!(
                        "ILLEGAL STATE game {} after {} (from '{}'):\n  now '{}'\n  moves: {}",
                        game, move_to_uci(mv), fen_before, board.to_fen(), hist.join(" ")
                    );
                }
            }
        }
        eprintln!("playout invariant clean");
    }
}

#[cfg(test)]
mod attackers_probe {
    use crate::board::Board;
    use crate::types::*;

    #[test]
    fn probe_pawn_attack_on_rank8() {
        crate::init();
        // White pawn d7, black king e8: e8 MUST be attacked by white.
        let b = Board::from_fen("rnbqkbnr/3P4/P5p1/1P3pP1/4pP1p/2p1P2P/8/RbBQKBNR w KQkq - 0 20");
        let occ = b.occupied();
        let atk = b.attackers_to(60, occ); // e8 = 60
        eprintln!("attackers_to(e8) = {:#018x}, white mask = {:#018x}", atk, b.colors[WHITE as usize]);
        eprintln!("white attackers of e8: {:#018x}", atk & b.colors[WHITE as usize]);
        assert!(atk & b.colors[WHITE as usize] & (1u64 << 51) != 0,
            "d7 white pawn (sq 51) must attack e8");
    }
}

/// Continuation-history read/write SYMMETRY guardrail.
///
/// Every cont-hist read and write picks its sub-table from
/// `moved_piece_stack[ply - off]`, bound-checked against `CONT_PLANES`. If the
/// plane count is ever changed (e.g. adding an in-check or capture dimension)
/// and a bound check is left at the old literal, writes into the new planes are
/// SILENTLY DROPPED — no panic, no test failure, just missing history. These
/// tests make that loud.
#[cfg(test)]
mod cont_hist_symmetry_tests {
    use super::*;
    use crate::board::Board;

    fn init() { crate::init(); }

    /// The declared plane count and the actual array extent must agree.
    #[test]
    fn cont_planes_matches_array_extent() {
        let c = ContHist::shared_zeroed();
        assert_eq!(c.t.len(), CONT_PLANES,
            "CONT_PLANES ({}) disagrees with the continuation table's first dimension ({})",
            CONT_PLANES, c.t.len());
    }

    /// EVERY valid plane must survive the round trip: a value written at
    /// cont_hist[plane][to] must be reachable through the sub-table pointer the
    /// MovePicker derives for that same (plane, to). A bound guard left at a
    /// stale literal shows up here as a None sub-table on the high planes.
    #[test]
    fn every_plane_round_trips_through_movepicker() {
        init();
        let board = Board::from_fen("r1bqkb1r/pp3ppp/2n1pn2/2pp4/3P4/2P1PN2/PP1N1PPP/R1BQK2R w KQkq - 0 6");
        let ply = 7usize;
        for plane in 0..CONT_PLANES {
            for &prior_to in &[0usize, 27, 63] {
                let h = History::boxed_zeroed();
                let c = ContHist::shared_zeroed();
                // Sentinel unique per (plane, prior_to) so a mis-derived pointer
                // reads the wrong number rather than coincidentally matching.
                let sentinel = (plane as i16) * 100 + prior_to as i16 + 1;
                c.t[plane][prior_to][3][17].store(sentinel, std::sync::atomic::Ordering::Relaxed);

                let mut ps = [crate::search::PlyState::EMPTY; 64];
                ps[ply - 1].moved_piece = plane as u8;
                ps[ply - 1].moved_to = prior_to as u8;

                let mp = MovePicker::new(
                    &board, NO_MOVE, ply, 0, 0, &h, &c, NO_MOVE, None,
                    Default::default(), &ps,
                );

                let sub = mp.resolve_cont_hist_subs()[0].unwrap_or_else(|| panic!(
                    "plane {plane} (prior_to {prior_to}) produced NO cont-hist sub-table — \
                     a bound guard is still using a stale literal instead of CONT_PLANES"));
                let got = unsafe { (*sub)[3][17].load(std::sync::atomic::Ordering::Relaxed) };
                assert_eq!(got, sentinel,
                    "plane {plane} (prior_to {prior_to}) round-tripped to the WRONG slot");
            }
        }
    }

    /// The null-move sentinel (NO_PIECE) must never select a plane — otherwise a
    /// null move would share a plane with real moves.
    #[test]
    fn null_sentinel_selects_no_plane() {
        init();
        let board = Board::from_fen("r1bqkb1r/pp3ppp/2n1pn2/2pp4/3P4/2P1PN2/PP1N1PPP/R1BQK2R w KQkq - 0 6");
        let h = History::boxed_zeroed();
        let c = ContHist::shared_zeroed();
        let ps = [crate::search::PlyState::EMPTY; 64];
        let mp = MovePicker::new(
            &board, NO_MOVE, 7, 0, 0, &h, &c, NO_MOVE, None,
            Default::default(), &ps,
        );
        assert!(mp.resolve_cont_hist_subs()[0].is_none(), "null sentinel must not select a plane");
    }
}

#[cfg(test)]
mod quiet_check_bonus_tests {
    use super::*;
    use crate::board::Board;

    /// Score every quiet of `fen` with zeroed history. The positions below
    /// give the defender a bare king, so no offense/fork/escape term fires
    /// and a quiet's score is exactly the quiet-check bonus or zero.
    fn quiet_scores(fen: &str) -> Vec<(Move, i32)> {
        crate::init();
        let board = Board::from_fen(fen);
        let h = History::boxed_zeroed();
        let c = ContHist::shared_zeroed();
        let ps = [crate::search::PlyState::EMPTY; 64];
        let mut mp = MovePicker::new(
            &board, NO_MOVE, 0, board.checkers(), board.pinned(), &h, &c, NO_MOVE, None,
            Default::default(), &ps,
        );
        let mut pins = SeePins::empty();
        mp.generate_and_score_quiets(&board, &mut pins);
        (0..mp.moves.len)
            .map(|i| (mp.moves.get(i), unsafe { mp.scores[i].assume_init() }))
            .collect()
    }

    fn bonus() -> i32 {
        crate::search::QUIET_CHECK_BONUS.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Every knight move off a2 uncovers Ra1 on the a8 king: discovered
    /// checks, none of them direct, so all must take the quiet-check bonus.
    /// King moves give no check and must not.
    #[test]
    fn discovered_check_gets_quiet_check_bonus() {
        let scores = quiet_scores("k7/8/8/8/8/8/N7/R3K3 w - - 0 1");
        let mut knight_moves = 0;
        for &(m, s) in &scores {
            match move_from(m) {
                8 => {
                    knight_moves += 1;
                    assert_eq!(s, bonus(), "discovered check {} missed the bonus", move_to_uci(m));
                }
                4 => assert_eq!(s, 0, "non-checking king move {} got a bonus", move_to_uci(m)),
                _ => {}
            }
        }
        assert_eq!(knight_moves, 3);
    }

    /// O-O lands the rook on f1, checking the f8 king down the open file.
    #[test]
    fn castling_check_gets_quiet_check_bonus() {
        let scores = quiet_scores("5k2/8/8/8/8/8/8/4K2R w K - 0 1");
        let castle = scores
            .iter()
            .find(|&&(m, _)| move_flags(m) == FLAG_CASTLE)
            .expect("O-O must be generated");
        assert_eq!(castle.1, bonus(), "castling check missed the bonus");
        // A plain king step gives no check.
        let kd1 = scores.iter().find(|&&(m, _)| move_from(m) == 4 && move_to(m) == 3).unwrap();
        assert_eq!(kd1.1, 0);
    }

    /// The threat lift as the scorer prices it, from the live tunables.
    fn threat_lift(target_pt: u8, mover_pt: u8) -> i32 {
        use std::sync::atomic::Ordering::Relaxed;
        let base = bonus() * crate::search::OFFENSE_SCALE_PCT.load(Relaxed) / 100;
        let w = crate::search::OFFENSE_MOVER_W_PCT.load(Relaxed);
        let (t, m) = (see_value(target_pt), see_value(mover_pt));
        base * t / (t + m * w / 100)
    }

    fn score_of(scores: &[(Move, i32)], from: u8, to: u8) -> i32 {
        scores
            .iter()
            .find(|&&(m, _)| move_from(m) == from && move_to(m) == to)
            .unwrap_or_else(|| panic!("move {}{} not generated", from, to))
            .1
    }

    /// Ng1-f3 and Ng1-e2 both hit the d4 rook (no checks, no pawns, one
    /// target, so no fork): each scores exactly the threat lift. Ng1-h3
    /// attacks nothing and scores zero.
    #[test]
    fn threat_lift_prices_target_against_mover() {
        let scores = quiet_scores("k7/8/8/8/3r4/8/8/6NK w - - 0 1");
        let lift = threat_lift(ROOK, KNIGHT);
        assert!(lift > 0);
        assert_eq!(score_of(&scores, 6, 21), lift, "Ng1-f3");
        assert_eq!(score_of(&scores, 6, 12), lift, "Ng1-e2");
        assert_eq!(score_of(&scores, 6, 23), 0, "Ng1-h3");
    }

    /// The lift is continuous in the material at stake: a pawn hitting a
    /// knight outranks a knight hitting a rook, which outranks a queen
    /// hitting a knight, and at default tunables none outranks a quiet check.
    #[test]
    fn threat_lift_orders_by_target_share() {
        let scores = quiet_scores("8/7k/8/2n5/8/1P6/8/Q6K w - - 0 1");
        let pawn_on_knight = score_of(&scores, 17, 25); // b3-b4 hits c5
        let queen_on_knight = score_of(&scores, 0, 16); // Qa1-a3 hits c5
        assert_eq!(pawn_on_knight, threat_lift(KNIGHT, PAWN));
        assert_eq!(queen_on_knight, threat_lift(KNIGHT, QUEEN));
        let knight_on_rook = threat_lift(ROOK, KNIGHT);
        assert!(pawn_on_knight > knight_on_rook && knight_on_rook > queen_on_knight);
        assert!(pawn_on_knight < bonus(), "a threat outranked a quiet check");
    }
}

#[cfg(test)]
mod ep_pseudo_legal_tests {
    use super::*;
    use crate::board::Board;

    /// A TT-collision EP move must not pass when the EP square on the board
    /// is malformed: `to` has to be on the EP-target rank (6th for White,
    /// 3rd for Black) and empty. The ep_square is set by hand here so the
    /// check is exercised independently of FEN-parse normalisation.
    #[test]
    fn ep_requires_target_rank_and_empty_target() {
        crate::init();
        // Wrong rank: EP target b7 with a black pawn on b6 behind it.
        let mut b = Board::from_fen("4k3/8/1p6/P7/8/8/8/4K3 w - - 0 1");
        b.ep_square = 49; // b7
        let a5b7 = make_move(32, 49, FLAG_EN_PASSANT);
        assert!(!is_pseudo_legal(&b, a5b7), "EP onto the 7th rank accepted");

        // Black-side mirror: EP target b2, white pawn on b3.
        let mut b = Board::from_fen("4k3/8/8/8/p7/1P6/8/4K3 b - - 0 1");
        b.ep_square = 9; // b2
        let a4b2 = make_move(24, 9, FLAG_EN_PASSANT);
        assert!(!is_pseudo_legal(&b, a4b2), "EP onto the 2nd rank accepted");

        // Occupied target: b6 holds a knight, b5 the pawn to be taken.
        let mut b = Board::from_fen("4k3/8/1n6/Pp6/8/8/8/4K3 w - - 0 1");
        b.ep_square = 41; // b6
        let a5b6 = make_move(32, 41, FLAG_EN_PASSANT);
        assert!(!is_pseudo_legal(&b, a5b6), "EP onto an occupied square accepted");

        // Control: the well-formed EP is still accepted.
        let b = Board::from_fen("4k3/8/8/Pp6/8/8/8/4K3 w - b6 0 1");
        assert!(is_pseudo_legal(&b, a5b6), "well-formed EP rejected");
    }
}

#[cfg(test)]
mod eval_gain_tests {
    use super::*;

    #[test]
    fn eval_gain_is_relative_to_the_mean_and_bounded() {
        let mut h = History::boxed_zeroed();
        // Two moves, one 100 cp better than the other: the mean settles halfway
        // and the entries on either side of it.
        for _ in 0..20_000 {
            h.update_eval_gain(1, 10, 40);
            h.update_eval_gain(2, 20, -60);
        }
        assert!(((h.eval_gain_mean >> 10) + 10).abs() <= 1);
        assert!((h.eval_gain[1][10] as i32 - 50 * 16).abs() <= 32);
        assert!((h.eval_gain[2][20] as i32 + 50 * 16).abs() <= 32);

        // Extreme swings stay inside i16 whichever way the mean leans.
        for _ in 0..20_000 { h.update_eval_gain(3, 30, -30_000); }
        let mut peak = 0;
        for _ in 0..100 {
            h.update_eval_gain(3, 30, 30_000);
            assert!(h.eval_gain[3][30] >= 0);
            peak = peak.max(h.eval_gain[3][30] as i32);
        }
        assert!((12_000..=12_800).contains(&peak), "peak {peak}");

        h.clear();
        assert_eq!((h.eval_gain[3][30], h.eval_gain_mean), (0, 0));
    }
}
