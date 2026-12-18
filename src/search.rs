//! Negamax alpha-beta search with iterative deepening, PVS, aspiration windows, and Lazy SMP.
//! Features: NMP, RFP, LMR, LMP, futility, SEE pruning,
//! singular extensions, cuckoo cycle detection, correction history.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use crate::bitboard::*;
use crate::board::Board;
use crate::eval::{evaluate_nnue, see_value};
use crate::nnue::DirtyPiece;
use crate::movegen::generate_legal_moves;
use crate::movepicker::*;
use crate::see::see_ge;
use crate::tt::*;
use crate::types::*;

/// Maximum ply depth supported by per-SearchInfo arrays.
///
/// Public because MovePicker and History share the cap for fixed-size
/// ply-indexed arrays (pv_table, moved_piece_stack, etc.).
///
/// The iterative-deepening cap is `MAX_PLY / 2` (see `effective_max`), so
/// this value is twice the deepest nominal depth; the other half is headroom
/// for extensions and QS running ahead of nominal depth.
///
/// Raising this is not free: `pv_table` is O(MAX_PLY²) and sits on the hot
/// pv-copy path, so an increase can spill L1 and cost more than the extra
/// depth is worth — an earlier bump did exactly that, for about -13 Elo at
/// STC. That was measured when `Move` was 4 bytes; at `u16` the footprint is
/// half, so the pressure is materially lower now.
///
/// UPPER BOUND — do not exceed 199. `MATE_IN_MAX_PLY = MATE_SCORE - MAX_PLY`
/// (tt.rs) must stay strictly above `TB_WIN = 28800`, or tablebase scores are
/// misclassified as mates by `is_mate_score`. At 160 the mate band starts at
/// 28840, clearing TB by 40cp; at 256 it would be 28744 and the whole TB band
/// would read as mate. A unit test in tt.rs asserts this invariant.
pub const MAX_PLY: usize = 160;

/// Maximum ROOT depth for iterative deepening.
///
/// This was `MAX_PLY / 2`, a stack-safety margin left so that extensions below
/// the root could not push `ply` past the MAX_PLY-sized stacks. That margin is
/// redundant: `negamax` hard-guards `ply_u >= MAX_PLY` and returns a static
/// eval, so a deep root cannot overrun anything — an over-extended line simply
/// stops getting searched, exactly as it does today.
///
/// The halving cost us the entire deep-endgame tail. In the 2026-08 CCRL corpus
/// every one of the 78 moves that hit the ceiling was an endgame (median 6
/// pieces), and Coda returned in a median 3s where a position one ply shallower
/// took 11-13s — it had run out of DEPTH, not time, while peers in the same
/// event reported up to 256.
///
/// 3/4 keeps 40 plies of extension headroom instead of 80. It cannot change any
/// search that does not reach depth 80, so bench is unaffected.
pub const ROOT_DEPTH_MAX: i32 = (MAX_PLY as i32) * 3 / 4;
const INFINITY: i32 = 30000;

// Pawn history table size
const PAWN_HIST_SIZE: usize = 512;
const ROOT_MOVE_BUCKETS: usize = 5;
const ROOT_MOVE_TABLE_SIZE: usize = 64 * 64 * ROOT_MOVE_BUCKETS;

// ============================================================================
// Tunable search parameters (exposed as UCI options for SPSA tuning)
// ============================================================================
use std::sync::atomic::AtomicI32;

/// Declare a tunable search parameter with default, min, max, c_end.
/// Single source of truth — used for both the static AtomicI32 and the
/// UCI/SPSA parameter list. c_end is the SPSA end-of-tune perturbation;
/// target >= 1.5 for narrow-range int params (so int boundaries can be
/// crossed) or ~5% of range for wider params.
macro_rules! tunables {
    ( $( ($name:ident, $default:expr, $min:expr, $max:expr, $c_end:expr, $core:expr) ),* $(,)? ) => {
        // Declare each as a pub static AtomicI32
        $( pub static $name: AtomicI32 = AtomicI32::new($default); )*

        /// List of all tunable parameters for UCI/SPSA.
        /// Tuple: (name, &atomic, default, min, max, c_end, is_core).
        ///
        /// `is_core` marks the curated subset that's worth tuning in routine
        /// retunes. Non-core tunables are kept in the source (still loadable
        /// via UCI for full-sweep tunes) but excluded from --core SPSA runs
        /// to improve per-parameter SNR on the meaningful axes.
        pub fn tunable_params() -> Vec<(&'static str, &'static AtomicI32, i32, i32, i32, f32, bool)> {
            vec![
                $( (stringify!($name), &$name, $default, $min, $max, $c_end, $core), )*
            ]
        }
    };
}

tunables!(
    // THIS MACRO IS THE AUTHORITATIVE LIST of search tunables — their defaults,
    // ranges, SPSA c_end, and --core membership. Nothing else should restate
    // them; `coda tune-spec` emits the live values on demand, which is why a
    // checked-in SPSA spec is guaranteed to be the stale one.
    //
    // The DEFAULTS ARE SPSA OUTPUT and move on every applied tune. Comments
    // here should therefore describe what a parameter DOES and what constrains
    // it — mechanism, interactions, and any range that is deliberately narrow —
    // NOT the sequence of adjustments that produced today's number. A comment
    // recording one tune's movers is stale by the next tune and will be read as
    // current intent.
    //
    // RANGES ARE PART OF THE DESIGN. A floor or ceiling that a parameter pins
    // against is suppressing gradient, not expressing an optimum; several here
    // run to 0 specifically so SPSA can disable a dead term. Where a bound
    // instead exists to STOP SPSA (play-quality guards), the comment says so.
    //
    // `_10X` PARAMETERS ARE FIXED-POINT, consumed via `tp10` = (v+5)/10, which
    // ROUNDS rather than truncates. Whole raw bands therefore collapse to one
    // effective value, so such a parameter can post a large SPSA percentage
    // while changing nothing at all. Check the bucket before acting on a mover.
    (NMP_BASE_R_10X, 60, 20, 80, 15.0, true),
    (NMP_DEPTH_DIV_10X, 36, 10, 200, 15.0, true),
    (NMP_EVAL_DIV, 51, 50, 400, 17.5, true),
    (NMP_EVAL_MAX_10X, 35, 10, 60, 5.0, false),
    // Depth at/above which an NMP cutoff must be re-searched to verify it.
    // Must stay ABOVE the min-depth gate: if it sits below, every NMP cutoff
    // pays a verification re-search and NMP never gets a cheap cutoff. Below
    // this depth the cutoff is taken unverified; above it the re-search acts
    // as the zugzwang guard.
    (RFP_DEPTH, 18, 2, 20, 2.0, true),
    (RFP_MARGIN_IMP, 27, 0, 150, 6.0, true),
    (RFP_MARGIN_NOIMP, 38, 0, 200, 7.5, true),
    // Root-depth-aware RFP relaxation (single-set, self-adapts STC<->LTC):
    // demand MORE static-eval confidence to RFP-cut as the OVERALL search
    // depth grows past RFP_ROOT_THRESH (diminishing-returns of depth — the
    // marginal ply is cheap at LTC so deep pruning trades blindness for
    // worthless depth); relaxes deep RFP at LTC. SPSA tunes both.
    //
    // NOT STC-neutral — same correction as the LMR_ROOT_* block below. Gated on
    // root_depth, not on TC. Warm-TT measurement at 250ms/move: root_depth > 18
    // on 39% of moves overall — 0% in the opening but 92% through the late
    // middlegame. Cold-TT probes understate this badly.
    (RFP_ROOT_THRESH, 18, 6, 30, 1.5, true),
    (RFP_ROOT_COEF, 18, 0, 150, 7.5, false),
    // Additional depth-local RFP relaxation: current main already scales RFP
    // by overall root depth; this term raises the margin for high remaining
    // depth regardless of TC. Consensus engines either cap RFP around d9-11
    // or use a quadratic/deepening margin so static eval does not keep
    // cheaply pruning d12+ nodes.
    (RFP_DEEP_KNEE_10X, 40, 40, 170, 20.0, true),
    (RFP_DEEP_LINEAR, 55, 0, 200, 10.0, true),
    // RFP return blend, in percent. 0 returns `static_eval - margin` (the
    // long-standing return); 100 returns the midpoint of static eval and beta.
    // Values in between interpolate linearly between those two returns.
    //
    // Seed 100 is Coda's own rule for the same situation one ply lower: when
    // qsearch's stand-pat (also a bare static eval) clears beta, it returns
    // `(best + beta) / 2`. RFP's cut is the main-search version of "the static
    // eval alone is already above beta", so the seed applies that rule. The
    // two returns differ in shape: `eval - margin` returns exactly beta at the
    // prune threshold and grows one-for-one with the surplus, whereas the
    // midpoint returns half the surplus. Near-threshold cuts therefore return
    // a little more and large-surplus cuts a lot less. The range goes to 0 so
    // that SPSA can switch the blend back off. SPSA #4831 (4k iterations)
    // moved it from 100 to 97.
    (RFP_RET_BLEND_PCT, 90, 0, 100, 10.0, true),
    // Razoring: drop straight to qsearch when static eval is far enough below
    // alpha that a full search is unlikely to recover it. Margin scales with
    // depth, gated to shallow depths only.
    (RAZOR_MULT, 300, 100, 500, 20.0, false),
    (RAZOR_DEPTH_10X, 35, 10, 80, 5.0, true),
    // Razoring is disabled once |alpha| exceeds this, so it only fires in
    // positions that are still in the balance. The MAX IS DELIBERATELY FAR
    // BELOW TB_WIN (28800): the tablebase floor/ceiling can only be set when
    // |alpha| is up at TB range, so keeping this bound low is what makes
    // razoring and a proven TB result mutually exclusive, and therefore what
    // lets razoring skip the TB guard that RFP needs. Do not raise the max
    // into TB range without re-deriving that argument.
    (RAZOR_ALPHA_MAX, 1968, 500, 8000, 150.0, false),
    // Weak-winning-confirmation guard: when alpha already represents an
    // advantage this large, decline a razor cut whose qsearch result only
    // grazes alpha by less than the margin below, and search it instead.
    (RAZOR_WEAK_ALPHA, 197, 0, 1000, 20.0, false),
    (RAZOR_WEAK_MARGIN, 33, 0, 150, 5.0, false),
    // Futility margin: base + per-depth, compared against alpha at the
    // frontier. History adjusts the effective lmr_depth used here, so these
    // interact with the LMR history terms — retune the pair together.
    (FUT_BASE, 88, 0, 200, 9.0, true),
    (FUT_PER_DEPTH, 96, 40, 250, 10.5, true),
    // Strong-history exemption for quiet futility: a quiet whose main history
    // exceeds this is never futility-pruned. It was the hardcoded literal 12000
    // sitting inside the gate at search.rs while every other term around it was
    // SPSA-tunable -- so SPSA has been optimising a formula with one frozen
    // input. Exposing it costs nothing and is behaviour-identical at 12000.
    (FUT_HIST_EXEMPT, 12072, 2000, 16384, 900.0, true),
    // Non-core: near-inert in warm-TT games (dead-knob audit 2026-09-24).
    // One SPSA step either way changes under 0.04% of futility prunes, so
    // in core SPSA it would only add gradient noise. Kept at its value.
    (FUT_LMR_DEPTH, 15, 6, 24, 2.0, false),
    // Move-count term: later quiets get a tighter futility margin. Default
    // FUT_PER_DEPTH / 8 — one depth-ply of margin per eight moves; capped at
    // the depth term so the margin never drops below FUT_BASE. Futility is
    // evaluated per move across the quiet tail; LMP still bulk-skips.
    (FUT_MC_PER_MOVE, 13, 0, 40, 2.0, true),
    (SEE_QUIET_MULT, 18, 5, 80, 3.75, true),
    // Endgame endpoint of SEE_QUIET_MULT (which is the middlegame endpoint),
    // blended on `phase_material` between PHASE_MAT_LO and PHASE_MAT_HI. Same
    // range and c_end as SEE_QUIET_MULT. Value 14 is from an SPSA run on an
    // endgame-only book (#4876; two UHO control tunes held the middlegame
    // value at ~18). Non-core.
    (SEE_QUIET_MULT_END, 14, 5, 80, 3.75, false),
    // Phase-blend ramp on `phase_material` (full board = 7974), shared by the
    // LMP_BASE and SEE_QUIET_MULT endgame endpoints. At or below LO the
    // endgame endpoint applies, at or above HI the middlegame one.
    // HI <= LO degrades to a binary step at LO.
    //
    // Default: a binary step at 2600, just above 2128, the median non-pawn
    // material of the endgame book the endpoints were tuned on (p10 = 1688,
    // median = p90 = 2128); roughly a rook and a minor each. Three shapes were
    // SPRT'd on UHO with the same endpoints: this step won (#4890 +1.6), a
    // ramp 2128..4500 was flat (#4891) and a ramp from the full board lost
    // (#4892) -- the endgame values only pay in endgame material. Non-core.
    (PHASE_MAT_HI, 2609, 0, 7974, 400.0, false),
    (PHASE_MAT_LO, 2640, 0, 7974, 400.0, false),
    // Low-increment TM multiplier ceiling. The factor product
    // (stability×fail-low×forced×subtree×score-trend, up to ~13.8×) is only
    // clamped for no_inc; at increments that are SMALL RELATIVE TO THE CLOCK
    // it ran uncapped, so a complex middlegame drew deep on a RUN of moves the
    // increment can't refill -> clock drained by early middlegame -> flag
    // (seen at rapid 10+1 = 600s+1s). The discriminator is increment relative
    // to the per-move budget: inc_cover = inc / (timeLeft/mtg). Cap by an
    // inc_cover-scaled ceiling: cmin at inc_cover->0 (starved), rising to cmax
    // (≈ uncapped) at inc_cover >= TM_INC_COVER_REF/100.
    //   inc_cover ≈ 0.04 at 600+1 (capped);  0.24 at 10+0.1
    //   and 0.4 at 600+10 (both ~uncapped) — so short, long and big-inc TCs
    //   are untouched, and only true low-inc-vs-clock (rapid) is throttled.
    // NB: keying this on ABSOLUTE increment rather than inc_cover does not work
    // — an inc/12000 form gave a 1.6x cap at inc=100ms, crushing short TCs for
    // about -24 Elo. _10X ceilings are /10.
    //
    // WHY THE WHOLE TM_* BLOCK IS NON-CORE: not because TM is invisible at STC
    // — it is one of the highest-leverage levers in BOTH directions, and a bad
    // TM form has cost ~24 Elo. It is excluded from the routine --core sweep
    // precisely because it is that high-leverage and deployment-critical: TM
    // wants deliberate, TC-matched, cross-engine and ponder-validated tuning,
    // not incidental perturbation by a broad STC sweep where a noisy movement
    // regresses real games. Still UCI-loadable for deliberate TM tunes.
    (TM_INC_COVER_REF, 20, 5, 60, 4.0, false),
    (TM_MULT_CEIL_MIN_10X, 15, 10, 40, 2.0, false),
    (TM_MULT_CEIL_MAX_10X, 130, 40, 140, 8.0, false),
    // Cross-thread best-move-instability TM factor (a common cross-engine
    // idea). factor = BASE/1000 + MULT/1000 * (Σ per-thread bmc)/n_threads,
    // applied to the soft budget only at Threads>1. Wants a focused TM-cluster
    // retune-on-branch, since Coda's TM uses its own opt/hard/max +
    // factor-product shape and these defaults have not yet been derived from
    // our own measurements. Fixed-point /1000 for the sub-integer precision
    // these multiplicative constants need.
    // BASE defaults to 1000 (=1.0), i.e. neutral. A >1.0 base would add a
    // blanket time bonus to EVERY position, settled or not, on top of Coda's
    // already-calibrated factor product — that contaminates the raw test. At
    // 1.0 the factor only scales UP on genuine cross-thread churn; a retune
    // can lift BASE if our own data says it should.
    (TM_BMC_INSTAB_BASE, 1000, 900, 1500, 25.0, false),
    (TM_BMC_INSTAB_MULT, 2315, 500, 4000, 100.0, false),
    // Subtree factor = (BASE/100 - best_move_node_fraction) * 1.4, floor 0.55
    // (the floor cannot bind at the 1.62 default — frac would need to exceed
    // 1.23).
    //
    // DO NOT TUNE THIS IN SELF-PLAY. The factor inflates ~66% of moves and
    // looks over-generous, but re-centring it measured EVEN in self-play while
    // costing ~48 Elo against stronger opponents. "Our best move dominated our
    // own search" is a poor confidence proxy against a stronger engine, so the
    // upward bias is deliberate insurance — and self-play cannot see the cost.
    // Cross-engine RR only.
    (TM_SUBTREE_BASE_100, 162, 100, 180, 4.0, false),
    // Low-inc absolute single-move ceiling — the companion to the inc_cover
    // multiplier cap above.
    // inc_cover caps the factor MULTIPLIER, so adjusted_soft stays
    // ~11% of clock — but a single deep iteration that starts just under
    // adjusted_soft runs uninterrupted (the soft check only fires BETWEEN
    // iterations) until the mid-iteration hard check stops it at hard = 46%
    // of clock. At low-inc-ratio TCs (600+1, inc/base ~0.0017) the engine
    // reaches deep enough for one iteration to span soft->hard, so a single
    // move eats 46% of the clock — repeatedly, geometric-draining it. This
    // lost several live games before it was fixed.
    // Fix: lower the hard/max ceiling directly when the increment is small,
    // keyed on the (constant) increment so it never flips mid-game:
    //   inc_ceiling = inc * TM_INC_HARD_MULT + TM_INC_HARD_FLOOR_MS
    // MULT=30, FLOOR=10s leaves standard OB TCs (10+0.1/40+0.4/60+0.6) and
    // rich TCs (600+10) essentially untouched (the 46%/60% windows still
    // bind), while capping 600+1 at 40s (was 276s) and 60+0.1 at 13s.
    (TM_INC_HARD_MULT, 30, 0, 120, 4.0, false),
    (TM_INC_HARD_FLOOR_MS, 10000, 0, 60000, 1000.0, false),
    // Moves-left estimate for increment sudden-death pacing (see
    // `moves_left_estimate`): moves_left = max(FLOOR, START - SLOPE/100 * fm),
    // fitted to the median number of moves still to come in Coda's own
    // increment lichess games (both bots, June-October 2026; 16,102 games).
    // Median remaining at fullmove 10/20/30/40/60/80: 46/37/29/25/23/19 ->
    // START 55, SLOPE 0.8, FLOOR 24. Past move ~40 a game still in progress
    // has about as far to go as one that just reached 40, hence the floor.
    (TM_ML_START, 55, 35, 80, 2.5, false),
    (TM_ML_SLOPE_100, 80, 40, 120, 5.0, false),
    (TM_ML_FLOOR, 24, 14, 40, 1.5, false),
    // No-increment start of the same curve: median moves remaining in Coda's
    // no-increment lichess games (3,898) at fullmove 10/20/30 is 39/31/25,
    // i.e. START 47 with the shared 0.8 slope. Its floor is NO_INC_CAP_FLOOR
    // (31, the 75th percentile once the remaining-moves distribution stops
    // shrinking), so late no-increment pacing stays on the conservative side.
    // Live values from SPSA #4825 (10+0, 3000 iters) seeded at the data-fitted
    // 47 / 31 / 1650: START 46, NO_INC_CAP_FLOOR 29, NO_INC_RESERVE_MS 1590.
    (TM_ML_NOINC_START, 46, 30, 70, 2.5, false),
    // Late floor of the no-increment moves-left curve: the 75th percentile of
    // moves remaining in Coda's no-increment lichess games (3,898) once that
    // distribution stops shrinking (~31 from move 60 on).
    (NO_INC_CAP_FLOOR, 29, 20, 50, 2.0, false),
    // Clock held back from no-increment pacing, in ms.
    // Every move costs ~10-16 ms of wall time however small its budget
    // (measured in local 10+0 games, where pacing with no reserve flagged
    // eight games past move 110 on that cost alone), so the reserve has to
    // carry the long tail: 15 ms x 110 moves, the 99th percentile of moves
    // still to play at fullmove 40-60 in the same lichess games = 1650 ms.
    (NO_INC_RESERVE_MS, 1556, 0, 4000, 100.0, false),
    // TM window + factor constants. Coda's own parameters, tuned and validated
    // on Coda's own search and net; provenance in
    // docs/license_analysis_2026-07-13.md. All non-core, for the reason given
    // in the TM_* block above. Note TM constants are bench-invariant (bench is
    // fixed-depth and never consults the budgets), so a TM tune cannot move the
    // bench — do not read an unchanged bench as "the tune did nothing".
    (TM_MAX_BANK_1000, 599, 400, 750, 15.0, false),   // max_time = clock * N/1000
    (TM_HARD_WINDOW_PCT, 47, 25, 65, 2.5, false),     // hard_time = clock * N/100
    (TM_OPT_WINDOW_PCT, 73, 45, 95, 3.0, false),      // opt = computed * N/100
    (TM_INC_FRAC_PCT, 93, 40, 100, 4.0, false),       // computed += inc * N/100
    (TM_DEFAULT_MTG, 24, 14, 40, 1.5, false),         // sudden-death moves-to-go
    (TM_STAB_0_100, 175, 100, 260, 8.0, false),       // stability table [0] * 1/100
    (TM_STAB_1_100, 122, 80, 180, 5.0, false),        // stability table [1]
    (TM_STAB_2_100, 90, 60, 130, 3.0, false),         // stability table [2]
    (TM_STAB_3_100, 80, 50, 120, 3.0, false),         // stability table [3]
    (TM_STAB_4_100, 74, 40, 110, 3.0, false),         // stability table [4+]
    (TM_FAIL_LOW_BONUS_1000, 350, 100, 700, 20.0, false), // 1 + N/1000 * fail_lows
    (TM_FORCED_STRONG_1000, 381, 150, 700, 20.0, false),  // strong-forced * N/1000
    (TM_FORCED_WEAK_1000, 631, 300, 950, 25.0, false),    // weak-forced * N/1000
    (TM_SUBTREE_MULT_100, 140, 90, 200, 4.0, false),      // (base-frac) * N/100
    (TM_FORCED_MARGIN_WEAK, 170, 80, 320, 8.0, false),    // weak-forced cp margin
    (TM_FORCED_MARGIN_STRONG, 400, 200, 620, 12.0, false),// strong-forced cp margin
    // Behind-on-clock damp (idea from another engine's public design notes;
    // the shape and every constant here are Coda's own). When our clock is
    // behind the opponent's, scale the optimum budget DOWN by
    //   factor = clamp(1 - SLOPE/100 * ((1 - 1/TM_DEFAULT_MTG) - ours/theirs),
    //                  FLOOR/100, 1)
    // and leave it at 1.0 when we are level or ahead. See
    // `behind_on_clock_factor` for the derivations:
    //   * dead zone 1/TM_DEFAULT_MTG: one base move-share of the clock (~4%),
    //     the deficit a single above-average think creates on its own — no new
    //     constant;
    //   * SLOPE 100: unit elasticity, "spend x% less when x% behind" — the
    //     parameter-free choice;
    //   * FLOOR 73 = the live TM_OPT_WINDOW_PCT default: the opt window is
    //     Coda's measured discount of the raw per-move share to a healthy
    //     target, so the deficit rule may cut the target by at most that same
    //     proportion again and a large deficit can never starve the search.
    // Bench-invariant (TM is never consulted at fixed depth).
    (TM_BEHIND_SLOPE_PCT, 100, 0, 300, 15.0, false),
    (TM_BEHIND_FLOOR_PCT, 73, 45, 100, 3.0, false),
    // Surprise reply (idea from another engine's public design notes; the
    // form and constant are Coda's own). When the opponent did NOT play the
    // reply our previous search predicted (its pv[1]), this move's search is
    // treated as having lost N/100 steps of best-move stability: the
    // stability factor is read at index min(stable, 4) - N/100 (linear
    // between table entries) instead of min(stable, 4). Derivation: the
    // stability table is Coda's own measured price of "how many iterations
    // has the best move held"; a surprise means the plan that held last move
    // was built on a reply that did not happen, i.e. exactly one fewer
    // confirmation than the table thinks. Default 100 = one step. At the live
    // table that is 1.75/1.22 = 1.43x at stable=1, 1.22/0.90 = 1.36x at 2,
    // 0.90/0.80 = 1.13x at 3 and 0.80/0.74 = 1.08x at 4+; stable=0 is already
    // the top of the table and is unchanged. The product's caps all still bind.
    // Off when Ponder is enabled — see `reply_was_surprise`.
    // Bench-invariant (TM is never consulted at fixed depth).
    (TM_SURPRISE_STAB_STEPS_100, 100, 0, 300, 15.0, false),
    (LMR_HIST_DIV, 25005, 2000, 100000, 4900.0, true),
    // Capture-LMR history divisor. Separate from the quiet divisor above:
    // capture history is single-source, so it needs a smaller divisor than
    // quiet history to produce an equivalent reduction magnitude. Both are
    // continuous (`R -= hist / DIV`), not stepped.
    (LMR_HIST_DIV_CAP, 3364, 1000, 20000, 1500.0, true),
    (LMR_C_QUIET, 191, 40, 300, 13.0, true),
    (LMR_C_CAP, 257, 80, 350, 12.5, true),
    // Capture-LMR victim relief, in centi-ply per pawn (100 SEE units) of
    // victim value ABOVE a pawn: `R -= (see_value(victim) - see_value(PAWN))
    // * VICTIM_CENTI / 100`. Pawn captures get nothing, so the term is purely
    // differential (higher-value victims reduce less) and never adds
    // reduction. 0 = off (bench-identical).
    //
    // Unit, from BNFP's victim/capt_hist exchange rate (the BNFP_VICTIM_PCT /
    // BNFP_CAPT_HIST_DIV pair, +1.2 when merged): one SEE unit is
    // SEE_MATERIAL_SCALE/100 = 2.11 eval units, one eval unit is worth
    // BNFP_CAPT_HIST_DIV = 18 capt_hist units, and capture LMR spends one
    // ply per LMR_HIST_DIV_CAP (4124 when seeded) capt_hist units. So 100 SEE units at
    // that full rate = 100 * 2.11 * 18 / 4124 = 0.92 ply = 92 centi.
    //
    // Seed 51 (55% of that rate) makes the new term match the existing
    // capt_hist term at the mean. Instrumented bench, non-PV captures that
    // reach the battery: mean |capt_hist relief| = 50.6 centi, mean excess
    // victim value = 0.99 pawns (non-zero on 25% of them), so 50.6 / 0.99
    // = 51 centi per pawn. The range tops out at the full rate.
    (LMR_CAP_VICTIM_CENTI, 50, 0, 92, 4.0, true),
    // Two independent degrees of freedom on the LMR curve, both in centi-ply
    // (they need the fractional accumulator to express):
    //
    //   BASE      shifts the curve's INTERCEPT — a constant offset on every
    //             reduction.
    //   DECAY_NUM changes the curve's SHAPE — multiplicative all-node
    //             inflation `r += r*NUM/(256d+285)`, so proportionally MORE
    //             reduction shallow and LESS deep. A flat +1-ply all-node
    //             bump is the wrong shape for this.
    (LMR_BASE_CENTI, 49, 0, 120, 6.0, true),
    (LMR_ALLNODE_DECAY_NUM, 314, 0, 1600, 80.0, true),
    // Cut-node LMR bump, in centi-ply. Cut nodes reduce by this amount
    // (plus a further ply with no TT move); all-nodes keep +1.
    (LMR_CUTNODE_BUMP_CENTI, 253, 100, 500, 40.0, true),
    // LMR correction terms — sub-ply, in centi-ply, needing the fractional
    // accumulator to express. Kept small because Coda's ln(d)·ln(m) base
    // already carries a move-count term. Ranges run to 0 so SPSA can kill
    // dead terms.
    (LMR_TTALPHA_CENTI, 34, 0, 150, 8.0, true),
    // Child-eval LMR (idea from Incipit, where it was invented independently):
    // after the move is made, compare the child's corrected static eval
    // (from this node's side) with alpha. A move whose resulting position
    // already sits below alpha is reduced more, one sitting above alpha less.
    // DIV is centipawns per ply of adjustment; default = FUT_PER_DEPTH's 96,
    // i.e. the same cp-per-ply exchange rate futility uses for its depth
    // margin. CAP bounds the term at one ply (LMR_SCALE) either way; its range
    // stops short of 0 so SPSA cannot silently disable the term.
    (LMR_CHILD_EVAL_DIV, 97, 40, 400, 12.0, true),
    (LMR_CHILD_EVAL_CAP_CENTI, 101, 25, 200, 12.0, true),
    // Clock-keyed: LMR_TTALPHA_CENTI is the deep (root depth >= 17) value, the LTC walk #3709's 25; the
    // shallow value (root depth <= 14) is the STC walk #3701's 36 — see clock_blend.
    (LMR_TTALPHA_SHALLOW_CENTI, 36, 0, 150, 8.0, false),
    // cutoff_count LMR terms. When the child ply has failed high more than
    // twice under this node, reduce late moves more (with extra at non-PV
    // all-nodes). Seeded below source values for the double-counting reason
    // above. The >2 threshold is fixed, not a knob.
    (LMR_CUTOFF_CNT_CENTI, 56, 0, 250, 12.0, true),
    (LMR_CUTOFF_ALLNODE_CENTI, 22, 0, 150, 8.0, true),
    // Minimum depth at which singular extension is attempted. Too low and
    // singular_depth is itself too shallow to judge singularity reliably.
    (SE_DEPTH_10X, 44, 40, 200, 20.0, true),
    // Root-depth-aware uplift on the singular-extension depth gate, the same
    // shape as LMP_ROOT_* and as the RFP_ROOT_* correction those both follow.
    // SE_DEPTH_10X now holds the deep-search value: the LTC core tune left it
    // at 4.0 (a9cf975d) while an STC walk started from that point pulled it to
    // 5.3, i.e. shallow searches want singular verification to start LATER.
    // Mechanism: the verification re-search is a fixed cost per firing, and a
    // short search has fewer plies to amortise it over.
    //
    // KNEE = 17, our measured deep-search median root depth (same measurement
    // as LMP_ROOT_KNEE: 14 at 100ms/move, 17 at 1s, 22 at 4s), so the uplift
    // is zero at LTC and main is unchanged there. COEF = 4 = the STC walk's
    // preferred +13 (in tenths of a ply) over the measured 3-ply gap.
    (SE_ROOT_KNEE, 18, 10, 24, 1.5, true),
    (SE_ROOT_COEF, 4, 0, 15, 1.5, true),
    (ASP_DELTA, 10, 5, 30, 1.5, false),
    (ASP_SCORE_DIV, 11947, 8000, 50000, 2100.0, false),
    // Late move pruning: quiets searched before the cutoff, on the shape
    // `(BASE + d²·DEPTH) / (2 - improving)`. BASE dominates at shallow depth
    // and sets how many quiets survive at d=1.
    (LMP_BASE_10X, 57, 10, 150, 20.0, true),
    // Endgame endpoint of LMP_BASE_10X (the middlegame endpoint), blended on
    // `phase_material` via PHASE_MAT_LO/HI. The blend runs on the raw _10X
    // values and then takes the same rounding as `tp10`, so with END == mid
    // the result is bit-identical. Value 17 is from an SPSA run on an
    // endgame-only book (#4876; two UHO control tunes held the middlegame
    // value at 52-56); same range and c_end. Non-core.
    (LMP_BASE_END_10X, 19, 10, 150, 20.0, false),
    // Non-core: near-inert in warm-TT games (dead-knob audit 2026-09-24).
    // One step down changes 0.02% of LMP prunes and one step up none: the
    // move-count limit already outgrows the move list at these depths.
    (LMP_DEPTH_10X, 130, 40, 200, 20.0, false),
    // Margin-aware LMP. Coda's LMP limit keys on depth and improving only; the
    // fail-low histogram (b_probe_*) shows late-quiet work concentrating at
    // nodes that end up failing low, but its margin is only knowable AFTER the
    // node completes. These give the count limit a PREDICTIVE margin
    // dimension: when the static eval is already LMP_MARGIN_THRESH below alpha,
    // scale the limit to LMP_MARGIN_PCT percent so late quiets are cut sooner.
    //
    // Prior measurement says expect little: the safely-prunable tail (post-hoc
    // margin >= 150cp) is ~1% of all move-searches, measured 2026-07-27 and
    // again on the v10 net 2026-08-17, and the idea was closed then without
    // implementation. Tested anyway at Adam's request (2026-08-17) since the
    // predictor here differs from the post-hoc selector that was measured.
    (LMP_MARGIN_THRESH, 50, 50, 500, 35.0, true),
    // Root-depth-aware uplift on the LMP predictive margin, same shape as the
    // RFP_ROOT_* correction above with the sign flipped: that one demands MORE
    // confidence as the search gets deeper, this one demands more as it gets
    // SHALLOWER. LMP_MARGIN_THRESH now holds the deep-search value (the LTC
    // core tune moved it 77 -> 53, a9cf975d); an STC walk started from that
    // point pulled it back to 76, so the knob is genuinely clock-dependent and
    // one constant cannot serve both.
    //
    // Constants from our own measurement (warm TT, one middlegame line, this
    // binary): median root depth 14 at 100 ms/move, 17 at 1 s/move, 22 at 4 s.
    // KNEE = 17, the measured deep-search median, so the uplift is zero at LTC
    // and above and main is unchanged there. COEF = 8 = the STC walk's
    // preferred +23 divided by the measured 3-ply gap between the two medians.
    (LMP_ROOT_KNEE, 19, 10, 24, 1.5, true),
    (LMP_ROOT_COEF, 8, 0, 20, 1.5, true),
    (LMP_MARGIN_PCT, 60, 40, 100, 6.0, true),
    // Root-depth-aware LMR relaxation (single-set, self-adapts STC<->LTC):
    // reduce LESS as the OVERALL search depth grows past LMR_ROOT_THRESH
    // (diminishing returns — at LTC the reduced re-search is cheap vs the
    // budget and a wrong reduction costs more). SPSA tunes both.
    //
    // NOT STC-neutral — the gate is root_depth, and nothing here sees the
    // clock. Measured on a 200-ply game replayed with a WARM TT at 250ms/move
    // (2026-08-17), root_depth > 15 on 61% of moves overall, and the effect is
    // phase-concentrated: 7% in the opening, 58% in the middlegame, 100% from
    // the late middlegame into the endgame. A cold-TT probe shows 0% and is
    // what makes this term look dead — warm caches roughly double reached
    // depth, so measure with the TT warm or the answer inverts.
    (LMR_ROOT_THRESH, 15, 6, 30, 1.5, false),
    (LMR_ROOT_COEF_10X, 4, 0, 800, 40.0, true),
    (BAD_NOISY_MARGIN, 85, 30, 150, 6.0, true),
    // BNFP optimistic-gain credit. The bound credits the captured piece at
    // VICTIM_PCT% of its eval-unit value, i.e. see_value(victim) bridged by
    // SEE_MATERIAL_SCALE exactly as the QS delta prune does, so the term is in
    // the same units as static_eval and BAD_NOISY_MARGIN. (A June test credited
    // raw see_value, which at SEE_MATERIAL_SCALE=211 is under half the victim's
    // eval-unit worth.) Seeded at 100 = the full optimistic gain.
    (BNFP_VICTIM_PCT, 101, 0, 150, 10.0, true),
    // BNFP capture-history credit: capt_hist / DIV. Derivation: capt_hist is
    // bounded by MAX_HISTORY = 16384, and one minor in eval units is
    // see_value(KNIGHT) * SEE_MATERIAL_SCALE / 100 = 420 * 2.11 = 886, so
    // 16384 / 886 = 18.5 -> 18 makes a maxed-out history worth about one minor
    // (and a fully negative one take about one minor off the bound).
    (BNFP_CAPT_HIST_DIV, 19, 6, 60, 3.0, true),
    (PROBCUT_MARGIN, 167, 80, 300, 11.0, true),
    // ProbCut margin reduction when improving (Stockfish/Alexandria shape):
    // improving positions verify against a lower beta, non-improving nodes
    // keep the safer base margin. Effective improving margin is
    // PROBCUT_MARGIN - PROBCUT_MARGIN_IMP.
    (PROBCUT_MARGIN_IMP, 42, 0, 120, 8.0, true),
    // Root-depth-aware ProbCut: a more conservative margin is wanted at
    // shallow root depths than deep ones, so add an offset below
    // PROBCUT_ROOT_THRESH and fade it out as root depth grows.
    (PROBCUT_ROOT_THRESH, 17, 8, 28, 1.5, true),
    (PROBCUT_ROOT_FADE_10X, 44, 10, 120, 10.0, true),
    (PROBCUT_ROOT_MARGIN, 74, 0, 120, 8.0, false),
    (HINDSIGHT_THRESH, 126, 50, 400, 17.5, true),
    (QS_DELTA_MARGIN, 360, 100, 500, 20.0, true),
    // Cap on captures actually SEARCHED in qsearch (delta/SEE-pruned moves
    // are not charged against it). Counting pruned moves here would let SPSA
    // detune the cap to near-off, which is what an earlier counting bug did.
    (QS_MAX_CAPTURES, 3, 2, 32, 2.0, false),
    (CORR_W_PAWN, 123, 100, 600, 25.0, true),
    (CORR_W_NP, 127, 0, 400, 17.5, true),
    // There is deliberately no minor-key or major-key correction source:
    // both are strict subsets of non_pawn_key, so such terms are redundant
    // with np_corr and simply consume SPSA budget at weight 0.
    (CORR_W_CONT, 195, 0, 400, 18.5, true),
    // Transition (zobrist-delta) correction weight (Cinder idea): correction
    // keyed by hash(ply-1) ^ hash(ply) — a hash of the last move IN CONTEXT
    // (from+to+captured+side), richer than cont_corr's [piece][to]. Captures
    // "this structural CHANGE tends to be mis-evaluated."
    (CORR_W_TRANS, 111, 0, 400, 18.5, true),
    (FH_BLEND_DEPTH_10X, 17, 0, 80, 15.0, false),
    // TT_DAMP_TT_WEIGHT: weight of tt_score in TT-LOWER non-PV cutoff score
    // dampening. Formula: (W*tt_score + beta) / (W+1).
    (TT_DAMP_TT_WEIGHT_10X, 31, 10, 100, 5.0, false),
    // PROBCUT_TT_DEPTH_SLACK: TT depth must be >= current depth - SLACK for
    // ProbCut-TT-noshot to consider the entry.
    (PROBCUT_TT_DEPTH_SLACK, 3, 0, 10, 0.5, false),
    // TT_CONTRA_DECAY: plies a same-key TT entry loses when a write to it is
    // refused (the stored entry is much deeper, see `TT::store`) AND the
    // refused main-search result is a bound disjoint from the stored one, i.e.
    // the shallower re-search contradicts the deep claim. Repeated
    // contradictions erode the entry until the next write gets through.
    // Seed 1: the smallest step of the depth field, and the same one-ply unit
    // as the TT cutoff's one-ply allowance for upper-bound entries. At 1 an
    // entry's 4-ply refusal margin is spent after at most 4 contradictions.
    // Max 4 = that refusal margin (one contradiction then reopens the slot);
    // 0 disables the mechanism.
    (TT_CONTRA_DECAY, 1, 0, 4, 0.5, false),
    (HIST_BONUS_MULT, 236, 50, 400, 17.5, true),
    (HIST_BONUS_MAX, 1809, 500, 3000, 125.0, true),
    // History bonus uses the offset shape `clamp(0, MAX, MULT*d - OFFSET)`
    // rather than `min(MAX, MULT*d)`. Without the offset the formula
    // saturates early and d=5 and d=10 earn the same bonus; the offset buys
    // depth discrimination. Capture history uses the same shape.
    (HIST_BONUS_OFFSET, 11, 0, 400, 25.0, false),
    (CAP_HIST_MULT, 337, 50, 400, 17.5, true),
    (CAP_HIST_MAX, 1946, 500, 3000, 125.0, true),
    // Malus constants are SEPARATE from the bonus constants rather than
    // hardwired to -bonus, so SPSA can tune the two slopes independently.
    // Whether malus should be steeper or shallower than bonus is
    // engine-specific and only discoverable by tuning.
    (HIST_MALUS_MULT, 498, 50, 900, 40.0, true),
    (HIST_MALUS_OFFSET, 31, 0, 400, 25.0, false),
    (HIST_MALUS_MAX, 1107, 500, 4000, 175.0, true),
    (CAP_HIST_MALUS_MULT, 295, 50, 900, 40.0, true),
    (CAP_HIST_MALUS_BASE, 26, 0, 400, 25.0, false),
    (CAP_HIST_MALUS_MAX, 2339, 500, 4000, 175.0, true),
    // numFailHighs multiplicative history scaling (Starzix pattern):
    //   bonus = raw + raw * min(num_fail_highs, NFH_CAP) / NFH_DIV
    // so 0..NFH_CAP cascades produce 1.0x .. (1 + NFH_CAP/NFH_DIV)x bonus.
    (NFH_CAP_10X, 32, 10, 60, 10.0, false),
    // Consumed as FIXED-POINT (stored/10) so SPSA keeps sub-integer
    // precision on the divisor.
    (NFH_DIV_10X, 49, 20, 120, 10.0, false),
    // Sibling-count history-bonus scaling (Stockfish pattern). At non-PV
    // cutoffs, amplify the best move's bonus by
    // (quiets+caps searched)/HIST_SIBLING_DIV — a move that cut off after
    // more competition proved itself more strongly.
    (HIST_SIBLING_DIV, 170, 64, 1024, 40.0, true),
    // PV/quiet/correction-aware double-extension margin (Stockfish shape).
    //
    // dext_margin = DEXT_MARGIN_PV   * is_pv
    //             - DEXT_MARGIN_QUIET * is_tt_quiet
    //             - DEXT_MARGIN_CORR * |corr| / 128
    //             + DEXT_MARGIN_BASE
    //
    // The BASE term is Coda-specific and load-bearing: without it the margin
    // goes negative at non-PV quiet nodes, so a double extension fires on
    // every singular hit and the tree explodes. BASE shifts the non-PV
    // baseline to a positive threshold.
    //
    // CORR modulator LOWERS the margin as |correction| grows, which makes
    // `singular_score < singular_beta - dext_margin` easier to satisfy:
    // where the static eval is known to be unreliable, the singular TT move
    // is double-extended MORE readily. (Comment corrected 2026-09-13; the
    // code has always had this direction, and the SPSA range excludes the
    // other sign.)
    //
    // TRIPLE extension is intentionally NOT part of this shape — it has been
    // tested for Coda's regime and the signal was not there.
    (DEXT_MARGIN_PV, 170, 50, 400, 15.0, false),
    (DEXT_MARGIN_QUIET, 17, 0, 100, 4.0, false),
    (DEXT_MARGIN_CORR, 17, 0, 64, 3.0, true),
    (DEXT_MARGIN_BASE, 29, -50, 150, 6.0, true),
    // Non-core: near-inert in warm-TT games (dead-knob audit 2026-09-24).
    // The cap binds on 0.02-0.15% of double-extension decisions. It is a
    // safety valve against extension runaway; keep the value, don't tune it.
    (DEXT_CAP, 11, 4, 32, 2.0, false),
    // How large a TT score has to be before the 50-move clock is allowed to
    // veto a cutoff on it. See `tt_halfmove_ok`.
    //
    // UNITS. Coda's INTERNAL score scale, not the cp a GUI prints:
    // `format_uci_score` scales display by REPORT_SCALE_PCT (default 39),
    // measured at 924 displayed for 2370 internal, so internal ~= 2.56x
    // displayed. A quarter pawn — the smallest gap at which a stored score is
    // asserting a plan rather than a shade of equality — is 25 displayed,
    // hence 64 internal. The range spans "always veto" (0, today's behaviour)
    // to 640, the internal value already used for a decided root elsewhere in
    // this file. Non-core: it wants a focused tune, not a slot in a broad
    // sweep.
    (TT_HM_GUARD_MARGIN, 66, 0, 640, 30.0, false),
    // Root-decidedness gate on POSITIVE singular extensions. When the root score
    // says the game is already decided, the singular test stops discriminating:
    // every alternative falls below `tt_score - depth`, so nearly every node
    // reads as singular and the tree runs far past its nominal depth chasing
    // lines whose outcome is not in doubt. Measured on real-game positions, the
    // seldepth excess (seldepth - depth) is 5.5 plies in balanced endgames, 13.0
    // at +250..450cp and 17.5 at +600cp, against a flat ~3 for a reference
    // engine; suppressing positive extensions costs 15% of the nodes in the
    // +600cp bucket and returns the excess to 3.
    //
    // The score read is the ROOT's, not the node's. #3508 tried scaling the
    // singular margin by |tt_score| and lost 3.3 Elo: interior nodes inside a
    // perfectly balanced game routinely sit at 300-500cp, so a node-keyed test
    // fires everywhere. "This line is winning" is not "this game is decided".
    //
    // UNITS: this threshold is in Coda's INTERNAL score units, which are NOT the
    // cp a GUI shows. `format_uci_score` scales display by REPORT_SCALE_PCT
    // (default 39), so a position reported as 924cp carries an internal 2370 —
    // measured directly, and the factor must not be read off the runtime
    // ScoreScale option, which is display-only and user-settable.
    //
    // The buckets that measured the pathology were labelled in DISPLAYED cp:
    // excess 5.5 plies at |display| <= 60, 13.0 at +250..450, 17.5 at +600. The
    // default is the lower edge of that band, 250 displayed, converted once:
    // 250 / 0.39 ~= 640 internal. Setting it at 250 internal instead (~98
    // displayed) fires the gate on nearly every non-drawish position and costs
    // 30% of bench — a units slip worth naming, since nothing about the number
    // looks wrong without the conversion.
    (SE_ROOT_DECIDED_CP, 824, 250, 5000, 150.0, true),
    (SE_ROOT_DECIDED_DEPTH, 8, 4, 32, 2.0, true),
    (QUIET_CHECK_BONUS, 15203, 2000, 30000, 1400.0, false),
    // SEE gate on the quiet check bonus (a common cross-engine idea: only
    // bonus a check that is not badly losing). Without it Coda orders losing
    // check-sacs into the first-searched slot. Margin on Coda's pawn=100 scale:
    // a check that loses more than this by SEE gets no ordering bonus.
    // Non-core: a plateau knob (dead-knob audit 2026-09-24). SEE outcomes
    // are sums of piece values, so every margin in 0..=99 behaves
    // identically (bench-verified at 0, 50, 78 and 99); SPSA steps inside
    // the plateau are pure noise. Change it only in whole-pawn steps.
    (QUIET_CHECK_SEE_MARGIN, 80, 0, 300, 12.0, false),
    // Effective correction magnitude is sum(W) / (DIV * GRAIN_T), so this
    // divisor trades off directly against the CORR_W_* weights — the pair is
    // degenerate and must be read together, never one in isolation. The floor
    // is deliberately low: a bound this parameter pins against would be setting
    // the value instead of the optimum. Keep c_end well under the operating
    // point, or perturbations clamp against the floor every iteration.
    (CORR_HIST_DIV, 302, 64, 4096, 64.0, true),
    // Caps the per-update weight. The ceiling suits depth-proportional weights;
    // a much lower cap only makes sense in a sign-only (error-clamped) regime.
    (CORR_UPDATE_WEIGHT_MAX, 15, 4, 48, 2.2, true),
    // Fixed-point /10.
    (CORR_BONUS_CAP_DIV_10X, 48, 10, 160, 15.0, false),
    (CORR_HIST_GRAIN_T, 12, 1, 32, 1.55, false),
    // Correction-history output scaling — the output is scaled rather than the
    // input pre-clamped:
    //   bonus = err * (depth+1).min(W) / CORR_ERR_DIV
    // clamped at the gravity cap only.
    (CORR_ERR_DIV_10X, 58, 20, 640, 30.0, false),
    (ESCAPE_BONUS_R, 8667, 3000, 30000, 1350.0, false),
    // Threat-escape ordering bonuses by escaping piece type. Ablating the
    // queen/minor terms measured only slightly load-bearing, so they are kept
    // tunable rather than hardcoded — their optimum drifts with the
    // cont-hist / NMP / margin shape around them.
    (ESCAPE_BONUS_Q, 17681, 0, 30000, 1500.0, false),
    (ESCAPE_BONUS_MINOR, 4545, 0, 30000, 1000.0, false),
    // Null-move threat-escape bonus in quiet ordering.
    (NULL_THREAT_ESCAPE_BONUS, 8354, 0, 30000, 1000.0, false),
    (NMP_KING_ZONE_MAX_10X, 26, 20, 90, 15.0, true),
    (PROBCUT_KING_ZONE_MAX_10X, 89, 20, 90, 15.0, true),
    (LMR_THREAT_DIV_10X, 37, 10, 50, 15.0, true),
    (LMR_KING_PRESSURE_DIV_10X, 70, 20, 90, 15.0, true),
    // Reduce later moves more once this node has already raised alpha N times
    // (alpha_raises reduction, a known LMR refinement). Fixed-point ×10: reduction += raises *
    // VALUE/10. Only fires at PV nodes (cut nodes break on the first fail-high
    // before alpha is raised). Default 10 = +1.0 ply (LMR_SCALE centi-ply) per
    // prior alpha-raise.
    (LMR_ALPHA_RAISE_10X, 10, 0, 40, 5.0, false),
    (FUT_THREATS_MARGIN, 35, 0, 200, 10.0, true),
    // Continuation-history weight in quiet move ordering. Range runs to 0 so
    // SPSA can disable the term entirely rather than pinning at a floor.
    (CONT_HIST_MULT_10X, 20, 0, 80, 15.0, true),
    // Pawn-history weight in quiet move ordering, relative to main/cont/etc.
    // core: false — not yet validated Elo-positive, so kept out of --core to
    // avoid contributing loose-knob false gradients to the sweep.
    (PAWN_HIST_MULT_10X, 17, 0, 80, 10.0, false),
    (KNIGHT_FORK_BONUS, 8720, 0, 20000, 1000.0, false),
    // Threat ordering lift for a quiet that lands attacking an enemy
    // non-pawn piece: QUIET_CHECK_BONUS * SCALE/100 * t / (t + m*W/100),
    // t = see_value of the best target, m = see_value of the mover (see
    // movepicker). The unweighted form (SCALE = W = 100) needs no constant of
    // its own: an even threat (t == m) earns half a check, and the lift
    // approaches a full check only as the target dwarfs the mover. Values are
    // SPSA-tuned from that unweighted seed.
    (OFFENSE_SCALE_PCT, 97, 20, 200, 10.0, false),
    // Weight on the mover's value in the denominator: > 100 penalises heavy
    // movers (a queen threatening a minor) harder and sharpens the contrast
    // between favourable and even threats; < 100 flattens it.
    (OFFENSE_MOVER_W_PCT, 99, 25, 400, 20.0, false),
    // Good/bad capture split in the move picker: the SEE bar a capture must
    // clear is moved by its capture history, and this is how far, in
    // see_value units, a saturated entry (±MAX_HISTORY) moves it. Bounded by
    // 0 (history ignored, pure SEE >= 0) and see_value(QUEEN) (no single
    // capture can lose more, so history at its limit overrules SEE
    // entirely). The value comes from non-regression SPRTs of fixed
    // scales against the previous behaviour (910 on this scale):
    // 640 -1.0 (#5292), 800 +1.7 pass (#5332), 1000 -2.5 (#5333),
    // 1200 -1.8 (#5328). A one-parameter SPSA could not resolve it (#5330).
    (CAPT_SEE_HIST_SCALE, 800, 0, 1200, 120.0, false),
    // --- Pruning depth gates ---
    // These are sensitive to eval quality and want re-calibrating after a net
    // change, which is why they are tunable rather than hardcoded.
    //
    // Minimum depth for internal iterative reduction. Floor runs low so SPSA
    // can explore "fire at any depth >= 1" rather than being clamped out of it.
    (IIR_MIN_DEPTH_10X, 40, 5, 100, 15.0, true),
    (PROBCUT_MIN_DEPTH_10X, 10, 10, 120, 15.0, false),     // ProbCut activation gate
    (PROBCUT_ROOT_MIN_DEPTH_10X, 26, 0, 80, 8.0, true),
    (SEE_CAP_DEPTH_10X, 98, 30, 150, 15.0, true),         // SEE capture prune depth cap
    // Capture-SEE prune margin, a common cross-engine shape: margin =
    // depth*MULT + capt_hist*HIST/1024, prune if SEE < -margin. MULT is
    // ~1.1 pawn/depth; HIST is expressed against Coda's own ±16384 capt-hist
    // range, so both are in our units and SPSA owns them.
    //
    // The capt-hist term is load-bearing, not decoration: it protects
    // historically-good captures (the ones that produce cutoffs) so the base
    // can be lowered without over-pruning them. Dropping the base alone,
    // without the history term, cost +17% bench nodes.
    (SEE_CAP_MULT, 85, 40, 250, 12.0, true),
    (SEE_CAP_HIST, 10, 0, 40, 2.0, true),
    (BAD_NOISY_DEPTH_10X, 44, 40, 150, 15.0, true),       // BNFP depth cap
    // NMP activation gate (2 sites). This can sit low because RFP runs FIRST:
    // shallow NMP then only sees nodes static pruning could not already cut,
    // so it no longer intercepts free cutoffs. Reordering NMP ahead of RFP
    // would require pushing this gate back up to compensate.
    (NMP_MIN_DEPTH_10X, 77, 20, 200, 15.0, true),
    (HINDSIGHT_MIN_DEPTH_10X, 15, 0, 200, 15.0, true),
    // Net output scale in percent: the final NNUE eval is multiplied by
    // PCT/100. Nets train to very different natural scales (eval RMS has
    // ranged 219-369 across same-recipe runs) while every cp-denominated
    // search margin is calibrated to the production net's scale. This knob
    // rescales a candidate onto that scale so a net-vs-net SPRT measures the
    // net rather than its units. 100 = off.
    (EVAL_SCALE_PCT, 98, 50, 200, 5.0, false),
    // Piece count at or below which the search runs in threat-REFRESH mode:
    // no per-move delta generation, and the accumulator re-enumerates from the
    // board instead of replaying delta edges.
    //
    // Refresh mode also runs the accumulator unfused, so it gives up the
    // shared PSQ+threat pass and the king-bucket block swap. It pays only
    // where evals are rare enough that re-enumerating a small board beats
    // replaying. Measured with lazy delta generation and the fused
    // accumulator in place, replay vs refresh nps by root piece count (14
    // positions each, node counts identical): 7: -3.7%, 8: -2.9%, 9: -0.1%,
    // 10: +0.9%, 11: +4.0%, 12: +6.1%, 13: +7.7%, 14: +9.5%. The crossover
    // sits at 9, hence the default. (The earlier, higher setting was measured
    // against eager generation, which paid for deltas at every make_move.)
    //
    // Keyed on ROOT piece count because the generate/consume contract must be
    // decided before the first make_move, and both sides must agree — replaying
    // from deltas that were never generated would silently corrupt the
    // accumulator. 0 = off.
    (THREAT_REFRESH_PIECE_MAX, 12, 0, 32, 2.0, false),
    // Fail-low prior-countermove cont-hist bonus, % of history_bonus(depth)
    // (SF fail-low history harvesting).
    (FAIL_LOW_PREV_BONUS_PCT, 60, 0, 150, 15.0, false),
    // Cross-MOVE score-trend TM coefficient (×1e-4). Folds the deterioration
    // across MOVES (prev-`go` final score − current running score) into the
    // score-trend multiplier, giving more time when the position has been
    // worsening over the game horizon — the regime where LTC games are lost.
    // Complements the within-search drop term (fixed 0.0025). Default matches
    // that scale (25 → 0.0025). TM change: validate via local cross-engine RR.
    (CROSS_MOVE_TREND, 25, 0, 150, 8.0, false),
    // Converts SEE material (centipawns) into eval units for QS delta pruning:
    // `stand_pat + see_value(victim) * SCALE/100`. It is therefore the
    // material<->eval exchange rate, and a net whose eval sits on a different
    // scale needs this moved with it. Non-core, but it carries loose-knob
    // gradient noise — exclude it from full sweeps if it destabilises
    // neighbours.
    (SEE_MATERIAL_SCALE, 213, 30, 300, 13.5, false),
    // Endgame eval-scaling base: eval *= (MAT_SCALE_BASE + non_pawn_material) / 32768.
    // Lower base = more aggressive damp of the net's output in low-material
    // endgames — the lever against the net over-rating simplified positions.
    // Non-core / experimental.
    (MAT_SCALE_BASE, 22104, 14000, 30000, 1000.0, false),
);

// Demoted loose knobs: cross-tune analysis found SPSA drift dominating signal
// on these, so they were taken off the SPSA surface to improve per-parameter
// SNR for everything else. Values frozen at their pre-demotion defaults.
// Bench-neutral and UCI-invisible. Re-promote only on evidence from a focused
// single-parameter tune, not on a full-sweep mover.
pub static FH_BLEND_OFFSET: AtomicI32 = AtomicI32::new(1);
pub static SE_TT_DEPTH_SLACK: AtomicI32 = AtomicI32::new(3);
pub static MVV_CAP_MULT: AtomicI32 = AtomicI32::new(28);
// Same rationale, second batch. Demotion is reversible: SEE_MATERIAL_SCALE was
// demoted from this list and later put back after a focused single-parameter
// tune found real Elo in it. A knob dismissed as noise under a broad sweep can
// still pay under a targeted one.
pub static QS_SEE_THRESHOLD: AtomicI32 = AtomicI32::new(-26);
pub static CAP_HIST_BASE: AtomicI32 = AtomicI32::new(42);
pub static LMR_COMPLEXITY_DIV: AtomicI32 = AtomicI32::new(152);
pub static TT_CUTOFF_HALFMOVE_MAX: AtomicI32 = AtomicI32::new(89);

/// Should a TT-derived score be allowed to end the search at this node, given
/// the 50-move clock?
///
/// The clock guard is a graph-history workaround: the Zobrist hash has no
/// halfmove field, so a bound computed where the 50-move draw was far away can
/// be reused where it is close, and the plan behind that bound may no longer
/// fit. That is a real risk for a score that asserts something — a won pawn, a
/// bind, a mate distance — and no risk at all for a score that says the
/// position is level, because the clock cannot cut short a plan that isn't
/// there. So veto on the score's magnitude rather than on the clock alone.
///
/// The clock-only form is not free, and its cost is concentrated in exactly the
/// positions we are worst at. `board.halfmove` increments as the search
/// descends, so at a root clock of 65 or more the deep part of the tree is
/// already past `TT_CUTOFF_HALFMOVE_MAX` — and in a shuffling endgame, where
/// nothing captures and no pawn moves, that is most of the tree. It then runs
/// with every return-from-TT path disabled: measured at 3M nodes on a KBP-vs-K
/// fortress, 9-18k distinct positions revisited 160-320 times each at a 99.5%
/// TT probe hit rate, none of which may be used, with depth frozen at 7-12
/// while 16x the node budget bought nothing. The frozen population is entirely
/// near-zero scores, which is the population this margin frees.
///
/// Decisive scores stay guarded at any sane margin, and `score_from_tt` has
/// already downgraded those whose distance exceeds the remaining
/// `100 - halfmove` budget, so they are checked twice rather than not at all.
#[inline]
fn tt_halfmove_ok(tt_score: i32, halfmove: u16) -> bool {
    tt_score.abs() < tp(&TT_HM_GUARD_MARGIN)
        || (halfmove as i32) < tp(&TT_CUTOFF_HALFMOVE_MAX)
}

/// Post-ponderhit budget credit: PERCENT of elapsed ponder time deducted from
/// the fresh post-hit think budget.
///
/// INERT BY DEFAULT (-1 sentinel = full 100% charge for pondered time, budgets
/// fixed at `go ponder`). Fractional crediting was tried and abandoned: any
/// credit below 100% saturates to the 50ms floor at STC — a ponder of twice the
/// soft budget zeroes it outright — after which realized spend is
/// iteration-quantized bleed up to the hard limit plus grace. That was the
/// dominant cause of a large ponder deficit.
///
/// Full charge is affordable because of its two compensators: the instant
/// reply on a settled ponder hit (`should_instant_reply`) and the ponder-on
/// optimum bump in `compute_tm_budgets`.
///
/// Kept ONLY for local A/B comparability — set 0..=100 via
/// `setoption name PonderhitCreditPct` to re-enable fractional crediting.
///
/// DELIBERATELY NOT a `tunables!` entry: SPSA runs on OB/fastchess, which has
/// NO ponder support (fastchess#513 open), so the ponderhit path never fires
/// there — SPSA would random-walk this on noise and could silently detune it.
pub static PONDERHIT_CREDIT_PCT: AtomicI32 = AtomicI32::new(-1);

/// Effective post-ponderhit credit percent. -1 sentinel (default, "unset")
/// means FULL charge (100). Explicit values are clamped 0..=100.
#[inline(always)]
pub fn ponderhit_credit_pct() -> u64 {
    let v = PONDERHIT_CREDIT_PCT.load(Ordering::Relaxed);
    if v < 0 { 100 } else { v.min(100) as u64 }
}

/// `Ponder` UCI option state. Set by the GUI (cutechess/lichess-bot set it
/// when pondering is enabled). Gates the +25% optimum pre-funding in
/// `compute_tm_budgets` (SF ponder-optimum pre-funding semantics — applied on EVERY
/// move when on; refunded on average by the instant replies of
/// `should_instant_reply`). Default false → bit-identical no-ponder behavior.
pub static PONDER_ENABLED: AtomicBool = AtomicBool::new(false);

#[inline(always)]
pub fn ponder_enabled() -> bool {
    PONDER_ENABLED.load(Ordering::Relaxed)
}

/// Minimum completed root depth of the ponder search before a ponderhit may
/// instant-emit the pondered bestmove. Backstops the elapsed>=soft condition
/// against degenerate cases (tiny soft at low clock, stale/early depth
/// readings): an instant reply must be backed by a real search. NOT a
/// tunable — OB can't ponder, SPSA would detune it on noise.
pub const MIN_PONDER_DEPTH_FOR_INSTANT: i32 = 10;

/// Hard structural floor on the go-ponder→ponderhit window for instant
/// replies. Immune-by-construction guard against DOUBLE-PONDERHIT CASCADES:
/// if the opponent instant-replied out of their own ponderhit, our
/// `go ponder`→`ponderhit` window can be ~1ms — no flag combination may
/// instant-emit then (we would be echoing moves at zero depth back and
/// forth). `elapsed >= intended_soft` already fails in any sane case (soft
/// is tens of ms to seconds), and MIN_PONDER_DEPTH_FOR_INSTANT backstops
/// tiny-soft cases; this floor makes the guarantee unconditional.
pub const MIN_PONDER_ELAPSED_FOR_INSTANT_MS: u64 = 10;

/// Minimum post-ponderhit think slice (ms) when the budget is exhausted but
/// the instant-reply gate did not fire. Shared by the uci.rs ponderhit
/// handler (slice computation) and `should_stop` (mid-iteration soft
/// enforcement floor).
pub const MIN_POST_PONDERHIT_MS: u64 = 50;

/// Hard-frame extension per root fail-low event in the post-ponderhit frame,
/// as a percent of the hard budget — Coda's aspiration fail-low factor
/// applied to the post-hit deadlines (a capped, linear-in-event-count
/// inflation; the cap and the percentage below are ours).
///
/// Without it, a post-hit cap clips exactly the fail-low re-thinks: reference
/// engines spend over a second post-hit on a small percentage of moves where
/// we spent none, and that tail is where the extension earns its keep.
///
/// Consts, DELIBERATELY NOT tunables: OB cannot ponder, so SPSA would detune
/// them on noise; sweep in a local ponder gauntlet only.
pub const PH_FL_HARD_EXT_PCT: u64 = 34;
/// Max fail-low deadline extensions per post-hit search (the event count is
/// capped so a storm of shallow misses cannot compound).
pub const PH_FL_MAX_EXTENSIONS: u32 = 2;
/// Minimum root depth for a during-post-hit fail-low to trigger a deadline
/// extension. Without this floor, shallow aspiration-window misses (d4-8) —
/// which are routine noise — burn the entire extension budget within
/// milliseconds. Only a fail-low at a real search frontier signals genuine
/// destabilization.
///
/// EXTENSION ONLY. This is an argument about spending the budget, so it does
/// not gate the `ph_fl_active` soft-band suspension, which is a correctness
/// guard (see `ph_fl_on_root_fail_low`).
pub const PH_FL_MIN_DEPTH: i32 = 10;

/// stopOnPonderhit-class instant-reply decision (SF stopOnPonderhit
/// pattern, evaluated at the ponderhit instead of during pondering — our
/// clock doesn't tick while pondering, so the budgets the move would have
/// are computable at either point and the handler already has all inputs).
/// Instant-emit the pondered bestmove iff:
///   - the pondered time already covers the soft budget the move would have
///     been given (`elapsed >= intended_soft`), AND
///   - the ponder search completed a real search (depth floor), AND
///   - the root is not currently failing low (SF fail-low pattern: a root
///     fail-low revokes the instant reply — spend extra time exactly when
///     the pondered conclusion destabilized), AND
///   - the elapsed window is not a double-ponderhit cascade artifact (see
///     MIN_PONDER_ELAPSED_FOR_INSTANT_MS).
/// Stability-scaled soft threshold for the instant reply (percent of the
/// intended soft the pondered elapsed must cover, indexed by the ponder
/// search's best-move stability). SAME SHAPE as the dynamic-TM stability
/// table (`TM_STAB_0_100`..`TM_STAB_4_100`) — SF arms stopOnPonderhit
/// against its instability-inflated optimum, so an unstable ponder (stab 0)
/// must have covered 1.71x soft before it may instant-emit, while a settled
/// one (4+) qualifies at 0.75x. Const, not a tunable (OB cannot ponder).
pub const INSTANT_STAB_PCT: [u64; 5] = [171, 120, 90, 80, 75];

#[inline]
pub fn should_instant_reply(
    elapsed_ms: u64,
    intended_soft_ms: u64,
    ponder_completed_depth: i32,
    root_failing_low: bool,
    ponder_stability: u64,
) -> bool {
    let need = intended_soft_ms
        .saturating_mul(INSTANT_STAB_PCT[(ponder_stability as usize).min(4)])
        / 100;
    elapsed_ms >= MIN_PONDER_ELAPSED_FOR_INSTANT_MS
        && elapsed_ms >= need
        && ponder_completed_depth >= MIN_PONDER_DEPTH_FOR_INSTANT
        && !root_failing_low
}

/// Get a tunable parameter value (inline for hot paths)
#[inline(always)]
fn tp(param: &AtomicI32) -> i32 {
    param.load(Ordering::Relaxed)
}

/// Read a `_10X`-scaled tunable, returning the effective integer value
/// (round-half-away-from-zero of stored/10). Tunables with the `_10X`
/// suffix store 10× their effective value so SPSA can express decimal
/// precision and retain decimal progress across tune cycles.
#[inline(always)]
pub fn tp10(param: &AtomicI32) -> i32 {
    round10(param.load(Ordering::Relaxed))
}

/// Non-pawn material on the board, both colours, in the eval material-scaling
/// units: N=B=422, R=642, Q=1015. The full starting set is
/// 2·(2·422 + 2·422 + 2·642 + 1015) = 7974. Single definition shared by the
/// eval material scaling (`MAT_SCALE_BASE`) and the phase-blended quiet
/// pruning in negamax, so both read the same notion of game phase.
#[inline(always)]
pub fn phase_material(board: &Board) -> i32 {
    let knights = popcount(board.pieces[KNIGHT as usize]) as i32 * 422;
    let bishops = popcount(board.pieces[BISHOP as usize]) as i32 * 422;
    let rooks = popcount(board.pieces[ROOK as usize]) as i32 * 642;
    let queens = popcount(board.pieces[QUEEN as usize]) as i32 * 1015;
    knights + bishops + rooks + queens
}

/// Phase blend between a middlegame and an endgame endpoint on
/// `phase_material`: `mid` at material >= PHASE_MAT_HI, `end` at material <=
/// PHASE_MAT_LO, a linear integer ramp between. With HI <= LO the ramp is
/// degenerate and it becomes a step at LO (material > LO is middlegame).
/// When `end == mid` the result is `mid` for every material, so the blend is
/// bench-neutral until the endgame endpoint is moved.
#[inline]
fn phase_blend(material: i32, mid: i32, end: i32) -> i32 {
    let hi = tp(&PHASE_MAT_HI);
    let lo = tp(&PHASE_MAT_LO);
    if hi <= lo {
        return if material > lo { mid } else { end };
    }
    if material >= hi {
        mid
    } else if material <= lo {
        end
    } else {
        end + (mid - end) * (material - lo) / (hi - lo)
    }
}

/// Clock-keyed blend on iteration depth — the LMP/SE root-depth template, bounded. Returns the
/// LTC-walk value at root depth >= CLOCK_KNEE, the STC-walk value at <= CLOCK_KNEE - CLOCK_SPAN,
/// and a linear ramp between; shallower iterations do not extrapolate past the STC value.
#[inline]
fn clock_blend(root_depth: i32, deep: i32, shallow: i32) -> i32 {
    let s = (CLOCK_KNEE - root_depth).clamp(0, CLOCK_SPAN);
    deep + (shallow - deep) * s / CLOCK_SPAN
}
/// Measured median root depth in the LTC regime (ledger 2026-09-16, the SE_ROOT_KNEE derivation).
const CLOCK_KNEE: i32 = 17;
/// Measured STC-to-LTC gap in median root depth: 14 at 100 ms/move against 17 deep.
const CLOCK_SPAN: i32 = 3;
/// `tp10` rounding for an already-loaded x10 value.
#[inline]
fn round10(v: i32) -> i32 { if v >= 0 { (v + 5) / 10 } else { (v - 5) / 10 } }

// Feature flags for ablation testing. All true = normal play.
pub static FEAT_NMP: AtomicBool = AtomicBool::new(true);
/// TM diagnostic mode — emit per-move TM state via `info string tm-debug`.
/// Off by default, controlled by UCI option `TMDebug`.
pub static TM_DEBUG: AtomicBool = AtomicBool::new(false);
pub static FEAT_RFP: AtomicBool = AtomicBool::new(true);
pub static FEAT_RAZOR: AtomicBool = AtomicBool::new(true);
pub static FEAT_PROBCUT: AtomicBool = AtomicBool::new(true);
pub static FEAT_LMR: AtomicBool = AtomicBool::new(true);
pub static FEAT_LMP: AtomicBool = AtomicBool::new(true);
pub static FEAT_FUTILITY: AtomicBool = AtomicBool::new(true);
pub static FEAT_SEE_PRUNE: AtomicBool = AtomicBool::new(true); // load-bearing: -17 Elo without
pub static FEAT_BAD_NOISY: AtomicBool = AtomicBool::new(true); // load-bearing: -26 Elo without
pub static FEAT_EXTENSIONS: AtomicBool = AtomicBool::new(true);
pub static FEAT_FH_BLEND: AtomicBool = AtomicBool::new(true); // gates fail-high score blending
pub static FEAT_IIR: AtomicBool = AtomicBool::new(true);
pub static FEAT_HINDSIGHT: AtomicBool = AtomicBool::new(true); // load-bearing: -18 Elo without
pub static FEAT_CORRECTION: AtomicBool = AtomicBool::new(true);
pub static FEAT_PVS: AtomicBool = AtomicBool::new(true);
pub static FEAT_TT_CUTOFF: AtomicBool = AtomicBool::new(true);
pub static FEAT_TT_NEARMISS: AtomicBool = AtomicBool::new(true);
pub static FEAT_TT_STORE: AtomicBool = AtomicBool::new(true);
// Static-eval cache: reuse TT-stored static_eval instead of calling NNUE.
// Ablate (NO_TT_STATIC_EVAL=1) to test whether skipping evals hurts more
// than it helps via deeper lazy-replay gaps (fatter threat/finny applies).
pub static FEAT_TT_STATIC_EVAL: AtomicBool = AtomicBool::new(true);
/// Saturation material tiebreak (issue #18). Deliberately NOT cleared by
/// `disable_all_features()`: it is an eval-correctness term, not a search
/// heuristic, and letting DISABLE_ALL switch it off would fold an eval change
/// into every pruning ablation.
pub static FEAT_SAT_TIEBREAK: AtomicBool = AtomicBool::new(true);
pub static FEAT_QS_CAPTURES: AtomicBool = AtomicBool::new(true); // false = QS returns eval immediately
pub static FEAT_SINGULAR: AtomicBool = AtomicBool::new(true); // singular extensions specifically
pub static FEAT_CUCKOO: AtomicBool = AtomicBool::new(true);
pub static FEAT_4D_HISTORY: AtomicBool = AtomicBool::new(true); // threat-aware 4D history indexing
// Diagnostic-only (env RFP_AUDIT=1): null-verify every RFP cutoff and count
// false positives per depth. NOT a play feature — costs NPS; bench/EPD use.
pub static RFP_AUDIT: AtomicBool = AtomicBool::new(false);

/// Disable all features (pure negamax + eval)
pub fn disable_all_features() {
    FEAT_NMP.store(false, Ordering::Relaxed); FEAT_RFP.store(false, Ordering::Relaxed);
    FEAT_RAZOR.store(false, Ordering::Relaxed);
    FEAT_PROBCUT.store(false, Ordering::Relaxed); FEAT_LMR.store(false, Ordering::Relaxed); FEAT_LMP.store(false, Ordering::Relaxed);
    FEAT_FUTILITY.store(false, Ordering::Relaxed); FEAT_SEE_PRUNE.store(false, Ordering::Relaxed);
    FEAT_BAD_NOISY.store(false, Ordering::Relaxed); FEAT_EXTENSIONS.store(false, Ordering::Relaxed); FEAT_FH_BLEND.store(false, Ordering::Relaxed);
    FEAT_IIR.store(false, Ordering::Relaxed); FEAT_HINDSIGHT.store(false, Ordering::Relaxed); FEAT_CORRECTION.store(false, Ordering::Relaxed);
    FEAT_PVS.store(false, Ordering::Relaxed); FEAT_TT_CUTOFF.store(false, Ordering::Relaxed); FEAT_TT_NEARMISS.store(false, Ordering::Relaxed);
    FEAT_TT_STORE.store(false, Ordering::Relaxed); FEAT_TT_STATIC_EVAL.store(false, Ordering::Relaxed);
    FEAT_QS_CAPTURES.store(false, Ordering::Relaxed);
    FEAT_SINGULAR.store(false, Ordering::Relaxed); FEAT_CUCKOO.store(false, Ordering::Relaxed);
    FEAT_4D_HISTORY.store(false, Ordering::Relaxed);
}

/// Enable all features (normal play)
#[allow(dead_code)]
pub fn enable_all_features() {
    FEAT_NMP.store(true, Ordering::Relaxed); FEAT_RFP.store(true, Ordering::Relaxed); FEAT_PROBCUT.store(true, Ordering::Relaxed);
    FEAT_LMR.store(true, Ordering::Relaxed); FEAT_LMP.store(true, Ordering::Relaxed);
    FEAT_FUTILITY.store(true, Ordering::Relaxed); FEAT_SEE_PRUNE.store(true, Ordering::Relaxed);
    FEAT_BAD_NOISY.store(true, Ordering::Relaxed); FEAT_EXTENSIONS.store(true, Ordering::Relaxed); FEAT_FH_BLEND.store(true, Ordering::Relaxed);
    FEAT_IIR.store(true, Ordering::Relaxed); FEAT_HINDSIGHT.store(true, Ordering::Relaxed); FEAT_CORRECTION.store(true, Ordering::Relaxed);
    FEAT_PVS.store(true, Ordering::Relaxed); FEAT_TT_CUTOFF.store(true, Ordering::Relaxed); FEAT_TT_NEARMISS.store(true, Ordering::Relaxed);
    FEAT_TT_STORE.store(true, Ordering::Relaxed); FEAT_TT_STATIC_EVAL.store(true, Ordering::Relaxed);
    FEAT_QS_CAPTURES.store(true, Ordering::Relaxed);
    FEAT_SINGULAR.store(true, Ordering::Relaxed); FEAT_CUCKOO.store(true, Ordering::Relaxed);
    FEAT_4D_HISTORY.store(true, Ordering::Relaxed);
}

// Correction history constants
// --- Saturation material tiebreak (issue #18) ---------------------------
// Ramp start, in SEE units: the measured knee is a 4-pawn imbalance, so the
// term is exactly zero for anything less lopsided than that.
const SAT_MAT_KNEE: i32 = 400;
// Ramp reaches full weight a queen's worth of material past the knee.
const SAT_MAT_FULL: i32 = 900;
// Weight per pawn (100 SEE units) at full ramp. Three times the measured
// -13 cp/pawn inversion, so ordering is monotone with margin while the term
// stays a tiebreak rather than a second material eval.
const SAT_TIEBREAK_W: i32 = 40;

const CORR_HIST_SIZE: usize = 16384;

/// The four correction-history tables. One instance is shared by every
/// search thread through an `Arc` (see `refresh_helper_common`), so all
/// threads train and read the same tables instead of each helper working
/// on a private copy of main's whose updates were thrown away at the end
/// of the search.
///
/// Storage is `AtomicI16`: every entry is clamped to ±CORR_HIST_LIMIT (1024),
/// which fits comfortably in `i16` and halves the shared L2/L3 footprint
/// (~1.57 MiB vs ~3.14 MiB).
///
/// Memory ordering: every entry is an independent counter that is read as a
/// whole value and written as a whole clamped value; no entry publishes any
/// other state, so `Relaxed` is the correct ordering on every target,
/// aarch64 included. Two threads updating one entry at once can lose a
/// gravity step; they can never produce an out-of-range value.
pub struct CorrTables {
    /// Pawn correction history: [stm][pawn_hash % size]
    pawn: Box<[[std::sync::atomic::AtomicI16; CORR_HIST_SIZE]; 2]>,
    /// Non-pawn correction history: [stm][color][nonpawn_hash % size]
    np: Box<[[[std::sync::atomic::AtomicI16; CORR_HIST_SIZE]; 2]; 2]>,
    /// Paired continuation correction: [prev_piece][prev_to][cur_piece][cur_to],
    /// go_piece 1-12 (slot 0 unused). Read/updated at ply-2 and ply-4 offsets.
    cont: Box<[[[[std::sync::atomic::AtomicI16; 64]; 13]; 64]; 13]>,
    /// Transition correction history: [stm][(hash(ply-1) ^ hash(ply)) % size]
    trans: Box<[[std::sync::atomic::AtomicI16; CORR_HIST_SIZE]; 2]>,
}

impl CorrTables {
    fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(CorrTables {
            pawn: alloc_zeroed_box(),
            np: alloc_zeroed_box(),
            cont: alloc_zeroed_box(),
            trans: alloc_zeroed_box(),
        })
    }

    /// Zero every table (ucinewgame). Shared, so one call clears for all threads.
    fn clear(&self) {
        for row in self.pawn.iter() { for e in row.iter() { e.store(0, Ordering::Relaxed); } }
        for mat in self.np.iter() { for row in mat.iter() { for e in row.iter() { e.store(0, Ordering::Relaxed); } } }
        for a in self.cont.iter() { for b in a.iter() { for c in b.iter() { for e in c.iter() { e.store(0, Ordering::Relaxed); } } } }
        for row in self.trans.iter() { for e in row.iter() { e.store(0, Ordering::Relaxed); } }
    }

    #[cfg(test)]
    fn assert_clear_for_test(&self) {
        for row in self.pawn.iter() { for e in row.iter() { assert_eq!(e.load(Ordering::Relaxed), 0, "pawn correction history was not cleared"); } }
        for mat in self.np.iter() { for row in mat.iter() { for e in row.iter() { assert_eq!(e.load(Ordering::Relaxed), 0, "non-pawn correction history was not cleared"); } } }
        for a in self.cont.iter() { for b in a.iter() { for c in b.iter() { for e in c.iter() { assert_eq!(e.load(Ordering::Relaxed), 0, "continuation correction history was not cleared"); } } } }
        for row in self.trans.iter() { for e in row.iter() { assert_eq!(e.load(Ordering::Relaxed), 0, "transition correction history was not cleared"); } }
    }
}
const CORR_HIST_LIMIT: i32 = 1024;    // Consensus (SF, Obsidian)


/// Search limits.
#[derive(Clone)]
pub struct SearchLimits {
    pub depth: i32,
    /// True when `depth` came from an explicit fixed-depth request. Clocked
    /// searches also carry a high depth ceiling, so `depth` alone cannot tell
    /// SMP whether helper voting is allowed.
    pub fixed_depth: bool,
    pub movetime: u64,    // milliseconds
    pub wtime: u64,
    pub btime: u64,
    pub winc: u64,
    pub binc: u64,
    pub movestogo: u32,
    pub nodes: u64,
    pub infinite: bool,
    /// Minimum think time to enforce on a movetime search. Normally 0 (pure
    /// movetime). Ponderhit fresh-searches set this to `inc - overhead` so
    /// they don't instant-emit on TT-cached positions (which would stockpile
    /// the clock on every move). See `search()`'s movetime branch.
    pub movetime_floor: u64,
    /// Minimum think time floor in clock-mode (`our_time > 0` branch). Set
    /// after a ponder MISS to prevent instant-emit from a polluted TT
    /// (predicted-line analysis leaked into move ordering) racing the main
    /// thread on positions where the correct move only stabilizes at depth
    /// 10+. Caller must cap this against time-pressure before passing it
    /// in (see uci.rs ponder-miss handling). Zero = no floor.
    pub min_think_ms: u64,
    /// Real remaining clock (ms) for the side to move, for the absolute forfeit
    /// guard on a `movetime` search. Set by the ponderhit fresh-search so the
    /// guard applies there too (start_time is reset to the ponderhit moment).
    /// 0 = no clock concept (plain `go movetime`/depth). See SearchInfo::abs_deadline.
    pub abs_clock: u64,
    /// Extra optimum budget (ms) paid out of the ponder bank: clock that
    /// earlier ponder hits saved against their planned budget. Always 0
    /// without pondering. See `PONDER_BANK_SPREAD` in uci.rs.
    pub tm_credit_ms: u64,
}

impl Default for SearchLimits {
    fn default() -> Self { Self::new() }
}

impl SearchLimits {
    pub fn new() -> Self {
        SearchLimits {
            // No explicit depth: iterate to the engine's own ceiling.
            depth: ROOT_DEPTH_MAX,
            fixed_depth: false,
            movetime: 0,
            wtime: 0,
            btime: 0,
            winc: 0,
            binc: 0,
            movestogo: 0,
            nodes: 0,
            infinite: false,
            movetime_floor: 0,
            min_think_ms: 0,
            abs_clock: 0,
            tm_credit_ms: 0,
        }
    }
}

/// Element-wise accumulation for one `PruneStats` field, so the merge below
/// can be generated instead of hand-listed. Implemented for the scalar counter
/// and, recursively, for arrays of counters, which covers every field shape the
/// struct uses ([u64; N] and [[u64; N]; M]).
trait StatField {
    fn stat_add(&mut self, other: &Self);
    /// Set every counter in the field to `v` (test support for the
    /// every-field-merged guard).
    #[cfg(test)]
    fn stat_fill(&mut self, v: u64);
    /// Sum of the field's counters, and how many there are.
    #[cfg(test)]
    fn stat_sum(&self) -> u64;
    #[cfg(test)]
    fn stat_cells(&self) -> usize;
}

impl StatField for u64 {
    #[inline]
    fn stat_add(&mut self, other: &Self) { *self += *other; }
    #[cfg(test)]
    fn stat_fill(&mut self, v: u64) { *self = v; }
    #[cfg(test)]
    fn stat_sum(&self) -> u64 { *self }
    #[cfg(test)]
    fn stat_cells(&self) -> usize { 1 }
}

impl<T: StatField, const N: usize> StatField for [T; N] {
    #[inline]
    fn stat_add(&mut self, other: &Self) {
        for i in 0..N { self[i].stat_add(&other[i]); }
    }
    #[cfg(test)]
    fn stat_fill(&mut self, v: u64) { for c in self.iter_mut() { c.stat_fill(v); } }
    #[cfg(test)]
    fn stat_sum(&self) -> u64 { self.iter().map(|c| c.stat_sum()).sum() }
    #[cfg(test)]
    fn stat_cells(&self) -> usize { self.iter().map(|c| c.stat_cells()).sum() }
}

/// Declares `PruneStats` and generates its merge from the same field list.
///
/// The bench aggregates 48 per-position `PruneStats` into one total, and that
/// used to be a hand-written list of `total += info.stats.field` lines. A field
/// missing from the list aggregated as 0 — indistinguishable from a code path
/// that never ran, which is the worst possible failure mode for a diagnostic
/// counter, and it had already happened once (ts_lmr_research read 0 in every
/// bench report that touched it, 2026-09-06). Generating the struct and
/// `merge_from` from one list makes that impossible: a counter can only exist
/// by being declared here, and declaring it here merges it.
macro_rules! prune_stats {
    ($($name:ident : $ty:ty),* $(,)?) => {
        /// Pruning counters for diagnostics.
        #[derive(Default)]
        pub struct PruneStats {
            $(pub $name: $ty,)*
        }

        impl PruneStats {
            /// Accumulate `other` into `self`, counter by counter. Plain
            /// addition, as the hand-written bench merge used — this changes
            /// how the totals are assembled, never what any counter means.
            pub fn merge_from(&mut self, other: &PruneStats) {
                $(self.$name.stat_add(&other.$name);)*
            }

            /// Every counter set to `v` — test support only.
            #[cfg(test)]
            fn filled_for_test(v: u64) -> PruneStats {
                let mut s = PruneStats::default();
                $(s.$name.stat_fill(v);)*
                s
            }

            /// (field name, sum of its counters, how many counters it has) for
            /// every field — test support only.
            #[cfg(test)]
            fn field_sums_for_test(&self) -> Vec<(&'static str, u64, usize)> {
                vec![$((stringify!($name), self.$name.stat_sum(), self.$name.stat_cells()),)*]
            }
        }
    };
}

prune_stats! {
    tt_probes: u64,
    tt_hits: u64,
    tt_cross_gen_hits: u64,
    tt_cross_gen_cutoffs: u64,
    tt_cutoffs: u64,
    tt_near_miss: u64,
    tt_bound_decays: u64,
    nmp_attempts: u64,
    nmp_cutoffs: u64,
    nmp_verify: u64,
    nmp_verify_fail: u64,
    rfp_cutoffs: u64,
    razor_attempts: u64,
    razor_cutoffs: u64,
    lmp_prunes: u64,
    futility_prunes: u64,
    see_prunes: u64,
    probcut_cutoffs: u64,
    lmr_searches: u64,
    singular_ext: u64,
    double_ext: u64,
    negative_ext: u64,
    multicut: u64,
    qnodes: u64,
    beta_cutoffs: u64,
    first_move_cutoffs: u64,
    // fh1 source split: [tt_move, noisy, quiet]
    cut_by_source: [u64; 3],
    first_cut_by_source: [u64; 3],
    // fh1 conditioned on TT-move presence: [no_tt, has_tt]
    cut_by_ttpresence: [u64; 2],
    first_cut_by_ttpresence: [u64; 2],
    // RFP-audit FP bucketed by corr-source spread (cp): [<8, 8-24, >=24]
    rfp_audit_var_attempts: [u64; 3],
    rfp_audit_var_fp: [u64; 3],
    cut_quiet_rank1: u64,
    cut_quiet_rank_sum: u64,
    // Fail-low node histogram, indexed
    // [depth band 0-2][margin band 0-3][quiet-count band 0-3]:
    // depth {<=4, 5-8, >=9}, margin {<50, 50-150, 150-300, >=300}cp,
    // quiets {0-2, 3-5, 6-9, 10+}. _nodes counts nodes, _quiets sums
    // quiets tried, _late sums max(quiets-2, 0) — the late-quiet tail a
    // margin-aware LMP could target. Measured 2026-07-27 and again on the
    // v10 net 2026-08-17: the tail at margin>=150 (the only safely prunable
    // part) is ~1% of all move-searches, so that idea is closed. Kept
    // because it is the standing measurement of fail-low node shape.
    b_probe_nodes: [[u64; 16]; 3],
    b_probe_quiets: [[u64; 16]; 3],
    b_probe_late: [[u64; 16]; 3],
    moves_searched: u64,
    // Move ordering quality: sum of move_count² at beta cutoff (lower = better ordering)
    cutoff_movecount_sq_sum: u64,
    cutoff_movecount_sum: u64,
    // RFP false-positive audit (diagnostic, env RFP_AUDIT=1). At each RFP
    // cutoff, additionally run an NMP-style null-move verification (same R
    // formula as real NMP) and count cutoffs the null search REJECTS
    // (null_score < beta), bucketed by remaining depth. Answers "is RFP's
    // expanded habitat cutting nodes a dynamic threat check would refuse?"
    // Behavior-preserving: the RFP cutoff is returned regardless.
    rfp_audit_attempts: [u64; 24],
    rfp_audit_fp: [u64; 24],
    // TREESTATS parity counters, for tree-shape comparison against an
    // instrumented SF build; dumped by the UCI `treestats` command in the same
    // line format that patch emits. Bucket 0 = qsearch;
    // interior nodes bucket by ENTRY depth min(31) — same convention both
    // sides so per-depth lines stay mutually consistent. Reset per `go`
    // (Coda's existing stats convention; harness dumps after each go).
    nodes_by_depth: [u64; 32],
    cuts_by_depth: [u64; 32],
    first_cuts_by_depth: [u64; 32],
    width_sum_by_depth: [u64; 32],
    width_cnt_by_depth: [u64; 32],
    ts_lmr_research: u64,
    ts_lmr_failhigh: u64,
    ts_asp_fail_low: u64,
    ts_asp_fail_high: u64,
}

/// Forced-move detection state (set by `detect_forced_move`).
/// Once a position is classified at the root, the result is sticky for the rest of
/// the search — both the verification's TT pollution and the result itself are
/// monotonic. `None` is the default; once `Weak` or `Strong` is observed, the TM
/// multiplier scales down accordingly.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ForcedState {
    None,
    /// Best alternative was within `TM_FORCED_MARGIN_WEAK` of TT score at depth ≥ 12.
    /// Multiplier reduces soft by ~37% (627/1000).
    Weak,
    /// Best alternative collapsed by ≥ `TM_FORCED_MARGIN_STRONG` at depth ≥ 8.
    /// Multiplier reduces soft by ~61% (386/1000).
    Strong,
}

/// Search state for one thread.
/// Stop-time snapshot of the dynamic-TM factor values, captured on the last
/// iteration that evaluated the factor product. TMDebug-gated diagnostics
/// only — never read by search logic.
#[derive(Default, Clone, Copy)]
struct TmDbg {
    stab: f64,
    fail_low: f64,
    forced: f64,
    subtree: f64,
    trend: f64,
    /// Best-move node fraction feeding the subtree factor; -1 when not computed.
    frac: f64,
    /// Post-ceiling factor product applied to soft_limit.
    product: f64,
    adjusted_soft: u64,
}

/// One completed main-thread iteration, recorded when `SearchInfo::iter_log` is Some.
#[derive(Clone, Copy, Debug)]
pub struct IterRecord {
    pub depth: i32,
    pub best_move: Move,
    pub score: i32,
    pub nodes: u64,
    pub time_ms: u64,
}

pub struct SearchInfo {
    pub nodes: u64,
    /// Interior Syzygy WDL probe hits this search, aggregated across SMP
    /// workers after collection. Cosmetic — surfaced in the UCI `tbhits`
    /// field so TB usage is observable. Root TB-move hits are reported
    /// separately at their own info lines.
    pub tb_hits: u64,
    pub global_nodes: std::sync::Arc<AtomicU64>,  // aggregate nodes across SMP threads
    /// Cross-thread best-move-changes, PER THREAD (concept from SF). Thread `i` writes
    /// slot `i` on a root best-move change; main reads+sums+resets per ID
    /// iteration for the instability TM factor. A PER-THREAD array (not one
    /// shared counter) so hundreds of TCEC-scale threads don't contend a single
    /// cache line — writes are rare (≤ once/iteration/thread) so the packed
    /// array's adjacent-slot false-sharing is negligible. Shared Arc like
    /// global_nodes; re-shared each `go`.
    pub thread_bmc: std::sync::Arc<[AtomicU32; 256]>,
    /// Thread count for the current search (1 for the single-thread path). Set
    /// by search_smp; gates the cross-thread instability factor to Threads>1.
    pub num_threads: usize,
    /// Last per-thread node count flushed into global_nodes (delta flushing).
    /// Cell because should_stop takes &self.
    last_flushed_nodes: std::cell::Cell<u64>,
    pub silent: bool,  // suppress UCI output (for datagen)
    /// When Some, the main ID loop appends one record per completed iteration
    /// (`coda epd` uses it to report the depth a solution was first found).
    pub iter_log: Option<Vec<IterRecord>>,
    /// SMP defers search-end output until helpers have been collected and the
    /// winning thread and aggregate counters are final.
    defer_final_info: bool,
    pub stats: PruneStats,
    // Eval-path decomposition counters.
    // `stats_tt_static_eval_hits` counts nodes where we used the TT's
    // cached static_eval and did NOT call NNUE. The NNUE counters live on
    // `nnue_acc` (full rebuilds vs incremental updates vs computed skips).
    pub stats_tt_static_eval_hits: u64,
    /// True while inside an RFP_AUDIT verification subtree — suppresses
    /// nested audits (each audited cutoff would otherwise spawn audits at
    /// every RFP cutoff inside its own verification, compounding cost).
    pub rfp_audit_active: bool,
    pub tt: std::sync::Arc<TT>,  // shared across Lazy SMP threads
    pub history: Box<History>,
    /// Continuation history, shared by all threads of a search.
    pub cont: std::sync::Arc<crate::movepicker::ContHist>,
    pub stop: std::sync::Arc<AtomicBool>,  // shared stop flag
    /// EXTERNAL stop flag: set ONLY by the UCI
    /// thread on `stop`/`quit`/abandon (uci.rs shares its external_stop
    /// Arc here). Distinct from `stop`, which the search itself also sets
    /// internally (e.g. to halt helpers during the stockpile-floor sleep)
    /// — so `stop` cannot be used to detect a GUI interrupt once the
    /// search has set it. Polled by the stockpile-floor sleep loop so a
    /// GUI `stop`/`quit` interrupts the wait (on the ponderhit
    /// fresh-search path the floor can be large). Defaults to a fresh
    /// Arc (never set) for non-UCI callers (bench/datagen/epd), which
    /// preserves their behavior exactly.
    pub external_stop: std::sync::Arc<AtomicBool>,
    pub start_time: Instant,
    pub time_limit: u64,  // ms
    pub max_depth: i32,
    pub max_nodes: u64,
    pub move_overhead: u64, // ms
    // Dynamic time management state
    tm_prev_best: Move,
    /// This thread's own best root move from its most recent root search
    /// (including aspiration re-searches), searched first at the root next time. The shared TT's root entry can
    /// be overwritten by another thread's search (Lazy SMP), which would
    /// otherwise reorder this thread's root by someone else's result.
    root_prev_best: Move,
    tm_prev_score: i32,
    tm_best_stable: i32,
    /// Cumulative count of aspiration fail-lows in the current search.
    /// Reset at search start. Consumed by the fail-low TM factor
    /// `1.0 + 0.34 * min(2, asp_fail_low)`, applied to both the opt and hard
    /// windows as a smooth ramp rather than a threshold.
    tm_asp_fail_low: u32,
    /// Cumulative count of aspiration fail-highs in the current search.
    /// Currently diagnostic-only; not used by TM yet (asymmetric vs
    /// fail-low because fail-high means we found a BETTER move than
    /// expected — already captured by score_factor's upward sense).
    tm_asp_fail_high: u32,
    /// Cumulative count of root best-move changes between iterations,
    /// reset at search start. DIAGNOSTIC-ONLY (TMDebug output) — the upward
    /// multiplier it once drove was dropped. A candidate for re-use as an
    /// SF-style within-iteration instability factor.
    tm_best_move_changes: u32,
    /// Forced-move detection state. Set after an ID iteration
    /// at the root when `detect_forced_move` finds that excluding the current best
    /// move collapses the alternative score by a meaningful margin. Sticky once
    /// set — verification only fires while state == None and depth ≥ 8. Drives a
    /// downward multiplier in the TM scale; this is the position-intrinsic signal
    /// Coda was missing (every other signal is search-progress-derived).
    tm_forced_state: ForcedState,
    tm_has_data: bool,
    /// Best score of the PREVIOUS `go` (our-side-to-move, so consecutive
    /// searches are sign-comparable). Persists across `go` commands and is
    /// reset only on ucinewgame; sentinel `i32::MIN` means "no previous move".
    /// Feeds the cross-MOVE score-trend TM term (game-horizon deterioration),
    /// distinct from `tm_prev_score` which is within-search iteration trend.
    pub(crate) tm_cross_prev_score: i32,
    /// Reply prediction from the previous PLAYED-move search: the hash of the
    /// position after our move (`tm_predicted_from`) and the opponent reply
    /// our PV expected there (`tm_predicted_reply`, NO_MOVE = none). Persists
    /// across `go`; cleared on ucinewgame. Feeds the surprise TM term.
    pub(crate) tm_predicted_from: u64,
    pub(crate) tm_predicted_reply: Move,
    /// This search's root was reached by an unpredicted reply (surprise term).
    tm_surprise: bool,
    /// Set by `search()` when this search produced a played game move (same
    /// gate as the cross-move score publish) — `search_smp` then publishes the
    /// reply prediction from the final (post-SMP-selection) PV.
    tm_publish_prediction: bool,
    soft_limit: u64,  // ms — can be extended/shortened dynamically
    hard_limit: u64,  // ms — absolute maximum
    /// Minimum think time per move: the increment we're about to gain, minus
    /// move overhead. Floors the dynamically-scaled soft limit so stability
    /// cuts in stable endgames can't push think time below the increment,
    /// which would grow the clock instead of spending it (stockpile). 0 when
    /// there is no increment.
    soft_floor: u64,
    /// True when our increment is exactly zero (3+0, 60+0, 180+0, 40/15).
    ///
    /// Test the increment directly, NOT `soft_floor == 0`: at 10+0.1 the
    /// increment equals the move overhead, so soft_floor lands on 0 by
    /// coincidence and the looser form silently disables the forced-move
    /// detector at short TCs — worth about 3 Elo, for reasons unrelated to
    /// no-increment play.
    tm_no_inc: bool,
    /// Absolute max time we will ever spend on a single move, computed as 60%
    /// of our_clock. A single max-bank ceiling rather than a separate cap on
    /// hard; the TM factors multiply soft up against this.
    tm_max_time: u64,
    /// Our increment (ms) for the current search — feeds the low-increment
    /// multiplier ceiling. 0 when there is no increment.
    tm_our_inc: u64,
    /// Our remaining clock (ms, post-overhead) for the current search — feeds
    /// the inc-relative-to-budget ceiling discriminator.
    tm_time_left: u64,
    /// Behind-on-clock damp applied to this search's optimum (1.0 = neutral).
    /// Diagnostic only — read by the TMDebug summary line.
    tm_behind_dbg: f64,
    /// Per-root-move node counts for node-based time management. The fifth
    /// bucket distinguishes ordinary moves from the four promotion choices.
    /// Reset each search.
    root_move_nodes: Box<[u64; ROOT_MOVE_TABLE_SIZE]>,
    /// Ponderhit: shared atomic time limit (ms). 0 = ponder mode (infinite).
    /// Set by UCI thread on ponderhit to switch from infinite to timed search.
    pub ponderhit_time: std::sync::Arc<AtomicU64>,
    /// Ponderhit: shared atomic soft deadline (absolute ms since start_time).
    /// 0 = unset. Written by UCI thread on ponderhit; read by the ID loop to
    /// enable dynamic TM post-ponderhit (so stable positions don't burn the
    /// full hard deadline at deep iterations).
    pub ponderhit_soft: std::sync::Arc<AtomicU64>,
    /// Ponderhit: the length of the post-hit think SLICE (relative duration
    /// in ms) — the whole budget the move gets once the hit lands, i.e.
    /// intended soft minus the credited ponder, floored at
    /// `MIN_POST_PONDERHIT_MS` and capped at hard. Read by `should_stop` as
    /// the width of the mid-iteration soft band, and by the fail-low
    /// extension for the same purpose.
    ///
    /// This is NOT the anti-stockpile floor — that is `ponderhit_stockpile`.
    /// The two were one field, and because the soft deadline is
    /// `elapsed + slice`, the arming block's `soft_floor = slice` made
    /// soft_floor and soft_limit structurally equal for every ponder length;
    /// a settled position (factor product below 1.0) then broke the ID loop
    /// early and slept out the remainder, spending the same clock on strictly
    /// less search.
    pub ponderhit_floor: std::sync::Arc<AtomicU64>,
    /// Ponderhit: the ANTI-STOCKPILE floor (relative duration in ms) for the
    /// post-hit search — `compute_tm_budgets`' small `soft_floor`, which the
    /// ponderhit handler previously computed and discarded. Deliberately tiny
    /// so the end-of-search stockpile sleep is a no-op unless the ID loop
    /// finished almost instantly (the case the sleep exists for: instant
    /// emits growing the clock instead of spending it).
    ///
    /// Published with the rest of the deadline group (Relaxed store before
    /// the hard `ponderhit_time` Release store; readers Acquire hard first).
    pub ponderhit_stockpile: std::sync::Arc<AtomicU64>,
    /// FL-EXT v2: the INTENDED FULL soft budget (duration ms, from-go-ponder
    /// frame) this move would get on a plain `go`. Stored by the ponderhit
    /// handler with the deadline group; read by the fail-low extension to
    /// inflate the optimum by the same capped fail-low factor the plain-`go`
    /// path uses (soft x the factor, with the event count capped).
    pub ponderhit_isoft: std::sync::Arc<AtomicU64>,
    /// FL-EXT v3: MAIN thread's "root fail-low unresolved in the
    /// post-hit frame" state (armed at any root depth, and independently of
    /// the `ph_fl_extensions` deadline-inflation budget — it is a safety
    /// guard, not a spend). While true, should_stop suspends the
    /// mid-iteration soft band (hard + abs still bind): a
    /// root fail-low revokes the optimum stop entirely; only maximum time
    /// bounds the re-think (the >1s tail source; a soft multiple cannot
    /// reach it: STC intended-soft x1.68 ~ 340ms). Written ONLY by the main
    /// thread (helpers' aspiration state must not clobber it) but SHARED to
    /// helpers so they ride along instead of tripping the shared stop at
    /// the stale band.
    pub ph_fl_active: std::sync::Arc<AtomicBool>,
    /// Time-management baseline: elapsed-ms at which the soft budget starts
    /// counting. 0 for normal `go` (TM starts at search start). Set to the
    /// elapsed-at-ponderhit value when post-ponderhit dynamic TM kicks in,
    /// so soft/floor are interpreted as durations from the ponderhit moment
    /// rather than from the original `go ponder` start.
    pub tm_baseline: u64,
    /// ABSOLUTE forfeit-guard deadline (ms since start_time). Hard ceiling that
    /// makes flagging structurally impossible: the search is force-stopped once
    /// `elapsed >= abs_deadline`, with NO grace and NO ponder exception. Set to
    /// `our_time - overhead - margin` when a real clock is present (0 = disabled,
    /// e.g. movetime/depth/infinite searches). This is independent of the soft/
    /// hard TM budget — it's the last line of defence against search overrun
    /// (iteration overflow, ponder accounting, thread startup, clock lag) that
    /// the fractional `hard` cap can't prevent at low clock. The rule it
    /// enforces is "never forfeit with time on the clock".
    pub abs_deadline: u64,
    /// ABSOLUTE forfeit-guard deadline for the IN-FLIGHT post-ponderhit search
    /// (ms since start_time; 0 = unset). Shared atomic counterpart of
    /// `abs_deadline` for the path where the ponder search keeps running
    /// through a ponderhit (the plain-field guard is only armed by
    /// `start_search`, which that path never re-enters — the loss55
    /// forfeit-class gap). Published by the UCI ponderhit handler as part of
    /// the A1 deadline group (stored Relaxed BEFORE the hard `ponderhit_time`
    /// Release store; readers Acquire hard first) and enforced by
    /// `should_stop` with NO grace.
    pub ponderhit_abs: std::sync::Arc<AtomicU64>,
    /// Root aspiration fail-low state (shared atomic). Set true by the main
    /// ID loop when a root aspiration search fails low, cleared when the
    /// widening re-search resolves inside the window. Read by the UCI thread
    /// at ponderhit to REVOKE the instant reply (SF fail-low
    /// pattern: spend extra time exactly when the pondered conclusion
    /// destabilized). Relaxed ordering is correct: an independent bool gate
    /// with no data-dependency on other shared state — a stale `true` blocks
    /// an instant reply (safe/conservative); a stale `false` is the same
    /// benign race SF's async time check has.
    pub root_fail_low: std::sync::Arc<AtomicBool>,
    /// Completed search depth (shared atomic). Updated by search thread after
    /// each completed iteration. Read by UCI thread on ponderhit to scale budget.
    /// Also the publish flag for the (depth, stability) pair: stored LAST with
    /// Release, after `ponder_stability`, and loaded FIRST with Acquire.
    pub ponder_depth: std::sync::Arc<AtomicU64>,
    /// FL-EXT: count of fail-low deadline extensions granted in THIS post-hit
    /// search (main thread only writes; capped at PH_FL_MAX_EXTENSIONS).
    /// Plain field — never shared; helpers' copies stay 0 (silent-gated).
    pub ph_fl_extensions: u32,
    /// Best-move stability of the (ponder) search (shared atomic; mirrors
    /// tm_best_stable, which is tracked on EVERY iteration including pure
    /// ponder). Read by the UCI thread at ponderhit: the instant-reply gate
    /// scales its elapsed-vs-soft threshold by the SAME stability table the
    /// dynamic TM uses (SF arms stopOnPonderhit against its instability-
    /// inflated optimum — an unstable-but-deep ponder must NOT instant-emit).
    /// Published from the SAME iteration as `ponder_depth` and before it
    /// (Relaxed store, Release store on depth) — the two are consumed as a
    /// pair and a stability lagging its depth by one iteration is unsafe.
    pub ponder_stability: std::sync::Arc<AtomicU64>,
    pub sel_depth: i32,
    pub last_score: i32,
    /// Root side-to-move (was used for contempt; retained for potential future use)
    pub root_stm: u8,
    /// Per-depth cumulative node counts (for EBF calculation in bench)
    pub depth_nodes: [u64; MAX_PLY + 1],
    pub completed_depth: i32,
    /// Current ID iteration's target (root) depth, set at the top of each
    /// iteration in both ID loops. Visible at every node so depth-dependent
    /// formulas adjust by the OVERALL search depth (= the time control's
    /// reach), giving a single tunable set that self-adapts STC<->LTC instead
    /// of two constant sets.
    pub root_depth: i32,
    /// Set once per completed ID iteration: the root score says the game is
    /// decided and the search is deep enough for that score to be trusted.
    /// Read at interior nodes to suppress positive singular extensions.
    pub root_decided: bool,
    /// TMDebug-only stop-time snapshot of the dynamic-TM factors (see TmDbg).
    tm_dbg: TmDbg,
    /// Line-trace forensics (CODA_TRACE_LINE env): zobrist hashes of the
    /// positions along a target line from the root, and the line's moves.
    /// Empty (= disabled, zero hot-path cost beyond one is_empty check) unless
    /// the env var is set. When a search node's hash matches trace_hashes[ply],
    /// hooks log which pruning gate discards trace_line_mv[ply], to stderr.
    pub trace_hashes: Vec<u64>,
    pub trace_line_mv: Vec<Move>,
    /// Ply barrier for NMP verification: prevents NMP from re-triggering
    /// inside its own verification subtree (all peers: Alexandria,
    /// Stormphrax use nmpMinPly / nmp_min_ply). Default 0 = no barrier.
    pub nmp_min_ply: i32,
    /// Triangular PV table
    pub pv_table: [[Move; MAX_PLY + 1]; MAX_PLY + 1],
    pub pv_len: [usize; MAX_PLY + 1],
    /// MultiPV: number of top root lines to report (analysis only). Default 1.
    pub multipv: usize,
    /// Root moves banned from the current search (MultiPV secondary lines).
    /// Empty except during a MultiPV>1 secondary search, so single-PV play is
    /// byte-identical.
    pub root_ban: Vec<Move>,
    /// UCI `go searchmoves`: when non-empty, the root searches only these
    /// moves (main thread and helpers alike). Set on every `go`, so it never
    /// leaks into the next search.
    pub root_allow: Vec<Move>,
    static_evals: [i32; MAX_PLY + 1],
    /// Checkers handed from parent to child: slot `ply` holds the hash of the
    /// position the parent reached at that ply and its checker set, which the
    /// parent computes anyway (`gives_check`). The child reuses it only on an
    /// exact hash match, so a null-move child, a position the parent never
    /// wrote, or a stale slot falls back to `Board::checkers`.
    checkers_hint: [(u64, Bitboard); MAX_PLY + 1],
    /// Raw (halfmove-independent, uncorrected) static eval handed from parent
    /// to child, same contract as `checkers_hint`: slot `ply` holds the hash of
    /// the position and the value `info.eval` returned for it. Child-eval LMR
    /// evaluates the child before choosing its reduction; the child then reuses
    /// that value instead of paying for a second NNUE evaluation.
    eval_hint: [(u64, i32); MAX_PLY + 1],
    /// Per-ply tt_pv, so a child can inherit its parent's PV-region flag.
    tt_pv_stack: [bool; MAX_PLY + 1],
    /// LMR reduction applied at each ply (for hindsight reduction gating)
    reductions: [i32; MAX_PLY + 1],
    /// Excluded move for singular extension verification search (always NoMove when disabled)
    pub excluded_move: [Move; MAX_PLY + 1],
    /// Double extension counter — propagated from parent, capped to prevent search explosion
    double_ext_count: [i32; MAX_PLY + 1],
    /// Per-ply beta-cutoff counter (SF cutoffCnt). Incremented at the fail-high
    /// site; each node clears its GRANDCHILD slot on entry so
    /// `cutoff_count[ply+1]` reflects only fail-highs under this node's own
    /// subtree. Read in LMR: a child ply that keeps failing high means
    /// refutations come easy there — reduce late moves more. +4 padding
    /// allows unconditional ply+2 indexing.
    cutoff_count: [i32; MAX_PLY + 4],
    /// Per-ply moved piece (go_piece index 1-12, 0=none). Set before make_move.
    /// Used for correct cont hist lookups at ply-2+ (avoids stale board.piece_at).
    moved_piece_stack: [u8; MAX_PLY + 1],
    /// Per-ply move destination square. Used alongside moved_piece_stack.
    moved_to_stack: [u8; MAX_PLY + 1],
    /// Pawn history: [pawn_hash & (PAWN_HIST_SIZE - 1)][piece 1-12][to_square] (slot 0 unused)
    pawn_hist: Box<[[[i16; 64]; 13]; PAWN_HIST_SIZE]>,
    /// Correction-history tables, shared by all threads of a search.
    corr: std::sync::Arc<CorrTables>,
    pub nnue_net: Option<std::sync::Arc<crate::nnue::NNUENet>>,
    /// Where the loaded net came from: its file path, or None for the
    /// embedded net. Lets `SharedWeights` reload it under the new setting.
    pub nnue_source: Option<String>,
    pub nnue_acc: Option<crate::nnue::NNUEAccumulator>,
    pub threat_stack: crate::threat_accum::ThreatStack,
    /// Syzygy tablebases (shared, read-only). Interior WDL probes in search.
    pub syzygy: Option<std::sync::Arc<crate::tb::SyzygyTB>>,
    /// Min depth at which to probe Syzygy WDL when at the maximum loaded
    /// piece count (SF `SyzygyProbeDepth`). Below the max piece count we
    /// always probe regardless of depth. UCI option `SyzygyProbeDepth`.
    ///
    /// Default 1. The earlier default of 4 rested on a local RR (5-man, STC,
    /// no-adjudication) measuring =4 over =1 at +2.0 Elo, LOS 92.2%, N=10000
    /// — 1.4 sigma. Two SPRTs on TB-holding workers then split by clock:
    ///   STC 10+0.1, N=154378: -0.08 +- 0.86, H0 — flat, not a regression.
    ///   LTC 40+0.4, N= 75694: +1.54 +- 1.14, H1 — passed.
    /// The STC leg measures the same regime as the old RR at 15x the sample
    /// and finds nothing, so the two agree that the effect is invisible at a
    /// fast clock; the LTC leg is the first measurement positioned to see it.
    ///
    /// Why the gate cost accuracy rather than merely time: the trigger is
    /// REMAINING depth, so a deeper search creates proportionally MORE nodes
    /// inside the gated region, and the error does not converge. Measured on
    /// 1780 six-man tablebase-drawn positions with 5-man tables mounted, the
    /// exact score was returned for 47.8% at =4 against 77.1% at =1.
    ///
    /// The cost is narrower than raw NPS suggests: the probe condition
    /// short-circuits on piece count before consulting this gate, so outside
    /// TB range the setting is inert. Inside it, table hits terminate
    /// subtrees — the same positions reached median depth 31 at =1 against
    /// 24 at =4, despite the lower node rate.
    pub tb_probe_depth: i32,
}

impl SearchInfo {
    pub fn new(tt_mb: usize) -> Self {
        Self::new_with_tt(std::sync::Arc::new(TT::new(tt_mb)))
    }

    /// Construct a SearchInfo with a pre-existing shared TT. Used by helper
    /// threads to avoid allocating a throwaway 1 MB TT (which prints a
    /// misleading "TT 1 MB" info string before the shared TT is swapped in).
    pub fn new_with_tt(tt: std::sync::Arc<TT>) -> Self {
        SearchInfo {
            nodes: 0,
            tb_hits: 0,
            global_nodes: std::sync::Arc::new(AtomicU64::new(0)),
            thread_bmc: std::sync::Arc::new(std::array::from_fn(|_| AtomicU32::new(0))),
            num_threads: 1,
            last_flushed_nodes: std::cell::Cell::new(0),
            silent: false,
            iter_log: None,
            defer_final_info: false,
            stats: PruneStats::default(),
            stats_tt_static_eval_hits: 0,
            tt,
            history: alloc_zeroed_box(),
            cont: crate::movepicker::ContHist::shared_zeroed(),
            stop: std::sync::Arc::new(AtomicBool::new(false)),
            external_stop: std::sync::Arc::new(AtomicBool::new(false)),
            start_time: Instant::now(),
            time_limit: 0,
            max_depth: ROOT_DEPTH_MAX,
            max_nodes: 0,
            move_overhead: 100,
            tm_prev_best: NO_MOVE,
            root_prev_best: NO_MOVE,
            tm_best_move_changes: 0,
            tm_forced_state: ForcedState::None,
            tm_prev_score: 0,
            tm_best_stable: 0,
            tm_asp_fail_low: 0,
            tm_asp_fail_high: 0,
            tm_has_data: false,
            tm_cross_prev_score: i32::MIN,
            tm_predicted_from: 0,
            tm_predicted_reply: NO_MOVE,
            tm_surprise: false,
            tm_publish_prediction: false,
            soft_limit: 0,
            hard_limit: 0,
            soft_floor: 0,
            tm_no_inc: false,
            tm_max_time: 0,
            tm_our_inc: 0,
            tm_time_left: 0,
            tm_behind_dbg: 1.0,
            root_move_nodes: alloc_zeroed_box(),
            ponderhit_time: std::sync::Arc::new(AtomicU64::new(0)),
            ponderhit_soft: std::sync::Arc::new(AtomicU64::new(0)),
            ponderhit_floor: std::sync::Arc::new(AtomicU64::new(0)),
            ponderhit_stockpile: std::sync::Arc::new(AtomicU64::new(0)),
            ponderhit_isoft: std::sync::Arc::new(AtomicU64::new(0)),
            ph_fl_active: std::sync::Arc::new(AtomicBool::new(false)),
            tm_baseline: 0,
            abs_deadline: 0,
            ponderhit_abs: std::sync::Arc::new(AtomicU64::new(0)),
            root_fail_low: std::sync::Arc::new(AtomicBool::new(false)),
            ponder_depth: std::sync::Arc::new(AtomicU64::new(0)),
            ph_fl_extensions: 0,
            ponder_stability: std::sync::Arc::new(AtomicU64::new(0)),
            sel_depth: 0,
            last_score: 0,
            root_stm: WHITE,
            depth_nodes: [0; MAX_PLY + 1],
            completed_depth: 0,
            root_depth: 0,
            root_decided: false,
            tm_dbg: TmDbg::default(),
            trace_hashes: Vec::new(),
            trace_line_mv: Vec::new(),
            nmp_min_ply: 0,
            static_evals: [0; MAX_PLY + 1],
            checkers_hint: [(0, 0); MAX_PLY + 1],
            eval_hint: [(0, 0); MAX_PLY + 1],
            tt_pv_stack: [false; MAX_PLY + 1],
            reductions: [0; MAX_PLY + 1],
            excluded_move: [NO_MOVE; MAX_PLY + 1],
            double_ext_count: [0; MAX_PLY + 1],
            cutoff_count: [0; MAX_PLY + 4],
            moved_piece_stack: [0; MAX_PLY + 1],
            moved_to_stack: [0; MAX_PLY + 1],
            pv_table: [[NO_MOVE; MAX_PLY + 1]; MAX_PLY + 1],
            pv_len: [0; MAX_PLY + 1],
            multipv: 1,
            root_ban: Vec::new(),
            root_allow: Vec::new(),
            pawn_hist: alloc_zeroed_box(),
            corr: CorrTables::new(),
            nnue_net: None,
            nnue_source: None,
            nnue_acc: None,
            threat_stack: crate::threat_accum::ThreatStack::new(768), // max v9 accum size
            syzygy: None,
            tb_probe_depth: 1,
            rfp_audit_active: false,
        }
    }

    /// Create a placeholder SearchInfo sharing TT, stop flag, and NNUE net.
    /// Used by UCI loop while the real SearchInfo is in the search thread.
    pub fn new_with_shared(
        stop: std::sync::Arc<AtomicBool>,
        tt: std::sync::Arc<crate::tt::TT>,
        nnue_net: Option<std::sync::Arc<crate::nnue::NNUENet>>,
    ) -> Self {
        // Use the shared TT directly — avoids allocating a throwaway 1 MB
        // TT and the misleading "TT 1 MB" info string that prints before
        // the swap. Same pattern as create_helper_info.
        let mut si = Self::new_with_tt(tt);
        si.stop = stop;
        si.nnue_net = nnue_net;
        si
    }

    /// Load an NNUE network.
    pub fn load_nnue(&mut self, path: &str) -> Result<(), String> {
        let net = crate::nnue::NNUENet::load(path)?;
        let acc = crate::nnue::NNUEAccumulator::new(net.hidden_size);
        // Activate threat stack if net has threat features.
        //
        // Reset unconditionally first, then activate only if the new net needs
        // it. Touching threat_stack only inside the `has_threats` branch leaks
        // state across a net swap: going from a threats net to one without,
        // the stack stays `active=true` and search runs threat computation
        // against a net that never consumes it.
        self.threat_stack = crate::threat_accum::ThreatStack::new(net.hidden_size);
        if net.has_threats {
            self.threat_stack.active = true;
        }
        self.nnue_net = Some(std::sync::Arc::new(net));
        self.nnue_acc = Some(acc);
        self.nnue_source = Some(path.to_string());
        Ok(())
    }

    /// Auto-discover NNUE net. Single source of truth for all code paths (UCI, bench, etc).
    /// Priority: embedded (fat binary) > net.nnue on disk > net.txt filename discovery.
    /// Returns true if a net was loaded.
    pub fn auto_discover_nnue(&mut self) -> bool {
        // 1. Embedded net (compiled in via CODA_EVALFILE env var during build)
        #[cfg(feature = "embedded-net")]
        {
            static EMBEDDED_NET: &[u8] = include_bytes!(env!("CODA_EVALFILE"));
            match crate::nnue::NNUENet::load_from_bytes(EMBEDDED_NET) {
                Ok(net) => {
                    let acc = crate::nnue::NNUEAccumulator::new(net.hidden_size);
                    if net.has_threats {
                        self.threat_stack = crate::threat_accum::ThreatStack::new(net.hidden_size);
                        self.threat_stack.active = true;
                    }
                    self.nnue_net = Some(std::sync::Arc::new(net));
                    self.nnue_acc = Some(acc);
                    self.nnue_source = None;
                    return true;
                }
                Err(e) => {
                    eprintln!("WARNING: embedded NNUE corrupt: {}", e);
                }
            }
        }

        // 2. net.nnue in exe dir or CWD
        let net_nnue_paths = [
            std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("net.nnue"))),
            Some(std::path::PathBuf::from("net.nnue")),
        ];
        for path in net_nnue_paths.iter().flatten() {
            if path.exists() {
                if let Ok(()) = self.load_nnue(path.to_str().unwrap()) {
                    return true;
                }
            }
        }

        // 3. net.txt discovery (extract filename from URL)
        let net_txt_paths = [
            std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("net.txt"))),
            Some(std::path::PathBuf::from("net.txt")),
        ];
        for path in net_txt_paths.iter().flatten() {
            if path.exists() {
                if let Ok(contents) = std::fs::read_to_string(path) {
                    let url = contents.trim();
                    if let Some(fname) = url.rsplit('/').next() {
                        let net_dir = path.parent().unwrap_or(std::path::Path::new("."));
                        let net_path = net_dir.join(fname);
                        if net_path.exists() {
                            if let Ok(()) = self.load_nnue(net_path.to_str().unwrap()) {
                                return true;
                            }
                        }
                    }
                }
            }
        }

        false
    }

    fn should_stop(&self) -> bool {
        if self.stop.load(Ordering::Relaxed) {
            return true;
        }
        // Flush local node count to global counter every 4096 nodes. Track the
        // DELTA rather than adding a flat 4096: should_stop can be re-invoked
        // from ID-loop sites while the count rests on a boundary, and a flat
        // add double-counts there.
        if self.nodes & 4095 == 0 && self.nodes > self.last_flushed_nodes.get() {
            self.global_nodes.fetch_add(self.nodes - self.last_flushed_nodes.get(), Ordering::Relaxed);
            self.last_flushed_nodes.set(self.nodes);
        }
        // SMP-correct node-limit gate: helpers don't get max_nodes propagated
        // (helper init at clone_for_helper leaves max_nodes=0), and main's
        // per-thread `self.nodes` excludes helper contributions. Both effects
        // made `go nodes N` overshoot by ~N*T at T threads. Check global
        // counter so all threads stop together; up to T*4096 unflushed nodes
        // of slack is acceptable.
        // Include this thread's UNFLUSHED local delta, not just the
        // 4096-granular global counter. Checking the global alone lets
        // `go nodes N` overshoot by up to 4095 nodes — +23% at N=10000, which
        // is enough to inflate fixed-node results against an engine that
        // enforces the limit exactly. Helpers still contribute at flush
        // granularity (the bounded slack above); the main thread, which is the
        // one that matters for T=1 fixed-node testing, is node-exact. Zero
        // cost unless max_nodes > 0.
        if self.max_nodes > 0
            && self.global_nodes.load(Ordering::Relaxed)
                + (self.nodes - self.last_flushed_nodes.get())
                >= self.max_nodes
        {
            // Set the shared stop flag (like the time branches below) so
            // ancestors abort their epilogues instead of storing partial
            // best_score/best_move to the TT and firing fake history bonuses,
            // and so helper threads see the limit too. Without this, `go nodes`
            // returned 0 up the tree while nodes completed their TT/history
            // stores at full claimed depth (persisting across the game).
            self.stop.store(true, Ordering::Relaxed);
            return true;
        }
        // Check time every 4096 nodes
        if self.nodes & 4095 == 0 {
            let elapsed = self.start_time.elapsed().as_millis() as u64;
            // ABSOLUTE forfeit guard — checked FIRST, with NO grace and NO
            // ponder exception. Makes flagging impossible regardless of what the
            // soft/hard budget, ponder accounting, or iteration overflow do.
            if self.abs_deadline > 0 && elapsed >= self.abs_deadline {
                self.stop.store(true, Ordering::Relaxed);
                return true;
            }
            // For ponderhit: allow a grace period beyond the deadline so the
            // current iteration can finish cleanly. But hard-stop if the grace
            // period expires to prevent time loss. The ID loop also checks the
            // deadline (without grace) between iterations to prevent starting
            // new iterations after the budget expires.
            // A1 publish protocol: ponderhit_time (hard) is the publish
            // flag for the deadline trio — always loaded with Acquire.
            // (Only hard is consumed here, but uniform Acquire keeps every
            // reader on the protocol.)
            let ph_time = self.ponderhit_time.load(Ordering::Acquire);
            let effective_limit = if ph_time > 0 {
                // P2(b) — ABSOLUTE forfeit guard for the in-flight
                // post-ponderhit search (loss55 class: only the wait-loop
                // fresh-search path used to arm abs_deadline; the in-flight
                // path had no guarantee at all). NO grace. Published with
                // the deadline group (Relaxed store before the hard Release;
                // hard observed non-zero above ⇒ this value is coherent).
                let ph_abs = self.ponderhit_abs.load(Ordering::Relaxed);
                if ph_abs > 0 && elapsed >= ph_abs {
                    self.stop.store(true, Ordering::Relaxed);
                    return true;
                }
                // P2(a) — mid-iteration SOFT enforcement, 2×-band only. The
                // normal band (up to one post-hit slice past the soft
                // deadline) is deliberately NOT soft-stopped mid-iteration —
                // finishing the in-flight iteration has real value. But past
                // 2× the slice, cut the iteration: the pre-fix behavior
                // (hard + 500ms grace as the only mid-iteration bound) let a
                // single deep iteration bleed up to ~4s at 10+0.1 — 40% of the
                // base clock on one move.
                // ponderhit_floor carries the post-hit slice length, so
                // `soft + slice` = "elapsed exceeds soft by 2×" in the
                // post-hit frame regardless of how long the ponder ran.
                let ph_soft = self.ponderhit_soft.load(Ordering::Relaxed);
                // A root fail-low that began BEFORE the ponderhit never armed
                // the suspension: ph_fl_on_root_fail_low returns early outside
                // a post-hit frame. Main (the only thread that sets
                // root_fail_low) arms it here on its first post-hit check
                // instead. Same thread as the resolve-branch clear, so the
                // two cannot race.
                if ph_soft > 0 && !self.silent && self.root_fail_low.load(Ordering::Relaxed) {
                    self.ph_fl_active.store(true, Ordering::Relaxed);
                }
                if ph_soft > 0 && !self.ph_fl_active.load(Ordering::Relaxed) {
                    // FL-EXT v3: while the MAIN thread's root fail-low is
                    // unresolved the soft band is suspended (SF: fail-low
                    // revokes the optimum stop; only maximum time binds).
                    // hard + grace below and the abs forfeit wall above
                    // still bound the re-think — that IS the >1s tail.
                    let slice = self.ponderhit_floor.load(Ordering::Relaxed)
                        .max(MIN_POST_PONDERHIT_MS);
                    if elapsed >= ph_soft.saturating_add(slice) {
                        self.stop.store(true, Ordering::Relaxed);
                        return true;
                    }
                }
                // Hard-deadline grace: enough to finish an iteration close to
                // the wire but not enough to bleed. Was min(remaining/4,
                // 500ms) — at 10+0.1 that grace alone is ~5 base-time
                // increments; shrunk to min(remaining/8, 100ms) (P2).
                let remaining = ph_time.saturating_sub(elapsed);
                let grace = (remaining / 8).min(100);
                ph_time + grace
            } else {
                self.time_limit
            };
            if effective_limit > 0 && elapsed >= effective_limit {
                self.stop.store(true, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    /// Post-ponderhit root fail-low bookkeeping. Main thread only (helpers
    /// are silent, and their aspiration state must not clobber the shared
    /// flag). Inert outside a post-hit frame, where `ponderhit_time` is 0.
    ///
    /// TWO INDEPENDENT MECHANISMS, deliberately no longer sharing a gate:
    ///
    /// 1. SAFETY — `ph_fl_active`. While the main thread's root fail-low is
    ///    unresolved, `should_stop` suspends the mid-iteration soft band so
    ///    the shared soft stopper cannot cut the root re-search exactly while
    ///    the root conclusion is collapsing (a fail-low leaves `pv_len[0]`
    ///    empty, so a cut there restores the stable PV and emits the
    ///    PRE-collapse move). Hard and absolute deadlines keep binding, and
    ///    the flag self-clears the moment the window resolves, so the cost of
    ///    arming it is bounded by how long the re-search takes.
    ///
    /// 2. BUDGET — `ph_fl_extensions`, capped at PH_FL_MAX_EXTENSIONS. Each
    ///    event inflates the post-hit deadlines in the from-go-ponder frame:
    ///      allowed(from go ponder) = intended_soft x (1 + PH_FL_HARD_EXT_PCT n)
    ///    The cap is what stops a storm of misses compounding the deadline,
    ///    and PH_FL_MIN_DEPTH keeps routine shallow aspiration noise from
    ///    burning that budget in milliseconds. Long ponders (elapsed already
    ///    past the inflated optimum) correctly get nothing. Every push
    ///    saturates at `ponderhit_abs` — the forfeit wall never moves.
    ///
    /// These were nested, so a spent budget silently revoked the safety for
    /// the rest of the search, and the depth floor — an argument about budget,
    /// not about correctness — withheld it below PH_FL_MIN_DEPTH. Meanwhile
    /// `root_fail_low`, the UCI-side half of the very same veto, is published
    /// unconditionally just above the call site. The two halves disagreed, and
    /// only under a rare enough interleaving to stay invisible. The safety now
    /// arms on its own terms, which is also what makes the two halves agree at
    /// every depth and after any number of events; the budget still caps the
    /// deadline extension exactly as before.
    fn ph_fl_on_root_fail_low(&mut self) {
        if self.silent {
            return;
        }
        let ph_hard = self.ponderhit_time.load(Ordering::Acquire);
        if ph_hard == 0 {
            return; // not a post-ponderhit frame
        }
        // (1) SAFETY. Cleared in the aspiration loop's resolve branch; a
        // mid-fail-low abort leaves it true harmlessly — the search is ending
        // anyway and the next search resets it.
        self.ph_fl_active.store(true, Ordering::Relaxed);

        // (2) BUDGET.
        if self.ph_fl_extensions >= PH_FL_MAX_EXTENSIONS
            || self.root_depth < PH_FL_MIN_DEPTH
        {
            return;
        }
        let isoft = self.ponderhit_isoft.load(Ordering::Relaxed);
        let abs = self.ponderhit_abs.load(Ordering::Relaxed);
        let clamp_abs = |v: u64| if abs > 0 { v.min(abs) } else { v };
        let n = (self.ph_fl_extensions + 1) as u64;
        let inflated = isoft.saturating_mul(100 + PH_FL_HARD_EXT_PCT * n) / 100;
        let cur_soft = self.ponderhit_soft.load(Ordering::Relaxed);
        let new_soft = clamp_abs(inflated.max(cur_soft));
        if new_soft > cur_soft {
            self.ph_fl_extensions += 1;
            let slice = self.ponderhit_floor.load(Ordering::Relaxed)
                .max(MIN_POST_PONDERHIT_MS);
            let new_hard = clamp_abs(ph_hard.max(new_soft.saturating_add(slice)));
            self.tm_max_time = self.tm_max_time
                .max(new_hard.saturating_sub(self.tm_baseline));
            // A1 publish order: soft Relaxed first, hard (the publish flag)
            // Release last.
            self.ponderhit_soft.store(new_soft, Ordering::Relaxed);
            self.ponderhit_time.store(new_hard, Ordering::Release);
            if TM_DEBUG.load(Ordering::Relaxed) {
                eprintln!(
                    "PH_FL_EXT n={} depth={} isoft={}ms soft->{}ms hard->{}ms abs={}ms",
                    self.ph_fl_extensions, self.root_depth, isoft, new_soft, new_hard, abs);
            }
        }
    }

    pub fn clear_correction_history(&mut self) {
        self.corr.clear();
    }

    pub fn clear_pawn_hist(&mut self) {
        for entry in self.pawn_hist.iter_mut() {
            *entry = [[0i16; 64]; 13];
        }
    }

    pub fn clear_persistent_histories(&mut self) {
        self.history.clear();
        self.cont.clear();
        self.clear_pawn_hist();
        self.clear_correction_history();
    }

    /// Read and clear the cross-thread best-move-change slots, returning the
    /// total. This is a ONE-ITERATION window: every completed root iteration
    /// that changes a thread's best move adds one to that thread's slot, and
    /// the consumer (`bmc_instability_factor`) divides by the thread count, so
    /// "every thread changed once" — total == num_threads — is the intended
    /// maximum. The drain therefore has to happen once per root iteration,
    /// unconditionally; see the call site in `search`.
    ///
    /// `swap(AcqRel)` and not `Relaxed`: the writers publish with `Release`
    /// (main's own slot and every helper's), so the drain needs the paired
    /// `Acquire` to be guaranteed to observe them on a weakly-ordered target
    /// such as aarch64, and the `Release` half so a helper's next `fetch_add`
    /// cannot be reordered ahead of the zeroing it must follow.
    ///
    /// Not gated on `num_threads > 1`, because the write side is not: main
    /// adds to slot 0 on every root best-move change whatever the thread
    /// count, while the per-search reset runs only on the threads > 1 path.
    /// An ungated drain is what keeps slot 0 from accumulating across a whole
    /// single-threaded game.
    pub fn take_bmc_window(&self) -> u32 {
        let mut total: u32 = 0;
        for slot in self.thread_bmc.iter().take(self.num_threads.max(1)) {
            total = total.saturating_add(slot.swap(0, Ordering::AcqRel));
        }
        total
    }

    #[cfg(test)]
    pub fn dirty_persistent_histories_for_test(&mut self) {
        self.history.main[1][0][2][3] = 123;
        self.history.capture[1][4][2] = -45;
        self.cont.t[1][4][2][5].store(67, Ordering::Relaxed);
        self.pawn_hist[3][1][7] = 89;
        self.corr.pawn[WHITE as usize][5].store(101, Ordering::Relaxed);
        self.corr.np[BLACK as usize][WHITE as usize][6].store(-202, Ordering::Relaxed);
        self.corr.cont[1][8][2][9].store(303, Ordering::Relaxed);
        self.corr.trans[BLACK as usize][10].store(-404, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn assert_persistent_histories_clear_for_test(&self) {
        for a in self.history.main.iter() {
            for b in a.iter() {
                for c in b.iter() {
                    for &v in c.iter() {
                        assert_eq!(v, 0, "main history was not cleared");
                    }
                }
            }
        }
        for a in self.history.capture.iter() {
            for b in a.iter() {
                for &v in b.iter() {
                    assert_eq!(v, 0, "capture history was not cleared");
                }
            }
        }
        self.cont.assert_clear_for_test();
        for a in self.pawn_hist.iter() {
            for b in a.iter() {
                for &v in b.iter() {
                    assert_eq!(v, 0, "pawn history was not cleared");
                }
            }
        }
        self.corr.assert_clear_for_test();
    }

    /// Evaluate using NNUE. A net is required to run — shipped/bench builds
    /// always embed one, so the no-net branch below is never hit in practice.
    /// The eval as SEARCH sees it: net output, material scaling, and the
    /// saturation tiebreak. `pub(crate)` so the UCI `eval` command reports
    /// this same number instead of re-deriving a raw net output that drifts
    /// every time a term is added here.
    pub(crate) fn eval(&mut self, board: &Board) -> i32 {
        // Fused PSQ+threat accumulator: one materialization replays both
        // halves from the threat stack's deltas, and the threat stack's own
        // value arrays are not used. evaluate_nnue's materialize below is then
        // a cached skip.
        let fused = self.nnue_acc.as_ref().is_some_and(|a| a.threat_fused());
        if fused {
            if let (Some(net), Some(acc)) = (&self.nnue_net, &mut self.nnue_acc) {
                acc.materialize_with(net, board, Some(&mut self.threat_stack));
            }
        } else if self.threat_stack.active {
            // Ensure threat accumulator is computed before eval
            if let Some(ref net) = self.nnue_net {
                self.threat_stack.ensure_computed(&net.threat_weights, net.num_threat_features,
                                                  net.num_pawn_pair_features, board);
            }
        }
        let score = if let (Some(net), Some(acc)) = (&self.nnue_net, &mut self.nnue_acc) {
            let s = evaluate_nnue(board, net, acc, &self.threat_stack);
            // NNUE verification: recompute from scratch and compare
            static VERIFY_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static VERIFY_MISMATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static VERIFY_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if *VERIFY_ENABLED.get_or_init(|| std::env::var("CODA_VERIFY_NNUE").is_ok()) {
                let n = VERIFY_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // Compare the accumulator itself, not only the eval it
                // produces: a small drift can round to the same score. Under
                // threat fusion this is the whole psq + threat value.
                let live: Vec<i16> = [acc.white(), acc.black()].concat();
                acc.force_recompute(net, board);
                if live[..] != [acc.white(), acc.black()].concat()[..] {
                    static ACC_MISMATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let m = ACC_MISMATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if m < 20 {
                        eprintln!("NNUE ACCUMULATOR MISMATCH n={} hash={:016x} fused={}", n, board.hash, fused);
                    }
                    if std::env::var("CODA_VERIFY_THREATS").as_deref() == Ok("panic") {
                        panic!("NNUE accumulator mismatch (CODA_VERIFY_THREATS=panic)");
                    }
                }
                let s2 = evaluate_nnue(board, net, acc, &self.threat_stack);
                if s != s2 {
                    let m = VERIFY_MISMATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if m < 20 {
                        eprintln!("NNUE MISMATCH n={} hash={:016x} incremental={} recomputed={} diff={}",
                            n, board.hash, s, s2, s - s2);
                    }
                }
                if n == 9999 {
                    let mm = VERIFY_MISMATCHES.load(std::sync::atomic::Ordering::Relaxed);
                    eprintln!("NNUE verify: {}/{} mismatches after 10000 evals", mm, n + 1);
                }

                // ---------------------------------------------------------------
                // THREAT-ACCUMULATOR VERIFICATION (diagnostic).
                // The PSQ force_recompute above is blind to threat drift: it
                // re-evaluates with the SAME (possibly desynced) threat_stack.
                // Here we additionally recompute the threat features from
                // scratch (full enumeration, same procedure as
                // ThreatStack::refresh) into LOCAL buffers and compare against
                // the live incremental accumulator for both perspectives.
                // Strictly read-only w.r.t. the stack — nothing the search
                // uses is perturbed. Opt-in via CODA_VERIFY_NNUE (this whole
                // block); CODA_VERIFY_THREATS=panic upgrades mismatch to panic.
                // ---------------------------------------------------------------
                // Under threat fusion the stack's value arrays are not
                // maintained; the check above already compared the combined
                // accumulator against a from-scratch rebuild of both halves.
                if self.threat_stack.active && net.has_threats && !fused {
                    static THREAT_PANIC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    static THREAT_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    static THREAT_MISMATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let do_panic = *THREAT_PANIC.get_or_init(|| {
                        std::env::var("CODA_VERIFY_THREATS").as_deref() == Ok("panic")
                    });
                    let tn = THREAT_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let h = net.hidden_size;
                    let occ = board.colors[0] | board.colors[1];
                    for pov in [WHITE, BLACK] {
                        let ksq = (board.pieces[KING as usize] & board.colors[pov as usize])
                            .trailing_zeros();
                        let mirrored = (ksq % 8) >= 4;
                        // Collect scratch feature indices with the SAME bound as
                        // refresh (MAX_ACTIVE_THREAT_FEATURES) so the verifier can
                        // never be blind to a refresh truncation — a prior shared
                        // 256 cap made both sides truncate identically and agree.
                        let mut indices =
                            [0usize; crate::threat_accum::MAX_ACTIVE_THREAT_FEATURES];
                        let mut ni = 0usize;
                        let mut overflow = false;
                        crate::threats::enumerate_threats(
                            &board.pieces, &board.colors, &board.mailbox,
                            occ, pov, mirrored,
                            |idx| {
                                if idx < net.num_threat_features {
                                    if ni < crate::threat_accum::MAX_ACTIVE_THREAT_FEATURES {
                                        indices[ni] = idx; ni += 1;
                                    } else { overflow = true; }
                                }
                            },
                        );
                        // Pawn-pair rows share the threat weight array above the
                        // threat block; refresh appends them, so the scratch sum
                        // must too or every pawn-pair net reads as a mismatch.
                        if self.threat_stack.pp_features > 0 {
                            crate::pawn_pair::enumerate_pawn_pairs(
                                board.pieces[PAWN as usize], &board.colors, pov, mirrored,
                                |pp_idx| {
                                    if ni < crate::threat_accum::MAX_ACTIVE_THREAT_FEATURES {
                                        indices[ni] = net.num_threat_features + pp_idx; ni += 1;
                                    } else { overflow = true; }
                                },
                            );
                        }
                        let mut check = [0i16; crate::threat_accum::MAX_FT_SIZE];
                        crate::threats::add_weight_rows(
                            &mut check[..h], &net.threat_weights, h, &indices[..ni]);
                        let live = self.threat_stack.values(pov);
                        if &check[..h] != live {
                            let m = THREAT_MISMATCHES
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if m < 40 || do_panic {
                                let mut nch = 0usize;
                                let mut l1: i64 = 0;
                                let mut firsts = String::new();
                                for j in 0..h {
                                    let d = live[j] as i64 - check[j] as i64;
                                    if d != 0 {
                                        if nch < 8 {
                                            firsts.push_str(&format!(
                                                " ch{}:{}(live)vs{}(scratch)", j, live[j], check[j]));
                                        }
                                        nch += 1;
                                        l1 += d.abs();
                                    }
                                }
                                eprintln!(
                                    "THREAT MISMATCH n={} pov={} ply={} fen=\"{}\" hash={:016x} \
                                     diff_channels={} l1={} scratch_feats={}{} overflow={}{}",
                                    tn,
                                    if pov == WHITE { "W" } else { "B" },
                                    self.threat_stack.index(),
                                    board.to_fen(), board.hash,
                                    nch, l1, ni, firsts, overflow,
                                    if do_panic { " [panic mode]" } else { "" },
                                );
                            }
                            if do_panic {
                                panic!("THREAT MISMATCH (CODA_VERIFY_THREATS=panic): fen={}",
                                    board.to_fen());
                            }
                        }
                    }
                    // Periodic summary so long runs report even without mismatches.
                    if tn == 9_999 || (tn > 0 && tn % 1_000_000 == 0) {
                        let mm = THREAT_MISMATCHES.load(std::sync::atomic::Ordering::Relaxed);
                        eprintln!("THREAT verify: {}/{} mismatches after {} verified evals",
                            mm, tn + 1, tn + 1);
                    }
                }
                s2 // use recomputed value when verifying
            } else {
                s
            }
        } else {
            panic!("no NNUE net loaded — an NNUE net is required to evaluate; \
                    build with `make` to embed a net or pass `--nnue <file>`");
        };
        // Material scaling: dampen eval in low-material endgames (SF/Stormphrax/
        // Halogen pattern — non-pawn material only). Pawn-up endgames
        // shouldn't get dampened toward zero; pawns retain decisive value at
        // low non-pawn material counts.
        // Weights and definition live in `phase_material` (shared with the
        // phase-blended quiet pruning in negamax).
        let material = phase_material(board);
        // `eval()` now returns the halfmove-INDEPENDENT score (material
        // scaling only). 50-move scaling is applied at every consumption
        // site (via `apply_halfmove_scale`) using the *current* halfmove.
        //
        // Rationale: TT stores the static eval and gets probed again at
        // potentially very different halfmove values. If we scaled inside
        // `eval()` the scaling factor would be frozen into the TT entry at
        // write time, and re-probing the same position at a higher halfmove
        // would use a stale scale. With aggressive scaling (our current
        // formula) that bakes in gross errors and wipes out the correction —
        // worth about -8 Elo. The fix is structural: keep TT storage
        // halfmove-independent, and apply the scale freshly on read.
        let mut final_score = score * (tp(&MAT_SCALE_BASE) + material) / 32 / 1024;

        // Signed material balance in SEE units, white-positive. Shared by the
        // saturation tiebreak below and the dispatch instrumentation.
        let signed_material = {
            let w = board.colors[WHITE as usize];
            let b = board.colors[BLACK as usize];
            let mut m = 0i32;
            for pt in 0..5u8 {
                let d = (board.pieces[pt as usize] & w).count_ones() as i32
                    - (board.pieces[pt as usize] & b).count_ones() as i32;
                m += crate::eval::see_value(pt) * d;
            }
            m
        };

        // Saturation material tiebreak (issue #18).
        //
        // Measured on this tree with net-1EB961AF by stripping material from
        // the start position one piece at a time and reading `go depth 14`
        // (ScoreScale 100, i.e. internal units):
        //
        //   deficit    0    -1    -2    -3    -4    -5   -12   -22   -31
        //   eval      +49   -67  -460  -810 -1079 -1079 -1247 -1120 -1017
        //
        // The net tracks material closely out to about 4 pawns (|eval| ~1080)
        // and then stops. Past that knee the slope collapses from ~250 cp per
        // pawn to about -13 -- i.e. slightly INVERTED: shedding material
        // *raises* the eval. The mirror ladder stripping White is the same
        // shape, so this is an output-range ceiling of the net, not a
        // losing-side pathology.
        //
        // Consequence: inside that band the search sees no cost to giving
        // pieces away, and does. Issue #18 reports exactly this -- the eval
        // pinned at the plateau while a queen, two knights, a bishop and two
        // rooks came off the board.
        //
        // So restore a monotone material ordering past the knee. The ramp is
        // zero at the knee and reaches full weight at the measured floor, so
        // the calibrated band below is untouched and there is no step at the
        // boundary for the search to oscillate across.
        //
        // NET-DEPENDENT: the knee is a property of the net's output range.
        // Re-measure these three constants whenever the production net
        // changes; the ladder probe lives in the research repo.
        // The ramp keys off MATERIAL, not off |eval|. Keying it off the eval
        // is the obvious first cut and it is wrong: as material is shed the
        // saturated eval drifts back *toward* zero, which shrinks the ramp and
        // fades the correction out exactly where it is needed. Measured on the
        // first attempt -- the -12 -> -31 band stayed inverted. Material is
        // monotone by construction, so there is no feedback loop.
        //
        // Applies to every net, including those with the raw L1 readout. The
        // readout makes the WINNING side monotone in decided positions, but it
        // does not cover the LOSING side on a full board: in a knight-odds game
        // (issue #18, 2026-10-22) net 0F08CC1B rated "down a queen" ~900 units
        // better than "down a knight" (static -1478 -> -576), so search gave the
        // queen away. With the tiebreak on, the same net declines the sacrifice
        // at 1, 3 and 8 s. Such positions are rare in self-play, which is why
        // switching the term off measured flat there.
        if FEAT_SAT_TIEBREAK.load(Ordering::Relaxed) {
            // stm-relative, to match the point of view of `final_score`
            let mat = if board.side_to_move == WHITE {
                signed_material
            } else {
                -signed_material
            };
            let excess = mat.abs() - SAT_MAT_KNEE;
            if excess > 0 {
                let span = SAT_MAT_FULL - SAT_MAT_KNEE;
                let ramp = excess.min(span);
                final_score += mat * SAT_TIEBREAK_W * ramp / (100 * span);
            }
        }

        final_score
    }

    #[inline]
    fn materialize_tt_barrier(&mut self, board: &Board) {
        if let (Some(net), Some(acc)) = (&self.nnue_net, &mut self.nnue_acc) {
            if acc.has_unmaterialized_psq_barrier() {
                // Under threat fusion the other perspective may replay, which
                // needs the threat deltas (ignored when unfused).
                acc.materialize_with(net, board, Some(&mut self.threat_stack));
            }
        }
    }
}

/// Scale a raw (halfmove-independent) eval toward zero as the halfmove
/// clock approaches the 100-ply draw horizon.
///
/// Formula: `score * (200 - clamp(hm, 0, 100)) / 200`. At `hm=0` returns
/// `score` unchanged; at `hm=100` returns `0.5×`. Callers apply this at the
/// *point of use*, never before storing to TT — see the comment in
/// `SearchInfo::eval`.
///
/// The damp HALVES rather than zeroes the eval at the 50-move cliff, which is
/// the consensus choice across the engines we surveyed (idea only — the
/// divisor here is Coda's own). Coda previously used a form that decayed to
/// zero at the cliff; that nulls a won eval to 0.00 exactly where conversion
/// technique matters most, and we traced real won-position draws to it. The
/// halving form keeps a won position won while still discouraging shuffling.
#[inline]
fn apply_halfmove_scale(score: i32, halfmove: u16) -> i32 {
    // Leave sentinel scores untouched so downstream comparisons with
    // `-INFINITY` / `MATE_SCORE - ply` keep their absolute magnitudes.
    if score <= -INFINITY + 1 || score.abs() >= MATE_IN_MAX_PLY {
        return score;
    }
    let hm = (halfmove as i32).min(100);
    score * (200 - hm) / 200
}

/// The claimable 50-move draw does not override checkmate. At the rule-50
/// horizon almost every position is an immediate draw; only an in-check node
/// needs the rare legal-move test to distinguish mate from a claimable draw.
#[inline]
fn is_rule50_draw(board: &Board) -> bool {
    if board.halfmove < 100 {
        return false;
    }
    board.checkers() == 0 || generate_legal_moves(board).len != 0
}

/// TT-cutoff child-consistency verification (technique from SF, independently
/// re-implemented). Before trusting a DEEP
/// (depth >= 7) TT cutoff, make the TT move (board-only — no NNUE work),
/// probe the child's TT entry, and unmake. Returns true (decline the cutoff,
/// search the node normally) when the child entry exists and its negated
/// value contradicts the cutoff direction. Deep trees are TT-cutoff-dominated;
/// this rejects stale/one-sided deep cutoffs for the cost of one make/unmake
/// + one probe, on deep cutoffs only.
fn tt_cutoff_child_disagrees(
    info: &SearchInfo,
    board: &mut Board,
    tt_move: Move,
    tt_score: i32,
    beta: i32,
    depth: i32,
    ply: i32,
) -> bool {
    if depth < crate::tt::TT_DEEP_ENTRY_DEPTH || tt_move == NO_MOVE || is_decisive(tt_score) {
        return false;
    }
    // Full legality validation before speculatively making the move (stale TT
    // entries / hash collisions can carry garbage moves).
    if !crate::movepicker::is_pseudo_legal(board, tt_move)
        || !board.is_legal(tt_move, board.pinned(), board.checkers())
    {
        return false;
    }
    if !board.make_move(tt_move) {
        return false;
    }
    let child = info.tt.probe(board.hash);
    let child_halfmove = board.halfmove; // 50mr clock of the CHILD position
    board.unmake_move();
    if !child.hit {
        return false; // no child evidence -> trust the cutoff (SF behaviour)
    }
    let child_score = score_from_tt(child.score, ply + 1, child_halfmove);
    if is_decisive(child_score) {
        return false; // skip mate-distance comparisons across plies
    }
    (tt_score >= beta) != (-child_score >= beta)
}

/// Build a DirtyPiece for lazy NNUE accumulator update.
/// `us` is the side to move BEFORE the move.
/// `net`: NNUE net whose king-bucket layout determines bucket/mirror
///   changes on king moves. Must be the same net that will later apply
///   the DirtyPiece to the accumulator; using the wrong net here produces
///   silently-wrong "refresh needed" decisions.
///
/// Only what cannot be recovered later is worked out here: the castling
/// rook's squares (the board's castling geometry) and whether a king move
/// crosses a bucket or mirror boundary. The feature changes themselves are
/// decoded from the move when an accumulator update needs them.
#[inline]
pub fn build_dirty_piece(
    mv: Move,
    us: u8,
    moved_pt: u8,
    captured_pt: u8,
    castle_rooks: &[u8; 4],
    net: &crate::nnue::NNUENet,
) -> DirtyPiece {
    // Castling never captures (a 960 king can land on its own rook's square).
    let (captured_pt, rook) = if move_flags(mv) == FLAG_CASTLE {
        (NO_PIECE_TYPE, crate::board::castle_rook_squares(castle_rooks, us, move_to(mv)))
    } else {
        (captured_pt, (0, 0))
    };
    let d = DirtyPiece::of_move(mv, us, moved_pt, captured_pt, rook);

    if moved_pt == KING {
        let mut from_ks = move_from(mv) as usize;
        let mut to_ks = move_to(mv) as usize;
        if us == BLACK { from_ks ^= 56; to_ks ^= 56; }
        if net.king_bucket(from_ks) != net.king_bucket(to_ks)
            || net.king_mirror(from_ks) != net.king_mirror(to_ks)
        {
            return d.with_refresh(us);
        }
    }
    d
}

/// Paired continuation correction. Index by the LAST move
/// (ply-1) and select the subtable by the move at ply-2 AND ply-4, summing both
/// — the SF 2-D continuation form, replacing Coda's flat
/// 1-ply `[piece][to]` (the sole 6/6 flat-1-ply outlier). Uses
/// `moved_piece_stack`/`moved_to_stack` (go_piece 1-12) so the ply-2/ply-4
/// pieces are read correctly — `board.piece_at` on an old destination would be
/// disturbed by later moves. `ply` must be <= MAX_PLY (callers clamp).
#[inline]
fn cont_corr_value(info: &SearchInfo, ply: usize) -> i64 {
    if ply < 2 { return 0; }
    let cur_p = info.moved_piece_stack[ply - 1] as usize;
    let cur_t = info.moved_to_stack[ply - 1] as usize;
    if cur_p == 0 || cur_p >= 13 || cur_t >= 64 { return 0; }
    let mut sum = 0i64;
    for off in [2usize, 4] {
        if ply >= off {
            let pp = info.moved_piece_stack[ply - off] as usize;
            let pt = info.moved_to_stack[ply - off] as usize;
            if pp != 0 && pp < crate::movepicker::CONT_PLANES && pt < 64 {
                sum += info.corr.cont[pp][pt][cur_p][cur_t].load(Ordering::Relaxed) as i64;
            }
        }
    }
    sum
}

/// Prefetch the five correction-history rows `correction_value` will read
/// for this position. Every index derives from board state (and the move
/// stacks) available at node entry, so the fetch overlaps the TT probe and
/// the NNUE eval that precede the read. Prefetch-only: never a correctness
/// path. No-op off x86_64.
#[inline(always)]
fn prefetch_corr_rows(info: &SearchInfo, board: &Board, ply: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let stm = board.side_to_move as usize;
        unsafe {
            let pawn_idx = (board.pawn_hash as usize) & (CORR_HIST_SIZE - 1);
            _mm_prefetch(&info.corr.pawn[stm][pawn_idx] as *const std::sync::atomic::AtomicI16 as *const i8, _MM_HINT_T0);
            let wnp_idx = (board.non_pawn_key[WHITE as usize] as usize) & (CORR_HIST_SIZE - 1);
            _mm_prefetch(&info.corr.np[stm][WHITE as usize][wnp_idx] as *const std::sync::atomic::AtomicI16 as *const i8, _MM_HINT_T0);
            let bnp_idx = (board.non_pawn_key[BLACK as usize] as usize) & (CORR_HIST_SIZE - 1);
            _mm_prefetch(&info.corr.np[stm][BLACK as usize][bnp_idx] as *const std::sync::atomic::AtomicI16 as *const i8, _MM_HINT_T0);
            if let Some(last) = board.undo_stack.last() {
                if last.mv != NO_MOVE {
                    let trans_idx = ((board.hash ^ last.hash) as usize) & (CORR_HIST_SIZE - 1);
                    _mm_prefetch(&info.corr.trans[stm][trans_idx] as *const std::sync::atomic::AtomicI16 as *const i8, _MM_HINT_T0);
                }
            }
            // cont_corr rows: same index derivation as cont_corr_value.
            if ply >= 2 {
                let cur_p = info.moved_piece_stack[ply - 1] as usize;
                let cur_t = info.moved_to_stack[ply - 1] as usize;
                if cur_p != 0 && cur_p < 13 && cur_t < 64 {
                    for off in [2usize, 4] {
                        if ply >= off {
                            let pp = info.moved_piece_stack[ply - off] as usize;
                            let pt = info.moved_to_stack[ply - off] as usize;
                            if pp != 0 && pp < crate::movepicker::CONT_PLANES && pt < 64 {
                                _mm_prefetch(&info.corr.cont[pp][pt][cur_p][cur_t] as *const std::sync::atomic::AtomicI16 as *const i8, _MM_HINT_T0);
                            }
                        }
                    }
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (info, board, ply);
}

/// This node's checker set: the parent's hint when it is for this exact
/// position (see `SearchInfo::checkers_hint`), else computed fresh.
#[inline(always)]
/// Raw static eval for the node at `ply`: the parent's handed-down value when it
/// is for this exact position (see `SearchInfo::eval_hint`), else a fresh eval.
fn raw_eval_for_node(info: &mut SearchInfo, board: &Board, ply: usize) -> i32 {
    match info.eval_hint.get(ply) {
        Some(&(key, ev)) if key == board.hash => ev,
        _ => info.eval(board),
    }
}

fn checkers_for_node(info: &SearchInfo, board: &Board, ply: usize) -> Bitboard {
    match info.checkers_hint.get(ply) {
        Some(&(key, chk)) if key == board.hash => {
            debug_assert_eq!(chk, board.checkers(), "stale checkers hint at ply {}", ply);
            chk
        }
        _ => board.checkers(),
    }
}

/// Compute the correction value alone (the centipawn delta corrhist would apply
/// to raw eval). Used by SE-margin formulas to gate extension confidence on
/// |correction| — a larger correction lowers the double-extension margin,
/// so uncertain (drifting) evals extend MORE readily, not less.
fn correction_value(info: &SearchInfo, board: &Board, ply: usize) -> i32 {
    let stm = board.side_to_move as usize;
    let pawn_idx = (board.pawn_hash as usize) & (CORR_HIST_SIZE - 1);
    let pawn_corr = info.corr.pawn[stm][pawn_idx].load(Ordering::Relaxed) as i64;
    let white_np_idx = (board.non_pawn_key[WHITE as usize] as usize) & (CORR_HIST_SIZE - 1);
    let white_np_corr = info.corr.np[stm][WHITE as usize][white_np_idx].load(Ordering::Relaxed) as i64;
    let black_np_idx = (board.non_pawn_key[BLACK as usize] as usize) & (CORR_HIST_SIZE - 1);
    let black_np_corr = info.corr.np[stm][BLACK as usize][black_np_idx].load(Ordering::Relaxed) as i64;
    let cont_corr = cont_corr_value(info, ply);
    let trans_corr = if !board.undo_stack.is_empty() {
        let last = &board.undo_stack[board.undo_stack.len() - 1];
        if last.mv != NO_MOVE {
            let trans_idx = ((board.hash ^ last.hash) as usize) & (CORR_HIST_SIZE - 1);
            info.corr.trans[stm][trans_idx].load(Ordering::Relaxed) as i64
        } else { 0 }
    } else { 0 };
    // i32 throughout, one divide by DIV * GRAIN. Bit-identical to the former
    // i64 sum followed by two divides in series:
    // - truncating division with positive divisors satisfies
    //   (x / a) / b == x / (a * b);
    // - every entry is bounded by CORR_HIST_LIMIT (cont contributes two) and
    //   setoption clamps each weight to its tunable range, so |sum| stays far
    //   below i32::MAX (`corr_blend_fits_i32` checks the bound from the live
    //   ranges).
    // Why it matters: LLVM guarded the i64 divide with a "fits in 32 bits?"
    // test that every NEGATIVE correction fails, a ~50/50 data-dependent
    // branch that also sent half the calls down the slow 64-bit divide, and
    // the second divide was serial behind it on the static-eval chain.
    let weighted = pawn_corr as i32 * tp(&CORR_W_PAWN)
        + white_np_corr as i32 * tp(&CORR_W_NP)
        + black_np_corr as i32 * tp(&CORR_W_NP)
        + cont_corr as i32 * tp(&CORR_W_CONT)
        + trans_corr as i32 * tp(&CORR_W_TRANS);
    let divisor = tp(&CORR_HIST_DIV).max(1) * tp(&CORR_HIST_GRAIN_T).max(1);
    weighted / divisor
}

/// Apply correction history to raw static eval.
///
/// Thin wrapper over `correction_value` so the five-source blend exists in ONE
/// place. It previously duplicated that whole computation, which is the shape
/// that hides a bug: add or reweight a source and one copy silently keeps the
/// old blend.
#[inline]
fn corrected_eval(info: &SearchInfo, board: &Board, raw_eval: i32, ply: usize) -> i32 {
    // There is deliberately no material damping here: the residual update
    // baseline makes corrhist converge to the true (~0) correction in
    // low-signal positions, so a piece-count fortress guard is redundant.
    let adjusted = raw_eval + correction_value(info, board, ply);
    // Keep the corrected static eval strictly inside the non-mate band so it
    // can never be read back as a mate by the MATE_IN_MAX_PLY guards. (Real
    // evals live in ±4095, so this clamp is purely defensive.)
    adjusted.clamp(-MATE_IN_MAX_PLY + 1, MATE_IN_MAX_PLY - 1)
}

/// Update correction history entry with gravity.
fn update_corr_entry(entry: &std::sync::atomic::AtomicI16, scaled_err: i32, cap_div_10x: i32) {
    // Proportional gravity (consensus: every top engine uses this)
    // Self-limiting: values near the limit get pulled back harder
    // cap_div_10x is stored × 10 (fixed-point); cap = LIMIT * 10 / cap_div_10x.
    let cap = CORR_HIST_LIMIT * 10 / cap_div_10x.max(1);
    let bonus = scaled_err.clamp(-cap, cap);
    // Whole-value read-modify-write; a concurrent writer loses a step, never
    // the clamp (see CorrTables).
    let old = entry.load(Ordering::Relaxed) as i32;
    let new = (old + bonus - old * bonus.abs() / CORR_HIST_LIMIT).clamp(-CORR_HIST_LIMIT, CORR_HIST_LIMIT);
    entry.store(new as i16, Ordering::Relaxed);
}

/// Update all correction history tables.
/// Train the correction tables on the search-vs-eval residual.
///
/// `corrected_baseline` is the CORRECTED, halfmove-scaled static eval — NOT the
/// raw NNUE output. Training against the corrected residual (rather than raw) is
/// deliberate and load-bearing: on raw, the gravity fixed point becomes the rail
/// itself, which manufactures phantom evals in fortress positions. The sole
/// caller passes `static_eval` for this reason; do not "correct" it to pass
/// `raw_eval`.
fn update_correction_history(info: &mut SearchInfo, board: &Board, search_score: i32, corrected_baseline: i32, depth: i32, ply: usize) {
    // Consensus shape: feed the FULL error scaled by depth, clamping only the
    // resulting bonus (at the gravity cap, in update_corr_entry). Pre-clamping
    // the error instead — e.g. to ±3cp — turns corrhist into a sign-only
    // integrator, with a max update of 21 against a cap near 341. No surveyed engine
    // clamps the input error — every surveyed engine scales the full error by
    // depth and clamps only at the output.
    let err = search_score - corrected_baseline;
    let weight = (depth + 1).min(tp(&CORR_UPDATE_WEIGHT_MAX));
    let scaled_err = err * weight * 10 / tp(&CORR_ERR_DIV_10X).max(10);
    // Pass raw stored value; consumer treats it as fixed-point (×10).
    let cap_div = CORR_BONUS_CAP_DIV_10X.load(Ordering::Relaxed);
    let stm = board.side_to_move as usize;

    // Pawn correction
    let pawn_idx = (board.pawn_hash as usize) & (CORR_HIST_SIZE - 1);
    update_corr_entry(&info.corr.pawn[stm][pawn_idx], scaled_err, cap_div);

    // Non-pawn corrections (per color)
    let white_np_idx = (board.non_pawn_key[WHITE as usize] as usize) & (CORR_HIST_SIZE - 1);
    update_corr_entry(&info.corr.np[stm][WHITE as usize][white_np_idx], scaled_err, cap_div);
    let black_np_idx = (board.non_pawn_key[BLACK as usize] as usize) & (CORR_HIST_SIZE - 1);
    update_corr_entry(&info.corr.np[stm][BLACK as usize][black_np_idx], scaled_err, cap_div);

    // Continuation correction — paired 2-ply/4-ply (H1). Index by the LAST move
    // (ply-1); update the ply-2 and ply-4 subtables. Reads moved_piece_stack
    // into locals before mutating cont_corr (disjoint but same-struct borrow).
    if ply >= 2 {
        let cur_p = info.moved_piece_stack[ply - 1] as usize;
        let cur_t = info.moved_to_stack[ply - 1] as usize;
        if cur_p != 0 && cur_p < crate::movepicker::CONT_PLANES && cur_t < 64 {
            for off in [2usize, 4] {
                if ply >= off {
                    let pp = info.moved_piece_stack[ply - off] as usize;
                    let pt = info.moved_to_stack[ply - off] as usize;
                    if pp != 0 && pp < crate::movepicker::CONT_PLANES && pt < 64 {
                        update_corr_entry(&info.corr.cont[pp][pt][cur_p][cur_t], scaled_err, cap_div);
                    }
                }
            }
        }
    }
    // Transition correction (zobrist-delta of last move in context)
    if !board.undo_stack.is_empty() {
        let last = &board.undo_stack[board.undo_stack.len() - 1];
        if last.mv != NO_MOVE {
            let trans_idx = ((board.hash ^ last.hash) as usize) & (CORR_HIST_SIZE - 1);
            update_corr_entry(&info.corr.trans[stm][trans_idx], scaled_err, cap_div);
        }
    }
}

/// LMR reduction tables (quiet and capture). Storage is `AtomicI32` so
/// SPSA-driven `setoption LMR_C_QUIET/CAP` (which calls `init_lmr()` from
/// the UCI thread while helper threads are reading) is not Rust UB on
/// concurrent access. Relaxed ordering is sufficient — readers tolerate
/// either-old-or-new per-cell values; there's no data dependency between
/// cells. Do NOT revert this to `static mut [[i32; 64]; 64]`: that is UB under
/// Rust's memory model, and produced ARM-visible inconsistent reads during
/// setoption storms.
static LMR_TABLE: [[AtomicI32; 64]; 64] = {
    const Z: AtomicI32 = AtomicI32::new(0);
    const ROW: [AtomicI32; 64] = [Z; 64];
    [ROW; 64]
};
static LMR_TABLE_CAP: [[AtomicI32; 64]; 64] = {
    const Z: AtomicI32 = AtomicI32::new(0);
    const ROW: [AtomicI32; 64] = [Z; 64];
    [ROW; 64]
};

/// Centi-ply fixed-point scale for the LMR reduction accumulator: reductions
/// are carried in 1/100ths of a ply and FLOOR-rounded to integer plies once,
/// at the end of the LMR block. floor(floor(100x)/100) == floor(x), so at
/// default behaviour the integer plies are bit-identical to an unscaled table.
/// This is what makes fractional (centi-ply) reductions expressible.
pub const LMR_SCALE: i32 = 100;

pub fn init_lmr() {
    for depth in 1..64 {
        for moves in 1..64 {
            // Quiet table: C from tunable (default 130 = 1.30). CENTI-PLY.
            if depth >= 3 && moves >= 3 {
                let c = tp(&LMR_C_QUIET) as f64 / 100.0;
                // Additive base in exact centi (post-scale, so 20 = 0.20 plies
                // uniformly). It must stay OUTSIDE the float-to-int
                // truncation, or the offset rounds away to a no-op.
                let r = tp(&LMR_BASE_CENTI)
                    + (LMR_SCALE as f64 * (depth as f64).ln() * (moves as f64).ln() / c) as i32;
                LMR_TABLE[depth][moves].store(r.min((depth - 2) as i32 * LMR_SCALE), Ordering::Relaxed);
            }
            // Capture table: C from tunable (default 180 = 1.80). CENTI-PLY.
            if depth >= 3 && moves >= 3 {
                let c = tp(&LMR_C_CAP) as f64 / 100.0;
                let r = (LMR_SCALE as f64 * (depth as f64).ln() * (moves as f64).ln() / c) as i32;
                LMR_TABLE_CAP[depth][moves].store(r.min((depth - 2) as i32 * LMR_SCALE), Ordering::Relaxed);
            }
        }
    }
}

fn lmr_cap_reduction(depth: i32, moves: i32) -> i32 {
    let d = (depth as usize).min(63);
    let m = (moves as usize).min(63);
    LMR_TABLE_CAP[d][m].load(Ordering::Relaxed)
}

fn lmr_reduction(depth: i32, moves: i32) -> i32 {
    let d = (depth as usize).min(63);
    let m = (moves as usize).min(63);
    LMR_TABLE[d][m].load(Ordering::Relaxed)
}

/// Reduce a competitive TT move less when the excluded-move verification
/// returned only the null-window boundary.  Such a result proves an
/// alternative reaches `singular_beta`, but carries no fail-soft evidence
/// that it exceeds that deliberately lowered threshold.
#[inline]
fn competitive_se_reduction(base: i32, singular_score: i32, singular_beta: i32) -> i32 {
    base + (singular_score == singular_beta) as i32
}

#[inline(always)]
fn root_move_index(mv: Move) -> usize {
    let promotion_bucket = if is_promotion(mv) {
        (move_flags(mv) - FLAG_PROMOTE_N) as usize
    } else {
        ROOT_MOVE_BUCKETS - 1
    };
    ((move_from(mv) as usize * 64 + move_to(mv) as usize) * ROOT_MOVE_BUCKETS)
        + promotion_bucket
}

/// Initialize feature flags from environment variables (called once at process startup).
/// NO_XXX=1 disables individual features. DISABLE_ALL=1 disables everything,
/// then ENABLE_XXX=1 re-enables individual features.
///
/// `pub(crate)` and `Once`-guarded: the UCI `eval` command calls it too, so a
/// bare `eval` with no preceding `go` still reflects the ablation env vars
/// rather than silently reporting defaults.
pub(crate) fn init_feature_flags() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        if std::env::var("DISABLE_ALL").is_ok() {
            disable_all_features();
            if std::env::var("ENABLE_NMP").is_ok() { FEAT_NMP.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_RFP").is_ok() { FEAT_RFP.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_RAZOR").is_ok() { FEAT_RAZOR.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_PROBCUT").is_ok() { FEAT_PROBCUT.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_LMR").is_ok() { FEAT_LMR.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_LMP").is_ok() { FEAT_LMP.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_FUTILITY").is_ok() { FEAT_FUTILITY.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_SEE_PRUNE").is_ok() { FEAT_SEE_PRUNE.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_BAD_NOISY").is_ok() { FEAT_BAD_NOISY.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_EXTENSIONS").is_ok() { FEAT_EXTENSIONS.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_FH_BLEND").is_ok() { FEAT_FH_BLEND.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_IIR").is_ok() { FEAT_IIR.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_HINDSIGHT").is_ok() { FEAT_HINDSIGHT.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_CORRECTION").is_ok() { FEAT_CORRECTION.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_PVS").is_ok() { FEAT_PVS.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_TT_CUTOFF").is_ok() { FEAT_TT_CUTOFF.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_TT_NEARMISS").is_ok() { FEAT_TT_NEARMISS.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_TT_STORE").is_ok() { FEAT_TT_STORE.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_TT_STATIC_EVAL").is_ok() { FEAT_TT_STATIC_EVAL.store(true, Ordering::Relaxed); }
            if std::env::var("ENABLE_QS_CAPTURES").is_ok() { FEAT_QS_CAPTURES.store(true, Ordering::Relaxed); }
        } else {
            if std::env::var("NO_NMP").is_ok() { FEAT_NMP.store(false, Ordering::Relaxed); }
            if std::env::var("NO_RFP").is_ok() { FEAT_RFP.store(false, Ordering::Relaxed); }
            if std::env::var("NO_PROBCUT").is_ok() { FEAT_PROBCUT.store(false, Ordering::Relaxed); }
            if std::env::var("NO_LMR").is_ok() { FEAT_LMR.store(false, Ordering::Relaxed); }
            if std::env::var("NO_LMP").is_ok() { FEAT_LMP.store(false, Ordering::Relaxed); }
            if std::env::var("NO_FUTILITY").is_ok() { FEAT_FUTILITY.store(false, Ordering::Relaxed); }
            if std::env::var("NO_SEE_PRUNE").is_ok() { FEAT_SEE_PRUNE.store(false, Ordering::Relaxed); }
            if std::env::var("NO_BAD_NOISY").is_ok() { FEAT_BAD_NOISY.store(false, Ordering::Relaxed); }
            if std::env::var("NO_EXTENSIONS").is_ok() { FEAT_EXTENSIONS.store(false, Ordering::Relaxed); }
            if std::env::var("NO_FH_BLEND").is_ok() { FEAT_FH_BLEND.store(false, Ordering::Relaxed); }
            if std::env::var("NO_IIR").is_ok() { FEAT_IIR.store(false, Ordering::Relaxed); }
            if std::env::var("NO_HINDSIGHT").is_ok() { FEAT_HINDSIGHT.store(false, Ordering::Relaxed); }
            if std::env::var("NO_CORRECTION").is_ok() { FEAT_CORRECTION.store(false, Ordering::Relaxed); }
            if std::env::var("NO_PVS").is_ok() { FEAT_PVS.store(false, Ordering::Relaxed); }
            if std::env::var("NO_TT_CUTOFF").is_ok() { FEAT_TT_CUTOFF.store(false, Ordering::Relaxed); }
            if std::env::var("NO_TT_NEARMISS").is_ok() { FEAT_TT_NEARMISS.store(false, Ordering::Relaxed); }
            if std::env::var("NO_TT_STORE").is_ok() { FEAT_TT_STORE.store(false, Ordering::Relaxed); }
            if std::env::var("NO_TT_STATIC_EVAL").is_ok() { FEAT_TT_STATIC_EVAL.store(false, Ordering::Relaxed); }
            if std::env::var("NO_SAT_TIEBREAK").is_ok() { FEAT_SAT_TIEBREAK.store(false, Ordering::Relaxed); }
            if std::env::var("NO_QS_CAPTURES").is_ok() { FEAT_QS_CAPTURES.store(false, Ordering::Relaxed); }
            if std::env::var("NO_SINGULAR").is_ok() { FEAT_SINGULAR.store(false, Ordering::Relaxed); }
            if std::env::var("NO_CUCKOO").is_ok() { FEAT_CUCKOO.store(false, Ordering::Relaxed); }
            if std::env::var("NO_4D_HISTORY").is_ok() { FEAT_4D_HISTORY.store(false, Ordering::Relaxed); }
        }
        // Diagnostic audit modes (orthogonal to DISABLE_ALL/NO_XXX).
        if std::env::var("RFP_AUDIT").is_ok() {
            RFP_AUDIT.store(true, Ordering::Relaxed);
            eprintln!("RFP_AUDIT enabled: null-verifying every RFP cutoff (diagnostic, slow)");
        }
    });
}

/// Allocate a zeroed Box on the heap without stack intermediary.
fn alloc_zeroed_box<T>() -> Box<T> {
    unsafe {
        let layout = std::alloc::Layout::new::<T>();
        let ptr = std::alloc::alloc_zeroed(layout) as *mut T;
        if ptr.is_null() { std::alloc::handle_alloc_error(layout); }
        Box::from_raw(ptr)
    }
}

/// Create a helper SearchInfo that shares TT and stop flag with the main thread.
pub(crate) fn create_helper_info(main: &SearchInfo) -> SearchInfo {
    // Use the shared TT directly (avoids allocating a throwaway 1 MB TT
    // and the misleading "TT 1 MB" info string that prints before swap).
    let mut helper = SearchInfo::new_with_tt(main.tt.clone());
    helper.stop = main.stop.clone();         // share the same stop flag
    // Share ponderhit_time so helpers respect the ponderhit deadline set by
    // the UCI thread. If a helper keeps its own AtomicU64 it stays at 0, the
    // helper ignores the deadline entirely, and it only stops when main sets
    // the shared stop flag — burning CPU for the grace window on every
    // ponderhit.
    helper.ponderhit_time = main.ponderhit_time.clone();
    helper.ponderhit_soft = main.ponderhit_soft.clone();
    helper.ponderhit_floor = main.ponderhit_floor.clone();
    helper.ponderhit_stockpile = main.ponderhit_stockpile.clone();
    helper.ponderhit_isoft = main.ponderhit_isoft.clone();
    helper.ph_fl_active = main.ph_fl_active.clone();
    // Share the in-flight post-ponderhit forfeit guard too (same rationale as
    // ponderhit_time). root_fail_low is deliberately NOT shared: it is the
    // MAIN thread's root aspiration state — a helper's own fail-lows must not
    // clobber the instant-reply gate (helpers keep their fresh, inert Arc).
    helper.ponderhit_abs = main.ponderhit_abs.clone();
    helper.global_nodes = main.global_nodes.clone(); // share node counter
    helper.silent = true;                // helpers don't output UCI
    helper.nnue_net = main.nnue_net.clone(); // share NNUE weights (read-only)
    // Create fresh NNUE accumulator for the helper
    if let Some(net) = &helper.nnue_net {
        helper.nnue_acc = Some(crate::nnue::NNUEAccumulator::new(net.hidden_size));
        // Mirror main's threat_stack for v9 nets — helpers must evaluate
        // consistently with main, otherwise shared-TT entries disagree and
        // the search diverges badly at T>1.
        if net.has_threats {
            helper.threat_stack = crate::threat_accum::ThreatStack::new(net.hidden_size);
            helper.threat_stack.active = true;
        }
    }
    helper.time_limit = 0; // helpers don't do time management
    helper.move_overhead = main.move_overhead;
    helper.root_stm = main.root_stm; // kept in sync for potential future stm-aware features
    helper.syzygy = main.syzygy.clone(); // share tablebases (read-only)
    helper.tb_probe_depth = main.tb_probe_depth; // same probe-depth gate as main

    // Seed helpers with the main thread's accumulated, aged history.
    // Cross-engine consensus (SF/Obsidian/Alexandria/
    // PlentyChess): helpers never start from zero — they either share
    // history with main lockless, persist it across `go` calls, or get
    // a copy. Coda spawns helpers per `go`, so we copy from main
    // (which has just been aged ×0.80 at the top of `start_search`).
    //
    // Without this, helpers spend the first few iterations re-learning
    // move ordering from scratch, generating TT entries with worse
    // ordering than main; this both wastes their work AND poisons
    // shared-TT ordering, costing most of the potential SMP Elo.
    // One-time cold seed: copy main's history + corr so the worker's first
    // search isn't ordering-blind. Subsequent searches age the worker's own
    // history (SMP diversity) via refresh_helper_per_go.
    seed_helper_from_main(&mut helper, main);

    helper
}

/// Refresh a helper's per-`go` state from the current main thread: re-share
/// the mutable Arcs (they can be swapped between `go`s — TT resize, a fresh
/// SearchInfo per search, ponderhit deadlines) and seed history/correction
/// tables from main's just-aged copies. Split out of `create_helper_info` so
/// the persistent thread pool can reuse a worker across `go`s: the one-time
/// allocations (NNUE acc, threat stack, table boxes) stay put, only this
/// cheap per-search state is refreshed. Behavior-identical to the old inline
/// copy for the per-`go` spawn path. (Stage 2 will replace the history/corr
/// copy here with in-place aging to keep worker-learned diversity.)
/// State refreshed identically on BOTH the one-time seed and every per-`go`
/// refresh: re-share the mutable Arcs the UCI loop may have swapped (TT on Hash
/// resize; stop/ponderhit/global_nodes on the per-`go` SearchInfo swap), copy
/// the CORRECTION tables from main, and reset the per-search state a fresh
/// helper would have zeroed.
///
/// Corrhist is COPIED from main every go on purpose: it feeds the corrected
/// static eval, so a helper running its OWN corrhist would evaluate differently
/// from main, its shared-TT entries would carry divergent scores, and the
/// search would diverge at T>1 (worth about -8 Elo). Move-ordering history
/// (below) is different — divergence there IS the Lazy-SMP diversity mechanism.
fn refresh_helper_common(helper: &mut SearchInfo, main: &SearchInfo) {
    helper.tt = main.tt.clone();
    helper.stop = main.stop.clone();
    helper.ponderhit_time = main.ponderhit_time.clone();
    helper.ponderhit_soft = main.ponderhit_soft.clone();
    helper.ponderhit_floor = main.ponderhit_floor.clone();
    helper.ponderhit_stockpile = main.ponderhit_stockpile.clone();
    helper.ponderhit_isoft = main.ponderhit_isoft.clone();
    helper.ph_fl_active = main.ph_fl_active.clone();
    helper.ponderhit_abs = main.ponderhit_abs.clone(); // in-flight forfeit guard
    helper.global_nodes = main.global_nodes.clone();
    helper.thread_bmc = main.thread_bmc.clone(); // shared per-thread bmc array (SF cross-thread TM)
    helper.syzygy = main.syzygy.clone();
    helper.root_allow = main.root_allow.clone(); // `go searchmoves` applies to helpers too
    helper.tb_probe_depth = main.tb_probe_depth;

    // Correction tables — SHARED with main (one Arc), so every thread trains
    // and reads the same tables. Replaces the per-go ~3.14 MiB copy whose
    // helper-side updates were discarded after each search.
    helper.corr = main.corr.clone();

    // pawn_hist is position-specific (indexed by pawn hash); a helper's
    // self-accumulated table carries toxic stale ordering across positions
    // (measured -8 Elo at T=4), so it is cleared every go even in Stage 2.
    helper.clear_pawn_hist();
    // Per-search scalars a fresh helper had zeroed.
    helper.nmp_min_ply = 0;
    helper.rfp_audit_active = false;
    helper.max_nodes = 0;
}

/// One-time seed of a freshly-built pool worker from main: cold workers copy
/// main's accumulated (already-aged) history so their first search isn't
/// starting from zero ordering.
pub(crate) fn seed_helper_from_main(helper: &mut SearchInfo, main: &SearchInfo) {
    refresh_helper_common(helper, main);
    helper.history.copy_from(&main.history);
    // Continuation history is SHARED with main (one Arc): move-pattern knowledge
    // every thread can reuse, unlike main/capture history which is the
    // Lazy-SMP diversity source (sharing all three lost 16 Elo, #3590).
    helper.cont = main.cont.clone();
}

/// Per-`go` refresh of a reused pool worker (Stage 2 — SMP diversity). Unlike
/// the seed, the worker KEEPS its own move-ordering `history` across `go`s and
/// AGES it (same ×4/5 decay main applies at search start) instead of recopying
/// main's. Over successive moves each worker's history diverges from main's and
/// from the other workers', which is the Lazy-SMP search-diversity source Coda
/// previously threw away by rebuilding a fresh helper every move. Eval-side
/// state (corrhist) is still copied from main by `refresh_helper_common` for
/// consistency, and pawn_hist is still cleared.
/// The root's legal moves, restricted to `go searchmoves` when one was given.
/// The root fallback move, the TT-move fallback and the forced-move shortcut
/// all read this list, so they can never pick a move outside the restriction.
fn root_moves(board: &Board, info: &SearchInfo) -> crate::movegen::MoveList {
    let legal = generate_legal_moves(board);
    if info.root_allow.is_empty() {
        return legal;
    }
    let mut allowed = crate::movegen::MoveList::new();
    for i in 0..legal.len {
        if info.root_allow.contains(&legal.get(i)) {
            allowed.push(legal.get(i));
        }
    }
    // The UCI layer only passes legal moves, so this is never empty in
    // practice; fall back to all moves rather than search nothing.
    if allowed.len == 0 { legal } else { allowed }
}

pub(crate) fn refresh_helper_per_go(helper: &mut SearchInfo, main: &SearchInfo) {
    refresh_helper_common(helper, main);
    helper.history.age(4, 5);
    // cont is shared; main ages it once per go, helpers must not age it again.
}

/// Per-`go` preparation of a helper `SearchInfo` for a search on `board`:
/// timing zeroed (helpers never manage time), the accumulator rebuilt for the
/// root position, and the few counters `search_helper` does NOT itself reset
/// zeroed (load-bearing when the thread pool reuses a `SearchInfo` across `go`s;
/// a no-op for the fresh per-`go` spawn path). Does NOT set `max_depth` — the
/// caller sets that from main's depth. Threat-stack + the bulk of scratch state
/// are reset inside `search_helper`.
pub(crate) fn prepare_helper_for_search(info: &mut SearchInfo, board: &Board) {
    info.start_time = Instant::now();
    info.time_limit = 0;
    info.soft_limit = 0;
    info.hard_limit = 0;
    info.soft_floor = 0;
    // Reset counters search_helper leaves alone — stale values from a prior
    // pooled search would otherwise leak into the vote if this search completes
    // zero iterations (instant-stop).
    info.completed_depth = 0;
    info.last_score = 0;
    info.sel_depth = 0;
    info.tb_hits = 0;
    // Rebuild the NNUE accumulator for the root position.
    if let Some(acc) = &mut info.nnue_acc {
        acc.reset();
    }
    if let (Some(net), Some(acc)) = (&info.nnue_net, &mut info.nnue_acc) {
        acc.materialize(net, board);
    }
}

/// Run one helper search to completion and return the vote tuple
/// `(nodes, best_move, score, completed_depth, seldepth, tb_hits, ponder)`.
/// Shared verbatim by
/// the per-`go` spawn path and the persistent thread pool so both produce
/// byte-identical helper behavior. `search_helper` ignores its `_limits`
/// (helpers take depth from `info.max_depth` and stop on the shared flag), so
/// a zeroed placeholder is passed.
pub(crate) fn helper_run(
    info: &mut SearchInfo,
    board: &mut Board,
    max_depth: i32,
    thread_id: usize,
) -> (u64, Move, i32, i32, i32, u64, Move) {
    prepare_helper_for_search(info, board);
    info.max_depth = max_depth;
    let placeholder = SearchLimits {
        depth: max_depth, fixed_depth: true, movetime: 0, wtime: 0, btime: 0, winc: 0, binc: 0,
        movestogo: 0, nodes: 0, infinite: false, movetime_floor: 0,
        min_think_ms: 0, abs_clock: 0, tm_credit_ms: 0,
    };
    let mv = search_helper(board, info, &placeholder, thread_id);
    let ponder = if info.pv_len[0] >= 2 { info.pv_table[0][1] } else { NO_MOVE };
    (
        info.nodes,
        mv,
        info.last_score,
        info.completed_depth,
        info.sel_depth,
        info.tb_hits,
        ponder,
    )
}

/// Identity of the NNUE net a `SearchInfo` currently holds (0 if none). The
/// thread pool rebuilds when this changes across `go`s, since each worker's
/// accumulator is sized for a specific net (NNUEFile swap → different net).
pub(crate) fn nnue_net_identity(info: &SearchInfo) -> usize {
    info.nnue_net
        .as_ref()
        .map(|n| std::sync::Arc::as_ptr(n) as *const () as usize)
        .unwrap_or(0)
}

/// Dynamic-TM factor 6: cross-thread best-move instability (Threads > 1 only).
///
/// `window` is one iteration's best-move changes summed over the pool (see
/// `SearchInfo::take_bmc_window`), normalized by the thread count so the factor
/// means "what fraction of the pool changed its mind this iteration", not "how
/// many threads are running". Scales time UP when the pool is collectively
/// still churning — main may have momentarily settled while helpers disagree,
/// which its own stability table cannot see.
///
/// With the live knobs (TM_BMC_INSTAB_BASE 1000, TM_BMC_INSTAB_MULT 2315) the
/// per-iteration range is 1.00 (nobody changed) to 1.00 + 2.315 = 3.32 (every
/// thread changed). That ceiling is a property of the window being ONE
/// iteration wide: a window that banks several iterations of changes has no
/// bound and saturates the multiplier product against tm_max_time.
fn bmc_instability_factor(window: u32, num_threads: usize) -> f64 {
    if num_threads <= 1 {
        return 1.0;
    }
    let base = tp(&TM_BMC_INSTAB_BASE) as f64 / 1000.0;
    let mult = tp(&TM_BMC_INSTAB_MULT) as f64 / 1000.0;
    base + mult * (window as f64) / (num_threads as f64)
}

/// Behind-on-clock budget damp: a multiplier in [TM_BEHIND_FLOOR_PCT/100, 1.0]
/// on the optimum budget, below 1.0 only when our clock trails the
/// opponent's by more than the dead zone. `opp_time == 0` means the GUI did
/// not supply the opponent's clock — neutral.
///
/// Why spend LESS when behind: the base budget already scales with our own
/// clock, so two sides spending the same fraction per move keep their clock
/// RATIO constant and a deficit never closes. Trailing the opponent means the
/// late game, where the time-dependent errors happen, will be played with the
/// smaller clock; banking a little now trades a sliver of middlegame depth for
/// not being the side in time trouble later.
///
/// Derivations (no foreign constants; all from Coda's own TM quantities):
///   * Dead zone 1/TM_DEFAULT_MTG (~4.2% at the default 24): the base budget
///     is clock/mtg, so a deficit of one base move-share is what a single
///     above-average think (the factor product routinely gives 1.5-2x) leaves
///     behind on its own. Below that the "deficit" is per-move noise, and it
///     also absorbs the turn-order offset in the two clocks.
///   * SLOPE 100%: unit elasticity past the dead zone, "x% further behind,
///     x% less spend" — the parameter-free starting point.
///   * FLOOR = the TM_OPT_WINDOW_PCT default (73%): see the tunable comment.
///     With the unit slope the floor binds at ours/theirs ~0.69, i.e. the
///     rule saturates once we hold under ~70% of the opponent's clock.
///
/// Only `opt` is scaled. hard/max stay keyed on our own clock, so a position
/// that genuinely needs time can still get it through the factor product,
/// and the forfeit guard is untouched.
pub fn behind_on_clock_factor(our_time: u64, opp_time: u64) -> f64 {
    if our_time == 0 || opp_time == 0 || our_time >= opp_time {
        return 1.0;
    }
    let ratio = our_time as f64 / opp_time as f64;
    let dead_zone = 1.0 / tp(&TM_DEFAULT_MTG).max(2) as f64;
    let deficit = (1.0 - dead_zone) - ratio;
    if deficit <= 0.0 {
        return 1.0;
    }
    let slope = tp(&TM_BEHIND_SLOPE_PCT).max(0) as f64 / 100.0;
    let floor = (tp(&TM_BEHIND_FLOOR_PCT) as f64 / 100.0).clamp(0.0, 1.0);
    (1.0 - slope * deficit).clamp(floor, 1.0)
}

/// Expected number of moves still to be played at `fullmove` in an increment
/// game, from the median remaining game length in Coda's own lichess games
/// (derivation at the TM_ML_* tunables). Linear in fullmove down to a floor.
pub fn moves_left_estimate(fullmove: u16) -> f64 {
    let slope = tp(&TM_ML_SLOPE_100).max(0) as f64 / 100.0;
    (tp(&TM_ML_START) as f64 - slope * fullmove as f64).max(tp(&TM_ML_FLOOR).max(2) as f64)
}

/// Compute time-management budgets from clock state. Returns
/// (soft, hard, max, soft_floor) all in milliseconds.
///
/// Shared by `start_search` (initial allocation on `go wtime/btime`)
/// and the UCI ponderhit handler (allocation after ponderhit when the
/// ponder search is already running). Keeping both paths on the same
/// helper prevents the formulas from drifting — previously the
/// handler reimplemented the formula and silently lost emergency-mode
/// reduction at time<1s and movestogo-aware caps.
///
/// Inputs: `our_time` and `our_inc` are wtime/winc or btime/binc in
/// ms. `movestogo` is 0 for sudden death. `overhead` is the
/// MoveOverhead UCI option (default 100ms). `ponder_on` is the `Ponder`
/// UCI option state (callers pass `ponder_enabled()`): when true the
/// optimum gets the +25% ponder pre-funding bump (see PONDER_OPT_BUMP_PCT).
/// `opp_time` is the opponent's clock in ms (0 = not supplied): it feeds the
/// behind-on-clock damp on the optimum (see `behind_on_clock_factor`).
pub fn compute_tm_budgets(
    our_time: u64,
    our_inc: u64,
    movestogo: u32,
    overhead: u64,
    fullmove: u16,
    ponder_on: bool,
    opp_time: u64,
) -> (u64, u64, u64, u64) {
    compute_tm_budgets_credited(our_time, our_inc, movestogo, overhead, fullmove,
                                ponder_on, opp_time, 0)
}

/// `compute_tm_budgets` plus `credit_ms` added to the optimum before the hard
/// clamp: the ponder-bank payout (`SearchLimits::tm_credit_ms`). With a zero
/// credit the result is identical to `compute_tm_budgets`.
#[allow(clippy::too_many_arguments)]
pub fn compute_tm_budgets_credited(
    our_time: u64,
    our_inc: u64,
    movestogo: u32,
    overhead: u64,
    fullmove: u16,
    ponder_on: bool,
    opp_time: u64,
    credit_ms: u64,
) -> (u64, u64, u64, u64) {
    // TM windows: opt/hard/max model with a multiplicative factor product —
    // the structure common to modern engines (SF, Obsidian, Hobbes and
    // PlentyChess all run variants of it):
    //
    //   max_time  = clock × 0.60 − overhead   (absolute single-move ceiling)
    //   hard_time = clock × 0.46              (mid-search abort, clamped to max)
    //   opt_time  = (clock/24 + inc × 0.94 − overhead) × 0.73, clamped to hard
    //
    // The dynamic-block factor multiplier scales opt UP toward hard/max, so no
    // separate cap is needed. A wide hard window with bounded factors is
    // deliberate: the alternative (tight hard window, wide factors, explicit
    // cap) clamps most iterations at the cap, which silently swallows the
    // legitimate 4-11x spikes the factors exist to produce.
    //
    // The window fractions and factor constants are Coda's own tunable
    // parameters, tuned and validated on Coda's own search + net (see the TM
    // tunables block near the top of this file; full provenance in
    // docs/license_analysis_2026-07-13.md). They are ordinary tuning values —
    // functional operating points. Everything wrapping them is Coda-original:
    // the no-inc sudden-death caps, adaptive moves-to-go growth, phase-scaling,
    // the ponder bump, the cross-move score-trend and cross-thread-instability
    // factors, and the inc_cover ceiling.
    //
    // Returns (opt, hard, max, soft_floor). soft_floor is kept at a small
    // value (10ms) so the stockpile-prevention sleep — the `soft_floor` wait
    // at the end of the iterative-deepening loop — stays a
    // no-op for movetime-limited searches; the factor multiplier can pull
    // opt × multiplier well below any meaningful floor.
    let time_left = our_time.saturating_sub(overhead).max(1);
    // No-inc TCs require more conservative pacing. With inc, each move
    // costs only `inc` of net time (we regain inc per move). Without
    // inc, every spent second is gone forever. The default 25-moves-left
    // assumption produces ~7s/move on 3+0 (180s base) — but real games
    // run 40-80 moves, so 25-move pacing leaves the engine massively
    // out of time — observed in live play as 8-12s early moves at 3+0 and a
    // forfeit. Use 40 moves at no-inc to pace tighter.
    //
    // At moderate inc the base moves-to-go is deliberately HIGH (i.e. a low
    // base spend, ~2-3% of remaining, matching SF/Obsidian rather than the
    // ~4.8% a 25-move assumption gives). A low baseline is what gives the
    // multiplicative factors headroom to spike 4-5x without forfeiting; spiking
    // off a high baseline just hits the ceiling. The no-inc and explicit-
    // movestogo paths do not use this value.
    // Window fractions (provenance in the header). Read from the (non-core) TM
    // tunables so a TM-cluster SPSA can move them; the defaults reproduce the
    // prior hardcoded values exactly. max_time is the single-move ceiling.
    let max_bank_1000 = tp(&TM_MAX_BANK_1000).max(1) as u64;
    let hard_window_pct = tp(&TM_HARD_WINDOW_PCT).max(1) as u64;
    let opt_window_pct = tp(&TM_OPT_WINDOW_PCT).max(1) as u64;
    let inc_frac_pct = tp(&TM_INC_FRAC_PCT).max(0) as u64;
    let default_moves_to_go = tp(&TM_DEFAULT_MTG).max(2) as u64;

    // No-inc sudden-death TCs need a tighter ceiling. The 60%/46% windows
    // are fine at moderate-inc (each spent ms gets refilled
    // by inc) but catastrophic at 3+0, as seen in live play: at move 6 with a
    // 166s clock, hard_time is 76s; one deep iteration runs to that ceiling
    // and the geometric decay from there reaches flag-fall by move 24.
    // For no-inc sudden death: cap max at 15% of clock, hard at 10%. With
    // movestogo > 0 the explicit count drives allocation, so no extra cap
    // needed there.
    let no_inc_sd = our_inc == 0 && movestogo == 0;
    // Low-inc absolute single-move ceiling (overspend PART2 — see the
    // TM_INC_HARD_MULT tunable comment). Stable across the game: keyed on the
    // constant increment, not on shrinking time_left, so it never flips. Only
    // applied on the inc>0 / non-movestogo path (no_inc_sd has its own tighter
    // 15%/10% caps; movestogo paces from the explicit count).
    let inc_hard_ceiling = if !no_inc_sd && movestogo == 0 {
        our_inc.saturating_mul(tp(&TM_INC_HARD_MULT).max(0) as u64)
            .saturating_add(tp(&TM_INC_HARD_FLOOR_MS).max(0) as u64)
            .max(1)
    } else {
        u64::MAX
    };
    let max_time = if no_inc_sd {
        (time_left * 15 / 100).max(1)
    } else {
        (time_left * max_bank_1000 / 1000).min(inc_hard_ceiling).max(1)
    };
    let hard_time = if no_inc_sd {
        (time_left * 10 / 100).min(max_time).max(1)
    } else {
        (time_left * hard_window_pct / 100).min(max_time).max(1)
    };

    // No-increment pacing never touches the last NO_INC_RESERVE_MS of the
    // clock (at most half of it), so per-move latency in a very long game
    // cannot drain it.
    let paced_time = if no_inc_sd {
        let reserve = (tp(&NO_INC_RESERVE_MS).max(0) as u64).min(time_left / 2);
        (time_left - reserve).max(1)
    } else {
        time_left
    };

    let opt_time_base = if movestogo > 0 {
        // Movestogo: divisor is clamped to [2, default_mtg]. The increment
        // term matters here too — omitting it (while the sudden-death branch
        // credits its 94%) under-allocates ~0.7*inc per move at movestogo+inc
        // TCs, the CCRL-style ones. Same INC_FRAC weighting as the SD branch.
        let divisor = (movestogo as u64).clamp(2, default_moves_to_go);
        let computed = time_left / divisor + our_inc * inc_frac_pct / 100;
        (computed.min(max_time) * opt_window_pct / 100).max(1)
    } else if no_inc_sd {
        // Sudden death, no increment: an even share of the clock (less the
        // latency reserve) over the moves we expect to play,
        //   opt = (clock - reserve) / moves_left   (x phase damp below)
        // with moves_left = max(NO_INC_CAP_FLOOR, TM_ML_NOINC_START - 0.8 fm).
        // The old divisor (34, growing past move 34) divided by the 0.73
        // window and the damp paced as if ~68 moves were left at move 20,
        // where Coda's games have a median of 31; no-increment games ended
        // with 40-77% of the clock unused (e.g. lichess E9lXxHrc, 600+0: 463 s
        // left at the end). Simulated with 15 ms latency per move, a game
        // survives to move ~220 at 60+0; the 10%/15% hard/max caps still
        // bound every move.
        let slope = tp(&TM_ML_SLOPE_100).max(0) as f64 / 100.0;
        let moves_left = (tp(&TM_ML_NOINC_START) as f64 - slope * fullmove as f64)
            .max(tp(&NO_INC_CAP_FLOOR).max(2) as f64);
        let share = (paced_time as f64 / moves_left) as u64;
        share.min(max_time).min(hard_time).max(1)
    } else {
        // Increment, sudden death: an even share of everything still to come
        // -- the clock plus the increments of the moves we expect to play --
        // over those moves:
        //
        //   opt = (clock + F * inc * (moves_left - 1)) / moves_left
        //
        // moves_left comes from Coda's own game lengths (TM_ML_*), so a game
        // that leaves the book at move 21 with a full clock paces from the
        // ~37 moves actually left, not from a fixed divisor. The old form,
        // W * (clock/24 + F * inc), applied the 0.73 window to the increment
        // too and settled at a fixed point of ~10 increments that were never
        // spent (lichess 1+1: 14 s left at move 80); here the late fixed
        // point is ~(1 - F) * moves_left increments, about 2-3. No window: the
        // phase damp below still governs the opening, which is what lost when
        // a moves-left pacing was tried without it (#4663, -6.2).
        let moves_left = moves_left_estimate(fullmove);
        let future_inc = our_inc as f64 * inc_frac_pct as f64 / 100.0 * (moves_left - 1.0);
        let share = ((paced_time as f64 + future_inc) / moves_left) as u64;
        share.min(max_time).min(hard_time).max(1)
    };

    // Opening-phase damp (Hobbes pattern). Without it the opening is grossly
    // overspent: stability is 0 at search start, so the factor multiplier is at
    // its 2.5× maximum on the very first moves, and ten of those can eat an
    // entire 30+0.25 budget before the middlegame. Hobbes embeds the damp in
    // its base — `soft_scale = 0.024 + 0.042 × (1 - exp(-0.045 × fm))`, a
    // ~0.36 → 1.0 ramp. Coda applies the same exponential as a multiplier:
    //
    //   phase_mult = 0.22 + 0.78 × (1 - exp(-0.045 × fullmove))
    //     fm=1:  0.25×
    //     fm=5:  0.38×
    //     fm=10: 0.50×
    //     fm=20: 0.68×
    //     fm=40: ~0.87×
    //
    // The 0.22 floor is load-bearing and was arrived at empirically: a softer
    // floor (0.36, giving 0.39× at fm=1) still left most games overspending the
    // opening. Skip the damp when movestogo > 0 — that path paces from the
    // explicit count.
    let opt_time = if movestogo > 0 {
        opt_time_base
    } else {
        let phase_mult = 0.22 + 0.78 * (1.0 - (-0.045 * fullmove as f64).exp());
        ((opt_time_base as f64) * phase_mult.clamp(0.22, 1.0)) as u64
    };
    // Behind-on-clock damp: spend less when our clock trails the opponent's.
    // Applied to opt only, before the ponder bump, on every clock path
    // (movestogo included — the deficit argument does not depend on how the
    // base share was paced). Neutral when level/ahead or opp_time unknown.
    let opt_time = {
        let behind = behind_on_clock_factor(our_time, opp_time);
        if behind < 1.0 {
            ((opt_time as f64) * behind) as u64
        } else {
            opt_time
        }
    };
    // +25% optimum when the Ponder UCI option is on — SF's ponder-optimum
    // pre-funding semantics, applied on EVERY move when pondering is enabled.
    // The average move is refunded by the pondered time itself (full-charge
    // model) and by the stopOnPonderhit-style instant replies. Those
    // compensators are not optional: the bump only balances as a set with them.
    //
    // Plain const, DELIBERATELY NOT in `tunables!`: OB/fastchess cannot
    // ponder, so SPSA would only ever see this as a dead knob and detune it
    // on noise. Sweep it in a local ponder gauntlet if needed.
    const PONDER_OPT_BUMP_PCT: u64 = 25;
    let opt_time = if ponder_on {
        opt_time + opt_time * PONDER_OPT_BUMP_PCT / 100
    } else {
        opt_time
    };
    let opt_time = (opt_time + credit_ms).max(1).min(hard_time);

    // soft_floor: preserved at a small value (10ms) for stockpile sleep
    // compatibility. The factor multiplier in dynamic TM block can pull
    // soft well below this; there is no other enforced floor.
    let soft_floor: u64 = 10;

    (opt_time, hard_time, max_time, soft_floor)
}

/// A completed root iteration eligible for Lazy-SMP best-thread selection.
#[derive(Clone, Copy)]
struct SmpCandidate {
    mv: Move,
    score: i32,
    depth: i32,
    sel_depth: i32,
    ponder: Move,
    is_main: bool,
}

fn select_smp_candidate(cands: &[SmpCandidate], allow_helper: bool) -> Option<usize> {
    if !allow_helper {
        return cands.iter().position(|c| c.is_main);
    }
    if cands.is_empty() {
        return None;
    }

    // Sum depth-weighted votes per move. The offset keeps the lowest-scoring
    // candidate's vote positive, so depth still breaks equal-score choices.
    let min_score = cands.iter().map(|c| c.score).min().unwrap();
    let mut votes: Vec<(Move, i64)> = Vec::with_capacity(cands.len());
    for c in cands {
        let weight = c.depth as i64 * (c.score as i64 - min_score as i64 + 14);
        if let Some(entry) = votes.iter_mut().find(|(m, _)| *m == c.mv) {
            entry.1 += weight;
        } else {
            votes.push((c.mv, weight));
        }
    }
    let vote_of = |mv: Move| {
        votes
            .iter()
            .find(|(m, _)| *m == mv)
            .map(|(_, weight)| *weight)
            .unwrap_or(0)
    };

    let mut best = 0usize;
    for i in 1..cands.len() {
        let (score, mv, depth) = (cands[i].score, cands[i].mv, cands[i].depth);
        let (best_score, best_move) = (cands[best].score, cands[best].mv);
        if best_score >= MATE_IN_MAX_PLY {
            if score > best_score {
                best = i;
            }
        } else if best_score <= -MATE_IN_MAX_PLY {
            // The current pick is getting mated: any higher score is better,
            // a longer mate or a line that is not lost at all. The branch
            // below excludes mated candidates, so without this a mated first
            // candidate could never be replaced by one that resists longer.
            if score > best_score {
                best = i;
            }
        } else if score >= MATE_IN_MAX_PLY
            || (score > -MATE_IN_MAX_PLY
                && (vote_of(mv) > vote_of(best_move)
                    || (vote_of(mv) == vote_of(best_move) && depth > cands[best].depth)))
        {
            best = i;
        }
    }
    Some(best)
}

/// Run Lazy SMP search: main thread + N-1 helper threads.
pub fn search_smp(board: &mut Board, info: &mut SearchInfo, limits: &SearchLimits, threads: usize) -> Move {
    info.tm_publish_prediction = false;
    let mv = search_smp_inner(board, info, limits, threads);
    if info.tm_publish_prediction {
        // search() published main's score as the next move's cross-move trend
        // baseline before SMP selection ran. When a helper wins the vote,
        // `last_score` now holds the score of the move actually played;
        // re-publish so the next move's trend compares against it, not against
        // main's score for a move we did not play. Identical at T=1.
        info.tm_cross_prev_score = info.last_score;
        publish_reply_prediction(board, info, mv);
    }
    mv
}

/// Record the opponent reply our final PV expects (pv[1]) and the position it
/// is expected in, for the next search's surprise check. Runs after SMP
/// thread selection so the PV is the one that goes with the played move. A
/// played move with no usable pv[1] clears the prediction: a stale one from
/// an earlier move must not be compared against this move's reply.
fn publish_reply_prediction(board: &Board, info: &mut SearchInfo, best: Move) {
    info.tm_predicted_from = 0;
    info.tm_predicted_reply = NO_MOVE;
    if best == NO_MOVE
        || info.pv_len[0] < 2
        || info.pv_table[0][0] != best
        || info.pv_table[0][1] == NO_MOVE
    {
        return;
    }
    let mut after = board.clone();
    after.generate_threat_deltas = false;
    after.generate_pawn_pair_deltas = false;
    if after.make_move(best) {
        info.tm_predicted_from = after.hash;
        info.tm_predicted_reply = info.pv_table[0][1];
    }
}

/// Surprise check at search start: true when the root was reached from the
/// position after our previous played move by a reply OTHER than the one that
/// search's PV predicted. Unrelated roots (new game, `position fen` without
/// moves, analysis jumps) fail the hash match and are never "surprises".
///
/// Not applied when the Ponder option is on. With pondering, our previous PV's
/// reply is the move we pondered, so a surprise is exactly a ponder miss —
/// which already has its own handling (the ponder-miss min-think floor) and
/// sits on top of the +25% ponder opt pre-funding. Ponder TM cannot be
/// measured on OB (no pondering there), so stacking a bonus onto that path
/// would be untestable; keeping ponder-mode budgets identical to before is the
/// conservative choice. (A ponderhit never reaches this check anyway: the
/// pondered root's last move IS the predicted reply, and no new search starts.)
fn reply_was_surprise(board: &Board, info: &SearchInfo) -> bool {
    if ponder_enabled() || info.tm_predicted_reply == NO_MOVE {
        return false;
    }
    match board.undo_stack.last() {
        Some(u) => u.hash == info.tm_predicted_from
            && move_to_uci(u.mv) != move_to_uci(info.tm_predicted_reply),
        None => false,
    }
}

fn search_smp_inner(board: &mut Board, info: &mut SearchInfo, limits: &SearchLimits, threads: usize) -> Move {
    // Advance the TT generation HERE, before spawning helpers — not inside
    // search(). Otherwise helpers write TT entries with the old generation in
    // the microsecond window between spawn and main's new_search() call, and
    // those stale entries then look freshest to replacement. search() does not
    // bump; the single-thread path bumps here too, for consistency.
    info.tt.new_search();
    info.num_threads = threads; // gates the cross-thread instability TM factor

    if threads <= 1 {
        info.global_nodes.store(0, Ordering::Relaxed);
        info.last_flushed_nodes.set(0);
        return search(board, info, limits);
    }

    // Reset the per-thread best-move-change counters for this search.
    for slot in info.thread_bmc.iter().take(threads) {
        slot.store(0, Ordering::Relaxed);
    }

    // Reset shared state.
    // Note: stop flag is cleared by the UCI thread before spawning the search
    // thread, not here. Clearing here races with ponderhit (which sets stop
    // before the search thread starts).
    info.global_nodes.store(0, Ordering::Relaxed); // Reset before helpers start

    // Dispatch the persistent helper pool (Stage 1). Reuses parked worker
    // threads + their SearchInfos across `go` — refreshing per-search state from
    // main via refresh_helper_per_go — instead of spawning `threads-1` fresh
    // threads and allocating ~13 MB of tables per move. Behavior-identical to
    // the old per-go spawn: workers run the same `helper_run`. The pool is
    // dispatched now and collected after main's search + stop below.
    crate::thread_pool::dispatch(threads - 1, info, board, limits.depth);

    // Main thread searches normally
    info.defer_final_info = true;
    let main_move = search(board, info, limits);
    info.defer_final_info = false;
    let main_score = info.last_score;
    let main_depth = info.completed_depth;
    let main_sel_depth = info.sel_depth;

    // Signal all helpers to stop
    info.stop.store(true, Ordering::Relaxed);

    // Collect per-thread candidates.
    // Helpers now also return their 2nd PV move (ponder) so a winning helper
    // can hand uci.rs a consistent bestmove+ponder pair.
    let mut total_nodes = info.nodes;
    let mut cands: Vec<SmpCandidate> = Vec::with_capacity(threads);
    let main_ponder = if info.pv_len[0] >= 2 { info.pv_table[0][1] } else { NO_MOVE };
    if main_move != NO_MOVE && main_depth > 0 {
        cands.push(SmpCandidate {
            mv: main_move,
            score: main_score,
            depth: main_depth,
            sel_depth: main_sel_depth,
            ponder: main_ponder,
            is_main: true,
        });
    }
    for (helper_nodes, mv, score, depth, sel_depth, tb_hits, ponder) in crate::thread_pool::collect() {
        total_nodes += helper_nodes;
        info.tb_hits += tb_hits;
        if mv != NO_MOVE && depth > 0 {
            cands.push(SmpCandidate {
                mv,
                score,
                depth,
                sel_depth,
                ponder,
                is_main: false,
            });
        }
    }
    info.nodes = total_nodes;

    // Nothing completed a real iteration — fall back to main's move (which may
    // itself be NO_MOVE only in pathological instant-stop cases).
    if cands.is_empty() {
        emit_final_info(info, board, total_nodes);
        return main_move;
    }

    // Select the best THREAD, not just the max-vote move (SF get_best_thread):
    // prefer a proven win (shortest mate = highest score); otherwise switch to a
    // thread whose move has more votes (deeper on ties), but never onto a proven
    // loss. Picking a thread (vs a bare move) is what lets us carry a consistent
    // PV/ponder out — the previous `max_by_key(votes)` returned a move with no
    // owning thread, so on any vote-override uci.rs saw pv_table[0][0] != bestmove
    // and dropped the ponder entirely.
    // An explicit fixed-depth request always keeps main's completed result;
    // helpers may be interrupted at a shallower iteration when main finishes.
    let Some(best) = select_smp_candidate(&cands, !limits.fixed_depth) else {
        emit_final_info(info, board, total_nodes);
        return main_move;
    };

    // If a non-main thread won, adopt its move + ponder into info so uci.rs sees
    // pv_table[0][0] == returned bestmove and can emit the ponder. Main's own PV
    // is already in info and richer, so leave it when main wins.
    let winner_mv = cands[best].mv;
    if !cands[best].is_main {
        info.pv_table[0][0] = winner_mv;
        info.last_score = cands[best].score;
        info.completed_depth = cands[best].depth;
        info.sel_depth = cands[best].sel_depth;
        if cands[best].ponder != NO_MOVE {
            info.pv_table[0][1] = cands[best].ponder;
            info.pv_len[0] = 2;
        } else {
            // No ponder from this thread — clear the slot so uci.rs's ponder
            // legality check (which reads pv_table[0][1] without a pv_len gate)
            // fails cleanly instead of emitting a stale ponder.
            info.pv_table[0][1] = NO_MOVE;
            info.pv_len[0] = 1;
        }
    }
    // search() deferred its search-end line. Emit the final thread choice and
    // exact aggregate counters now so the last UCI info agrees with bestmove.
    emit_final_info(info, board, total_nodes);
    winner_mv
}

/// Helper thread search — full aspiration ID loop matching the main
/// thread's `search()`, just silent (no UCI output, no TM).
///
/// Previously this was a stripped-down `negamax(-INF, +INF)` per depth
/// with no aspiration, no score carry, an empty history table, and a
/// `thread_id % 2` depth offset. Cross-engine review (SF/Obsidian/Alexandria/PlentyChess) showed every reference
/// engine runs full aspiration in helpers — aspiration-window variance
/// + slight asynchrony IS the diversity mechanism, not depth offsets.
/// Helpers with full windows search far more nodes per depth than they
/// need to and contribute worse-ordered TT entries.
///
/// History is seeded from main in `create_helper_info` — see comment
/// there. We deliberately do NOT clear it here.
pub(crate) fn search_helper(board: &mut Board, info: &mut SearchInfo, _limits: &SearchLimits, thread_id: usize) -> Move {
    init_feature_flags();

    // History was just seeded from main in create_helper_info — do
    // NOT clear it here. Reset only per-search scratch state.
    info.stats = PruneStats::default();
    info.static_evals = [0; MAX_PLY + 1];
    info.checkers_hint = [(0, 0); MAX_PLY + 1];
    info.eval_hint = [(0, 0); MAX_PLY + 1];
    info.reductions = [0; MAX_PLY + 1];
    info.excluded_move = [NO_MOVE; MAX_PLY + 1];
    info.moved_piece_stack = [0; MAX_PLY + 1];
    info.double_ext_count = [0; MAX_PLY + 1];
    info.cutoff_count = [0; MAX_PLY + 4];
    info.moved_to_stack = [0; MAX_PLY + 1];
    info.pv_table = [[NO_MOVE; MAX_PLY + 1]; MAX_PLY + 1];
    info.pv_len = [0; MAX_PLY + 1];
    info.nodes = 0;
    info.last_flushed_nodes.set(0);
    info.tm_has_data = false;
    info.tm_best_stable = 0;
    info.tm_best_move_changes = 0;
    info.tm_asp_fail_low = 0;
    info.tm_asp_fail_high = 0;
    info.tm_forced_state = ForcedState::None;

    // Mirror search()'s threat setup — helpers must evaluate consistently
    // with main or shared-TT entries disagree and search diverges at T>1.
    // Decide threat REFRESH mode once per search, from the root piece count.
    // Both sides of the contract read the same flag — the generator on the next
    // line and the consumer in `ensure_computed`. Deciding per node would let
    // them disagree and replay from deltas that were never generated.
    {
        let pmax = THREAT_REFRESH_PIECE_MAX.load(Ordering::Relaxed);
        let pieces = board.occupied().count_ones() as i32;
        crate::threat_accum::REFRESH_MODE.store(pmax > 0 && pieces <= pmax, Ordering::Relaxed);
    }
    board.generate_threat_deltas = info.nnue_net.as_ref().is_some_and(|n| n.has_threats)
        && !crate::threat_accum::refresh_mode()
        && crate::threat_accum::eager_generation();
    // Same gate as threats: under lazy generation the accumulator's backward
    // walk regenerates these instead (see materialize_deltas).
    board.generate_pawn_pair_deltas =
        info.nnue_net.as_ref().is_some_and(|n| n.num_pawn_pair_features > 0)
        && !crate::threat_accum::refresh_mode()
        && crate::threat_accum::eager_generation();
    if info.threat_stack.active {
        info.threat_stack.reset();
        if let Some(ref net) = info.nnue_net {
            // The root refresh has to know the net's auxiliary blocks.
            // pp_features is otherwise only assigned inside ensure_computed(),
            // which has not run yet on a fresh stack, so the first search after
            // a net load would refresh the root without its pawn-pair rows and
            // every node would then replay from that base.
            info.threat_stack.pp_features = net.num_pawn_pair_features;
            info.threat_stack.refresh(&net.threat_weights, net.num_threat_features, board, WHITE);
            info.threat_stack.refresh(&net.threat_weights, net.num_threat_features, board, BLACK);
        }
    }
    // Fused PSQ+threat accumulator (NNUEAccumulator::set_threat_fusion):
    // decided per search, after REFRESH_MODE, because it needs the threat
    // deltas that refresh mode stops generating. A mode change invalidates the
    // stack, so rebuild the root here.
    if let (Some(net), Some(acc)) = (&info.nnue_net, &mut info.nnue_acc) {
        acc.set_threat_fusion(info.threat_stack.active && net.threat_fusion_ok()
            && !crate::threat_accum::refresh_mode());
        acc.materialize(net, board);
    }

    let root_legal = root_moves(board, info);
    let mut best_move = if root_legal.len > 0 { root_legal.get(0) } else { NO_MOVE };

    // Iterative deepening with aspiration windows — same flow as main
    // `search()` but no UCI output and no TM decisions. Helpers stop
    // when main sets the shared stop flag.
    let effective_max = info.max_depth.min(ROOT_DEPTH_MAX);
    let mut prev_score = 0i32;
    // Cross-thread TM (concept from SF): track this helper's best-move changes between
    // completed iterations and publish into its own slot of the shared array.
    let mut prev_best = NO_MOVE;
    info.root_prev_best = NO_MOVE;
    let bmc_slot = thread_id.min(info.thread_bmc.len() - 1);
    // Reply to `best_move` from the last COMPLETED iteration. A stopped
    // iteration leaves pv_table[0] holding a partial line, possibly for a
    // different root move, so the ponder move is taken only from finished
    // iterations and pv_table[0] is restored to that pair on exit.
    let mut completed_ponder = NO_MOVE;
    for depth in 1..=effective_max {
        if info.stop.load(Ordering::Relaxed) { break; }
        info.root_depth = depth;

        let score;

        // Aspiration windows (skip for mate scores) — mirrors search().
        if depth >= 4 && prev_score > -MATE_IN_MAX_PLY && prev_score < MATE_IN_MAX_PLY {
            let avg = prev_score;
            let mut delta = tp(&ASP_DELTA) + (avg as i64 * avg as i64 / tp(&ASP_SCORE_DIV) as i64) as i32;
            let mut alpha = (prev_score - delta).max(-INFINITY);
            let mut beta = (prev_score + delta).min(INFINITY);
            let mut asp_depth = depth;
            #[allow(unused_assignments)]
            let mut asp_result = prev_score;
            loop {
                let result = negamax(board, info, alpha, beta, asp_depth, 0, false);
                if info.stop.load(Ordering::Relaxed) {
                    asp_result = result;
                    break;
                }
                if result <= alpha {
                    info.tm_asp_fail_low = info.tm_asp_fail_low.saturating_add(1);
                    beta = (3 * alpha + 5 * beta) / 8;
                    alpha = (result - delta).max(-INFINITY);
                } else if result >= beta {
                    info.tm_asp_fail_high = info.tm_asp_fail_high.saturating_add(1);
                    alpha = (5 * alpha + 3 * beta) / 8;
                    beta = (result + delta).min(INFINITY);
                    asp_depth = (asp_depth - 1).max(1);
                } else {
                    asp_result = result;
                    break;
                }
                delta += delta / 2;
            }
            score = asp_result;
        } else {
            score = negamax(board, info, -INFINITY, INFINITY, depth, 0, false);
        }

        if info.stop.load(Ordering::Relaxed) { break; }

        if info.pv_len[0] > 0 {
            best_move = info.pv_table[0][0];
        }
        completed_ponder = if info.pv_len[0] >= 2 && info.pv_table[0][0] == best_move {
            info.pv_table[0][1]
        } else {
            NO_MOVE
        };
        // Publish a best-move change (vs the previous completed iteration) into
        // this helper's cross-thread bmc slot.
        if prev_best != NO_MOVE && best_move != prev_best {
            info.thread_bmc[bmc_slot].fetch_add(1, Ordering::Release);
        }
        prev_best = best_move;
        prev_score = score;
        info.last_score = score;
        info.root_decided = depth >= tp(&SE_ROOT_DECIDED_DEPTH)
            && !is_decisive(score)
            && score.abs() >= tp(&SE_ROOT_DECIDED_CP);
        info.completed_depth = depth;
    }

    // Hand back the completed iteration's pair, not a stopped iteration's
    // partial PV (helper_run reads pv_table[0][1] as the ponder move).
    info.pv_table[0][0] = best_move;
    info.pv_table[0][1] = completed_ponder;
    info.pv_len[0] = if completed_ponder != NO_MOVE { 2 } else if best_move != NO_MOVE { 1 } else { 0 };

    best_move
}

/// How many plies of PV the reporting path should try to show.
///
/// For an ordinary score there is no ground truth, so the line is grown to a
/// little past the completed depth. A decisive score is different: it *states*
/// the length of the line it is claiming.
///
/// * A mate score is `MATE_SCORE - plies_to_mate` (the inverse of the encoding
///   in `tt::format_uci_score`), so the PV is exactly that many plies.
/// * A tablebase score is `TB_WIN - plies_to_the_probed_node` (search.rs stores
///   it that way at the interior probe), so the PV runs to the node where the
///   table answered and stops — there is no searched continuation past it.
///
/// Padding past either point prints moves the score does not vouch for: a TT
/// walk that has wandered off the proved line mates later than announced, or
/// wanders out of the tablebase entirely. Stopping short of it announces a
/// mate the line never delivers. So a decisive score pins the target exactly
/// instead of padding to depth.
fn pv_target_plies(score: i32, depth: i32) -> usize {
    if is_mate_score(score) {
        (MATE_SCORE - score.abs()).max(0) as usize
    } else if is_decisive(score) {
        (TB_WIN - score.abs()).max(0) as usize
    } else {
        depth.max(0) as usize + 5
    }
}

/// Build the UCI PV string from `info.pv_table[0]`, extended via the TT when the
/// stored line is shorter than `target_depth` (`score` is the line's own
/// score: it sets the target for mate lines). Mirrors the per-iteration PV
/// extraction in the ID loop EXACTLY (same legality guard — printing an illegal
/// PV move is a critical bug, see the ID-loop comment). Stops at the first move
/// not legal in the walked position and at threefold repetition. Used for the
/// final search-end info line so the LAST line a GUI sees carries a full,
/// bestmove-consistent PV (some broadcast parsers, e.g. CCRL, show the PV from
/// the latest info line, so a PV-less final line displayed as a short/empty PV).
fn build_pv_string(info: &SearchInfo, board: &Board, target_depth: i32, score: i32) -> String {
    let mut pv_str = String::new();
    let mut seen_hashes: Vec<u64> = board.undo_stack.iter().map(|u| u.hash).collect();
    seen_hashes.push(board.hash);
    let mut pv_board = board.clone();
    let mut pv_moves = 0usize;

    let pv_len = info.pv_len[0].min(MAX_PLY);
    for i in 0..pv_len {
        let pv_mv = info.pv_table[0][i];
        if pv_mv == NO_MOVE
            || !crate::movepicker::is_pseudo_legal(&pv_board, pv_mv)
            || !pv_board.is_legal(pv_mv, pv_board.pinned(), pv_board.checkers())
        {
            break;
        }
        pv_board.make_move(pv_mv);
        // Emit the move BEFORE testing for the repetition it creates: the
        // move is legal and is the engine's actual choice, so dropping it
        // loses information and, when a line repeats on its second move,
        // collapses the whole PV to a single ply.
        if !pv_str.is_empty() { pv_str.push(' '); }
        pv_str.push_str(&pv_board.uci_move(pv_mv));
        pv_moves += 1;
        if seen_hashes.iter().filter(|&&h| h == pv_board.hash).count() >= 2 { break; }
        seen_hashes.push(pv_board.hash);
    }

    {
        let target = pv_target_plies(score, target_depth);
        while pv_moves < target {
            // The current position's hash is already in `seen_hashes` (the
            // table walk above pushed it, or it is the root). Pushing it again
            // here, as this loop used to, counted the junction twice and cut the
            // PV at its first return there as if it were a threefold.
            if pv_board.halfmove >= 100 { break; }

            let pv_tt = info.tt.probe(pv_board.hash);
            if !pv_tt.hit || pv_tt.best_move == NO_MOVE { break; }
            let pv_legal = generate_legal_moves(&pv_board);
            let mut found = NO_MOVE;
            for i in 0..pv_legal.len {
                let m = pv_legal.get(i);
                if move_matches(m, pv_tt.best_move) {
                    found = m;
                    break;
                }
            }
            if found == NO_MOVE { break; }
            if !pv_str.is_empty() { pv_str.push(' '); }
            pv_str.push_str(&pv_board.uci_move(found));
            pv_board.make_move(found);
            pv_moves += 1;
            if seen_hashes.iter().filter(|&&h| h == pv_board.hash).count() >= 2 { break; }
            seen_hashes.push(pv_board.hash);
        }
    }

    pv_str
}

fn emit_final_info(info: &SearchInfo, board: &Board, nodes: u64) {
    if info.silent || info.completed_depth <= 0 {
        return;
    }

    let elapsed = info.start_time.elapsed().as_millis() as u64;
    let nps = if elapsed > 0 { nodes * 1000 / elapsed } else { 0 };
    let score_str = crate::tt::format_uci_score(info.last_score, crate::tt::wdl_material(board));
    let pv_str = build_pv_string(info, board, info.completed_depth, info.last_score);
    if pv_str.is_empty() {
        println!(
            "info depth {} seldepth {} {} nodes {} nps {} time {} hashfull {} tbhits {}",
            info.completed_depth, info.sel_depth, score_str,
            nodes, nps, elapsed, info.tt.hashfull(), info.tb_hits
        );
    } else {
        println!(
            "info depth {} seldepth {} {} nodes {} nps {} time {} hashfull {} tbhits {} pv {}",
            info.completed_depth, info.sel_depth, score_str,
            nodes, nps, elapsed, info.tt.hashfull(), info.tb_hits, pv_str
        );
    }
}

/// Run iterative deepening search.
pub fn search(board: &mut Board, info: &mut SearchInfo, limits: &SearchLimits) -> Move {
    init_feature_flags();

    // Enable threat delta generation if we have a threat net
    // Decide threat REFRESH mode once per search, from the root piece count.
    // Both sides of the contract read the same flag — the generator on the next
    // line and the consumer in `ensure_computed`. Deciding per node would let
    // them disagree and replay from deltas that were never generated.
    {
        let pmax = THREAT_REFRESH_PIECE_MAX.load(Ordering::Relaxed);
        let pieces = board.occupied().count_ones() as i32;
        crate::threat_accum::REFRESH_MODE.store(pmax > 0 && pieces <= pmax, Ordering::Relaxed);
    }
    board.generate_threat_deltas = info.nnue_net.as_ref().is_some_and(|n| n.has_threats)
        && !crate::threat_accum::refresh_mode()
        && crate::threat_accum::eager_generation();
    // Same gate as threats: under lazy generation the accumulator's backward
    // walk regenerates these instead (see materialize_deltas).
    board.generate_pawn_pair_deltas =
        info.nnue_net.as_ref().is_some_and(|n| n.num_pawn_pair_features > 0)
        && !crate::threat_accum::refresh_mode()
        && crate::threat_accum::eager_generation();

    // Initialize root position threat accumulator
    if info.threat_stack.active {
        info.threat_stack.reset();
        if let Some(ref net) = info.nnue_net {
            // The root refresh has to know the net's auxiliary blocks.
            // pp_features is otherwise only assigned inside ensure_computed(),
            // which has not run yet on a fresh stack, so the first search after
            // a net load would refresh the root without its pawn-pair rows and
            // every node would then replay from that base.
            info.threat_stack.pp_features = net.num_pawn_pair_features;
            info.threat_stack.refresh(&net.threat_weights, net.num_threat_features, board, WHITE);
            info.threat_stack.refresh(&net.threat_weights, net.num_threat_features, board, BLACK);
        }
    }
    // Fused PSQ+threat accumulator (NNUEAccumulator::set_threat_fusion):
    // decided per search, after REFRESH_MODE, because it needs the threat
    // deltas that refresh mode stops generating. A mode change invalidates the
    // stack, so rebuild the root here.
    if let (Some(net), Some(acc)) = (&info.nnue_net, &mut info.nnue_acc) {
        acc.set_threat_fusion(info.threat_stack.active && net.threat_fusion_ok()
            && !crate::threat_accum::refresh_mode());
        acc.materialize(net, board);
    }

    info.start_time = Instant::now();
    // Note: stop flag AND ponderhit_time are cleared by the UCI thread before
    // spawning the search thread, not here. Clearing here races with ponderhit:
    // if ponderhit arrives in the ~ms between `go ponder` and this line, UCI
    // sets ponderhit_time → search() clobbers it → ponder runs truly infinite →
    // wait-loop → eventual time forfeit (observed at blitz TC).
    info.nodes = 0;
    info.last_flushed_nodes.set(0);
    // Note: global_nodes reset is done by callers (search_smp, bench) to avoid
    // clobbering helper thread contributions in SMP mode.
    info.sel_depth = 0;
    info.root_stm = board.side_to_move;

    // SNAP forensics: populate the traced line's per-ply hashes + moves from
    // CODA_TRACE_LINE (space-separated UCI moves, interpreted from THIS root).
    // One-shot per process (harness spawns a fresh engine per position).
    if info.trace_hashes.is_empty() {
        if let Ok(line) = std::env::var("CODA_TRACE_LINE") {
            if !line.trim().is_empty() {
                let mut wb = board.clone();
                for tok in line.split_whitespace() {
                    let legal = generate_legal_moves(&wb);
                    let mut found = NO_MOVE;
                    for i in 0..legal.len {
                        let m = legal.get(i);
                        if move_to_uci(m) == tok { found = m; break; }
                    }
                    if found == NO_MOVE {
                        eprintln!("TRACE error: move {} not legal on line; tracing disabled", tok);
                        info.trace_hashes.clear();
                        info.trace_line_mv.clear();
                        break;
                    }
                    info.trace_hashes.push(wb.hash);
                    info.trace_line_mv.push(found);
                    wb.make_move(found);
                }
                if !info.trace_hashes.is_empty() {
                    eprintln!("TRACE armed: {} plies", info.trace_hashes.len());
                }
            }
        }
    }

    // Age history tables (×0.80) to preserve useful move ordering from prior searches.
    // Correction history PERSISTS across `go` (cleared on ucinewgame only, in
    // uci.rs) — as it does in every engine surveyed. This only pays off given
    // the full-error corrhist updates: under a tight error pre-clamp the table
    // converges too slowly for persistence to matter, but with them each move
    // starts from a warm eval calibration.
    info.history.age(4, 5);
    info.cont.age(4, 5);
    info.stats = PruneStats::default();
    // Age pawn history (×0.80, matching main/capture history aging)
    for entry in info.pawn_hist.iter_mut() {
        for piece in entry.iter_mut() {
            for val in piece.iter_mut() {
                *val = (*val as i32 * 4 / 5) as i16;
            }
        }
    }
    // Clear static evals, excluded moves, depth tracking
    info.static_evals = [0; MAX_PLY + 1];
    info.checkers_hint = [(0, 0); MAX_PLY + 1];
    info.eval_hint = [(0, 0); MAX_PLY + 1];
    info.depth_nodes = [0; MAX_PLY + 1];
    info.completed_depth = 0;
    // Reset the shared instant-reply gate inputs for THIS search. The UCI
    // thread also clears both before spawning (belt-and-braces there); this
    // reset covers non-UCI callers and reuse. Unlike the ponderhit deadline
    // trio (which the UCI thread WRITES on ponderhit and must not be
    // clobbered here), these are only ever written by the search thread —
    // a ponderhit racing this line reads 0/false, which conservatively
    // blocks the instant reply. Stale values from the PREVIOUS search must
    // never satisfy the gate (double-ponderhit guard).
    // Same store order as the per-iteration publish below: stability first,
    // depth (the consumer's Acquire flag) last, so the invalidating depth == 0
    // can never be observed alongside a stability from a previous search.
    info.ponder_stability.store(0, std::sync::atomic::Ordering::Relaxed);
    info.ponder_depth.store(0, std::sync::atomic::Ordering::Release);
    info.root_fail_low.store(false, std::sync::atomic::Ordering::Relaxed);
    if !info.silent {
        info.ph_fl_active.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    info.ph_fl_extensions = 0;
    info.reductions = [0; MAX_PLY + 1];
    info.excluded_move = [NO_MOVE; MAX_PLY + 1];
    info.moved_piece_stack = [0; MAX_PLY + 1];
    info.double_ext_count = [0; MAX_PLY + 1];
    info.cutoff_count = [0; MAX_PLY + 4];
    info.moved_to_stack = [0; MAX_PLY + 1];
    info.pv_table = [[NO_MOVE; MAX_PLY + 1]; MAX_PLY + 1];
    info.pv_len = [0; MAX_PLY + 1];
    info.root_prev_best = NO_MOVE;
    // Clear TM state
    info.tm_prev_best = NO_MOVE;
    info.tm_prev_score = 0;
    info.tm_best_stable = 0;
    info.tm_best_move_changes = 0;
    info.tm_asp_fail_low = 0;
    info.tm_asp_fail_high = 0;
    info.tm_forced_state = ForcedState::None;
    info.tm_has_data = false;
    info.tm_dbg = TmDbg::default(); // else a factor-block-less move logs stale factors
    // Reset per-root-move node counts
    for v in info.root_move_nodes.iter_mut() { *v = 0; }

    // Reset and initialize NNUE accumulator for root position
    if let Some(acc) = &mut info.nnue_acc {
        acc.reset();
    }
    // Materialize root accumulator (populates Finny table)
    if let (Some(net), Some(acc)) = (&info.nnue_net, &mut info.nnue_acc) {
        acc.materialize(net, board);
    }

    // Time management
    let (our_time, our_inc) = if board.side_to_move == WHITE {
        (limits.wtime, limits.winc)
    } else {
        (limits.btime, limits.binc)
    };
    // Opponent's clock (0 when the GUI sent only ours) — behind-on-clock damp.
    let opp_time = if board.side_to_move == WHITE { limits.btime } else { limits.wtime };

    // SearchInfo persists across `go` commands.
    // Without explicit reset, stale soft_limit/hard_limit from a prior
    // `go wtime/btime` leak into subsequent `go movetime`, `go depth`, or
    // `go nodes` — the dynamic-TM gate then scales them and can break the
    // ID loop early. Zero all four unconditionally up-front; each branch
    // below sets only the ones it needs.
    info.time_limit = 0;
    info.soft_limit = 0;
    info.hard_limit = 0;
    info.soft_floor = 0;
    info.tm_no_inc = false;
    info.tm_baseline = 0;
    info.abs_deadline = 0;
    // tm_max_time belongs in this reset even though it is latent today (every
    // soft_limit setter also sets it) — it is one refactor away from being a
    // stale clamp.
    info.tm_max_time = 0;
    // The clock-classification pair was previously left OUT of this reset and
    // written only by the `our_time > 0` branch below, so on any other branch
    // it described a search that had already finished. Reset with the rest of
    // the group; the branches that need it set it.
    info.tm_our_inc = 0;
    info.tm_time_left = 0;
    info.tm_behind_dbg = 1.0;
    info.tm_surprise = false;

    if limits.infinite {
        // No budget is in force: soft/hard/floor stay zero from the reset
        // above, and every dynamic-TM consumer is gated on `soft_limit > 0`.
        //
        // But RECORD the clock classification when the GUI supplied a clock.
        // `go ponder` carries the real wtime/btime/winc/binc — uci.rs only
        // forces `infinite` on the copy it hands the search — and our clock
        // does not tick while we ponder, so these are exactly the inputs the
        // post-ponderhit arming block will later budget from. Leaving them at
        // the reset defaults left `tm_no_inc` false at a genuinely
        // no-increment TC, which sent the post-hit multiplier ceiling down the
        // inc-cover branch with an increment of zero — a branch that exists to
        // discriminate SMALL increments and was never sized for the absence of
        // one. Classifying here fixes that without touching any budget.
        //
        // Inert for plain `go infinite` analysis (nothing ever sets
        // soft_limit there) and for the bench, which supplies no clock at all.
        if our_time > 0 {
            info.tm_our_inc = our_inc;
            info.tm_time_left = our_time.saturating_sub(info.move_overhead).max(1);
            // Same predicate as the `our_time > 0` branch below — one
            // definition of "no increment", evaluated from the clocks the GUI
            // actually supplied rather than from whatever the previous search
            // left behind.
            info.tm_no_inc = our_inc == 0 && limits.movestogo == 0;
        }
    } else if limits.movetime > 0 {
        // `movetime` is a hard limit on the reply as the GUI measures it, so
        // the search has to end early enough to stop, unwind and print within
        // it. Searching the full movetime left no room: at `go movetime 250`
        // under load (16 threads, load 21) replies arrived at median 263 ms,
        // p99 331, max 343 -- the stop is only polled every 4096 nodes, which
        // is several ms on a loaded core -- and a 9.7k-game st=0.25 round
        // robin with a 100 ms tolerance lost 4% of games on time. Take
        // MoveOverhead off, as the clock path does, but never more than a
        // fifth of the movetime: a short movetime keeps most of its budget,
        // and a fifth of 250 ms (50 ms) still covers the measured p99 overrun
        // (81 ms) once added to the GUI's own tolerance. A fifth turned out
        // to be far too much at longer movetimes: at 0.5 s/move the cap equals
        // the default 100 ms overhead, so Coda searched 0.40 s where the field
        // searches ~0.50 s (Adam's 0.5 s/move RR, 2026-11-16), a ~20% time
        // handicap on fixed-time rating lists. With no margin at all, replies at
        // `go movetime 500` overran by median 13 / p90 32 / max 45 ms at load 17,
        // so a twentieth (25 ms at 0.5 s, 12 ms at 0.25 s) plus a GUI tolerance
        // of the usual 100 ms covers the measured overruns, including the 81 ms
        // p99 above. Only for a plain
        // `go movetime`: the ponderhit fresh-search also arrives as a movetime,
        // but it is already budgeted from the clock and carries abs_clock.
        let margin = if limits.abs_clock == 0 {
            info.move_overhead.min(limits.movetime / 20)
        } else {
            0
        };
        info.time_limit = (limits.movetime - margin).max(1);
        // Respect caller-supplied minimum think time (ponderhit fresh-search uses
        // this to enforce the increment floor; plain `go movetime` callers leave
        // it at 0 so they get exactly the movetime they asked for).
        info.soft_floor = limits.movetime_floor.min(limits.movetime);
        // Absolute forfeit guard when a real clock was supplied (ponderhit
        // fresh-search sets abs_clock). Plain `go movetime` leaves abs_clock=0
        // (no clock concept) and is unaffected.
        if limits.abs_clock > 0 {
            const FORFEIT_MARGIN_MS: u64 = 50;
            let reserve = info.move_overhead + FORFEIT_MARGIN_MS;
            info.abs_deadline = limits.abs_clock.saturating_sub(reserve).max(1);
        }
    } else if our_time > 0 {
        let (soft, hard, max_time, soft_floor) =
            compute_tm_budgets_credited(our_time, our_inc, limits.movestogo, info.move_overhead,
                                        board.fullmove, ponder_enabled(), opp_time,
                                        limits.tm_credit_ms);
        info.soft_limit = soft;
        info.hard_limit = hard;
        info.tm_max_time = max_time;
        info.tm_our_inc = our_inc;
        info.tm_time_left = our_time.saturating_sub(info.move_overhead).max(1);
        info.tm_behind_dbg = behind_on_clock_factor(our_time, opp_time);
        info.tm_surprise = reply_was_surprise(board, info);
        info.soft_floor = soft_floor;
        // Apply ponder-miss min-think floor (set by uci.rs when the prior
        // search was an abandoned ponder). Caps at hard_limit so we never
        // floor above the absolute deadline. uci.rs is responsible for the
        // time-pressure safety cap (don't burn >2% of clock on a floor).
        if limits.min_think_ms > 0 {
            let floor = limits.min_think_ms.min(hard);
            info.soft_limit = info.soft_limit.max(floor);
            info.soft_floor = info.soft_floor.max(floor);
        }
        info.tm_no_inc = our_inc == 0 && limits.movestogo == 0;
        info.time_limit = hard; // search uses hard as absolute limit
        // ABSOLUTE forfeit guard: never spend past (clock - overhead - margin).
        // This is the hard ceiling that makes flagging impossible regardless of
        // the soft/hard budget or any overrun. Plain `go wtime/btime`: start_time
        // is the clock-start, so the guard is our_time minus overhead and a small
        // safety margin (covers the 4096-node check granularity + I/O latency).
        // The ponderhit path overrides this with a baseline-adjusted value.
        {
            const FORFEIT_MARGIN_MS: u64 = 50;
            let reserve = info.move_overhead + FORFEIT_MARGIN_MS;
            info.abs_deadline = our_time.saturating_sub(reserve).max(1);
        }
        info.tm_has_data = false;
        info.tm_best_stable = 0;
        info.tm_best_move_changes = 0;
        info.tm_asp_fail_low = 0;
        info.tm_asp_fail_high = 0;
    } else if !limits.infinite {
        // No clock info (e.g. `go depth N` or `go nodes N`). Already zeroed
        // above; explicit reset kept for clarity.
        info.time_limit = 0;
    }

    info.max_depth = if limits.depth > 0 { limits.depth } else { ROOT_DEPTH_MAX };
    info.max_nodes = limits.nodes;

    // TT generation is advanced by the entry-point caller (search_smp or
    // datagen), not here — see the generation note at the top of search_smp.

    let mut best_move = NO_MOVE;
    let mut prev_score = 0i32;

    // Stable PV snapshot. Updated only at the end of a *completed* iteration.
    // On a mid-iteration interrupt (should_stop fires inside negamax) we
    // restore from this so `best_move` and `pv_table[0]` stay consistent —
    // otherwise the bestmove emit can pair the prior iteration's best_move
    // with the current iteration's *partial* pv_table[0][1], producing a
    // ponder move that doesn't apply to the actual position-after-best
    // (this cost a forfeited game in live play).
    let mut stable_pv_len: usize = 0;
    let mut stable_pv: [Move; MAX_PLY + 1] = [NO_MOVE; MAX_PLY + 1];

    // The best root PV seen during the CURRENT iteration (captured after
    // each aspiration search, so a widening re-search or a mid-iteration abort
    // can't wipe a proven fail-high move). On abort we bank this deepest
    // completed root result instead of reverting to the previous iteration's
    // shallower `stable_pv`. pv_table[0] is internally paired (move + its
    // ponder), so banking it never reintroduces the old-move/new-ponder
    // mismatch described above. iter_pv_len is declared fresh each iteration; the array
    // is reused (only iter_pv[..iter_pv_len] is ever read).
    let mut iter_pv: [Move; MAX_PLY + 1] = [NO_MOVE; MAX_PLY + 1];

    // Get a fallback move and keep the legal list for final validation
    let root_legal = root_moves(board, info);
    if root_legal.len > 0 {
        best_move = root_legal.get(0);
        // Prefer the TT move (the previous search's best for this
        // position) over raw movegen order as the
        // emergency fallback — nearly free, and the move actually emitted
        // if abs_deadline expires before depth 1 completes.
        let tt_entry = info.tt.probe(board.hash);
        if tt_entry.hit && tt_entry.best_move != NO_MOVE {
            for i in 0..root_legal.len {
                if root_legal.get(i) == tt_entry.best_move {
                    best_move = tt_entry.best_move;
                    break;
                }
            }
        }
    }

    // Forced move: only one legal move, skip full search (just return it quickly).
    // Still search to depth 1 for a score to display, but cap time at 10ms.
    if root_legal.len == 1 && (info.soft_limit > 0 || info.time_limit > 0) {
        info.soft_limit = 10;
        info.hard_limit = 10;
        info.time_limit = 10;
        info.soft_floor = 0;
    }

    let effective_max = info.max_depth.min(ROOT_DEPTH_MAX);
    for depth in 1..=effective_max {
        if info.should_stop() { break; }
        info.root_depth = depth;
        info.sel_depth = 0; // P2.8: reset per iteration (consensus) — the info line then reports THIS iteration's seldepth, not a whole-search running max
        let mut iter_pv_len: usize = 0; // P1.4: fresh best-PV snapshot per iteration
        // Ponderhit check: stop between iterations (not mid-search) to avoid
        // partial TT entries and PV inconsistency. The engine completes the
        // current iteration fully before stopping, producing clean state.
        // Publish protocol: the ponderhit deadline
        // trio (hard=ponderhit_time, soft=ponderhit_soft, floor=
        // ponderhit_floor) is published by the UCI thread as
        //   floor (Relaxed) → soft (Relaxed) → hard (Release)
        // so hard is the publish flag. We load hard with Acquire FIRST and
        // read soft/floor ONLY after observing hard != 0 — the Acquire pairs
        // with the Release store, guaranteeing both Relaxed-stored fields
        // are visible. Do NOT key the arming off soft alone: on ARM that can
        // observe soft > 0 with a STALE floor == 0 (killing the stockpile
        // floor) or a stale hard == 0.
        let ph = info.ponderhit_time.load(std::sync::atomic::Ordering::Acquire);
        if ph > 0 {
            if info.start_time.elapsed().as_millis() as u64 >= ph {
                break;
            }
            // Post-ponderhit dynamic TM setup. If UCI just stored a soft deadline
            // AND the search has no soft_limit yet (i.e. this started as
            // `go ponder` with no time budget), arm dynamic TM from here onward.
            // Without this, the loop only honours the hard deadline and burns
            // the full ~5s at 60+2 even on stable positions where a 2-3s emit
            // would suffice. The floor (≈ inc-overhead) prevents instant-emit
            // when stability has been confidently held through ponder.
            // (soft stays 0 on the `go ponder movetime` path — no arming there.)
            let ph_soft = info.ponderhit_soft.load(std::sync::atomic::Ordering::Relaxed);
            if ph_soft > 0 && info.soft_limit == 0 {
                let now = info.start_time.elapsed().as_millis() as u64;
                let soft_remaining = ph_soft.saturating_sub(now).max(1);
                let hard_remaining = if ph > now { ph - now } else { soft_remaining };
                let hard_remaining = hard_remaining.max(soft_remaining);
                // Anti-stockpile floor — NOT the post-hit slice. The slice
                // (`ponderhit_floor`) is what `should_stop` bands against and
                // is by construction the whole remaining budget, so using it
                // here pinned soft_floor to soft_limit: every ID-loop break
                // below 1.0× soft landed in the stockpile sleep instead of a
                // deeper iteration. `ponderhit_stockpile` is
                // `compute_tm_budgets`' own small floor, capped at the
                // remaining budget so it can never exceed it.
                let floor = info.ponderhit_stockpile.load(std::sync::atomic::Ordering::Relaxed)
                    .min(soft_remaining);
                info.tm_baseline = now;
                info.soft_limit = soft_remaining;
                info.hard_limit = hard_remaining;
                info.soft_floor = floor;
                // Init tm_max_time on the ponder path. The dynamic-TM consumer
                // caps via .min(tm_max_time), and nothing else sets it on
                // `go ponder` (both the up-front reset and the infinite branch
                // skip it), so it would carry 0 → min(soft*mult,0).max(1) = 1ms
                // → instant emit. This bites at inc>=500 (the dynamic-TM path);
                // the gate removal above handles the inc<500 path. Both are
                // needed and independent.
                info.tm_max_time = hard_remaining;
            }
        }
        let iter_start = std::time::Instant::now();

        let score;

        // Aspiration windows (skip for mate scores)
        if depth >= 4 && prev_score > -MATE_IN_MAX_PLY && prev_score < MATE_IN_MAX_PLY {
            // Eval-dependent aspiration delta: wider for extreme scores.
            // With the live knobs (ASP_DELTA 11, ASP_SCORE_DIV 12000):
            // calm (avg~0) delta=11, winning (avg~500) delta=31,
            // crushing (avg~1000) delta=94.
            let avg = prev_score;
            let mut delta = tp(&ASP_DELTA) + (avg as i64 * avg as i64 / tp(&ASP_SCORE_DIV) as i64) as i32;
            let mut alpha = (prev_score - delta).max(-INFINITY);
            let mut beta = (prev_score + delta).min(INFINITY);
            let mut asp_depth = depth;
            #[allow(unused_assignments)]
            let mut asp_result = prev_score;

            loop {
                let result = negamax(board, info, alpha, beta, asp_depth, 0, false);

                // Capture this search's root PV before the widening
                // re-search (or an abort) wipes it. A fail-high search populates
                // pv_table[0] with a proven-better move; a fail-low leaves
                // pv_len[0]==0 (no move raised alpha), so nothing to bank there.
                if info.pv_len[0] > 0 {
                    iter_pv_len = info.pv_len[0].min(iter_pv.len());
                    iter_pv[..iter_pv_len].copy_from_slice(&info.pv_table[0][..iter_pv_len]);
                }

                if info.should_stop() {
                    asp_result = result;
                    break;
                }

                if result <= alpha {
                    info.tm_asp_fail_low = info.tm_asp_fail_low.saturating_add(1);
                    info.stats.ts_asp_fail_low += 1;
                    // P1 (ponder instant-reply gate): root is failing low —
                    // publish it so a ponderhit arriving NOW does not
                    // instant-emit the destabilized pondered conclusion
                    // (SF pattern: fail-low revokes
                    // stopOnPonderhit). Cleared when the re-search resolves
                    // below. Relaxed: independent bool gate, no dependent
                    // data (see field doc).
                    info.root_fail_low.store(true, std::sync::atomic::Ordering::Relaxed);
                    // Search-side half of the same veto, plus the post-hit
                    // deadline extension: see ph_fl_on_root_fail_low, which
                    // keeps the soft-band suspension (safety) and the
                    // deadline inflation (a capped budget) independent.
                    info.ph_fl_on_root_fail_low();
                    // Fail low: contract beta aggressively toward alpha, widen alpha
                    beta = (3 * alpha + 5 * beta) / 8;
                    alpha = (result - delta).max(-INFINITY);
                } else if result >= beta {
                    info.tm_asp_fail_high = info.tm_asp_fail_high.saturating_add(1);
                    info.stats.ts_asp_fail_high += 1;
                    // Fail high: contract alpha toward beta, widen beta
                    alpha = (5 * alpha + 3 * beta) / 8;
                    beta = (result + delta).min(INFINITY);
                    // Reduce depth for re-search (Alexandria/Midnight/Seer pattern)
                    asp_depth = (asp_depth - 1).max(1);
                } else {
                    // Window resolved — any earlier fail-low this iteration
                    // has been re-searched to a settled score; re-arm the
                    // instant reply (P1). A mid-fail-low abort leaves the
                    // flag true, which safely blocks instant replies until
                    // the next search resets it.
                    info.root_fail_low.store(false, std::sync::atomic::Ordering::Relaxed);
                    if !info.silent {
                        // FL-EXT v3: fail-low resolved — re-enable the
                        // post-hit soft band (the v2-extended deadline now
                        // applies at the next check).
                        info.ph_fl_active.store(false, std::sync::atomic::Ordering::Relaxed);
                    }
                    asp_result = result;
                    break;
                }

                delta += delta / 2;
            }

            score = asp_result;
        } else {
            score = negamax(board, info, -INFINITY, INFINITY, depth, 0, false);
            // Snapshot this single search's root PV (depth<4 path).
            if info.pv_len[0] > 0 {
                iter_pv_len = info.pv_len[0].min(iter_pv.len());
                iter_pv[..iter_pv_len].copy_from_slice(&info.pv_table[0][..iter_pv_len]);
            }
        }

        // Unified mid-iteration abort handling. Bank this iteration's
        // deepest completed root result (iter_pv — an internally-paired
        // move+ponder that a root move actually proved this iteration, deeper
        // than stable_pv). Only revert to the previous iteration's stable_pv
        // when this iteration completed no root move (iter_pv_len == 0).
        if info.should_stop() {
            if iter_pv_len > 0 {
                info.pv_len[0] = iter_pv_len;
                info.pv_table[0][..iter_pv_len].copy_from_slice(&iter_pv[..iter_pv_len]);
                // Adopt the banked move only if it validates against the legal list.
                let bm = iter_pv[0];
                for i in 0..root_legal.len {
                    let m = root_legal.get(i);
                    if move_matches(m, bm) {
                        best_move = m;
                        break;
                    }
                }
            } else if stable_pv_len > 0 {
                info.pv_len[0] = stable_pv_len;
                info.pv_table[0][..stable_pv_len].copy_from_slice(&stable_pv[..stable_pv_len]);
            }
            break;
        }

        // Get best move from PV table
        // Fall back to TT probe if PV table is empty
        if info.pv_len[0] > 0 {
            let pv_move = info.pv_table[0][0];
            // Validate against root legal list (match from/to/flags for promotions)
            for i in 0..root_legal.len {
                let m = root_legal.get(i);
                if move_matches(m, pv_move) {
                    best_move = m;
                    break;
                }
            }
        } else {
            // Fallback: probe TT
            let tt_entry = info.tt.probe(board.hash);
            if tt_entry.hit && tt_entry.best_move != NO_MOVE {
                for i in 0..root_legal.len {
                    let m = root_legal.get(i);
                    if move_matches(m, tt_entry.best_move) {
                        best_move = m;
                        break;
                    }
                }
            }
        }

        prev_score = score;
        info.last_score = score;

        // Recomputed each completed iteration from that iteration's settled root
        // score; a mid-iteration abort leaves the previous iteration's verdict,
        // which is the conservative direction.
        info.root_decided = depth >= tp(&SE_ROOT_DECIDED_DEPTH)
            && !is_decisive(score)
            && score.abs() >= tp(&SE_ROOT_DECIDED_CP);

        // Track best-move stability and score trend on every iteration so
        // that ponder iterations accumulate TM state — when ponderhit fires
        // mid-deep-search, dynamic TM (below) can immediately see "best move
        // has been stable for N iterations" and scale down accordingly. With
        // tracking gated behind `soft_limit > 0`, ponderhit started cold
        // (tm_best_stable = 0, stability_factor = 1.71) and the dynamic
        // adjustment couldn't bite.
        //
        // This runs HERE, before the ponder pair is published below, because
        // the instant-reply gate consumes (depth, stability) as a pair: it
        // must see this iteration's stability, not the previous one's. Its
        // inputs (`best_move`, `prev_score`) are both settled above and are
        // not touched again anywhere in the rest of the loop body, and
        // nothing between here and its old position reads the TM state it
        // writes, so the move is behaviour-preserving — including the
        // MultiPV>1 secondary-line searches, whose negamax calls never read
        // tm_* state.
        let score_drop = if depth >= 4 {
            if info.tm_has_data {
                if best_move == info.tm_prev_best {
                    info.tm_best_stable += 1;
                } else {
                    info.tm_best_stable = 0;
                    // Cumulative count of root best-move changes since
                    // search start. Drives an upward multiplier on tactically
                    // unstable positions (Stockfish's best-move-instability
                    // multiplier pattern).
                    info.tm_best_move_changes = info.tm_best_move_changes.saturating_add(1);
                    // Publish main's change into its own slot (thread 0) of the
                    // cross-thread bmc array (concept from SF). Read+reset in the TM block.
                    info.thread_bmc[0].fetch_add(1, Ordering::Release);
                }
            }
            let drop = if info.tm_has_data && !is_mate_score(prev_score) && !is_mate_score(info.tm_prev_score) {
                info.tm_prev_score - prev_score
            } else {
                0
            };
            info.tm_prev_best = best_move;
            info.tm_prev_score = prev_score;
            info.tm_has_data = true;
            drop
        } else {
            0
        };

        // Publish the instant-reply gate's (depth, stability) pair for this
        // iteration. They are consumed TOGETHER by should_instant_reply —
        // depth feeds the minimum-depth floor, stability indexes
        // INSTANT_STAB_PCT — so a mismatched pair is not merely stale, it is
        // unsafe in one direction: a root best-move CHANGE resets stability to
        // 0, and pairing that iteration's depth with the pre-reset stability
        // would score a ponderhit against the settled threshold and let a
        // one-iteration-old move instant-emit, which is exactly what the gate
        // exists to veto.
        //
        // Ordering follows the protocol the ponderhit deadline trio already
        // uses in this file: the dependent field first (Relaxed), then the
        // flag the consumer keys off LAST with Release. Depth is the flag —
        // the gate rejects depth < MIN_PONDER_DEPTH_FOR_INSTANT, so a reader
        // that has not yet observed a real depth never uses the stability
        // beside it. The UCI thread loads depth with Acquire and reads
        // stability only after; that pairs with this Release. Relaxed on both
        // would leave the window unbounded on aarch64, where the store order
        // is not otherwise guaranteed.
        info.ponder_stability.store(info.tm_best_stable.max(0) as u64, std::sync::atomic::Ordering::Relaxed);
        info.ponder_depth.store(depth as u64, std::sync::atomic::Ordering::Release);

        // Snapshot the completed iteration's pv_table[0] so a future
        // mid-iteration interrupt can restore consistency between best_move
        // and pv_table[0]. See comment at stable_pv declaration.
        stable_pv_len = info.pv_len[0].min(stable_pv.len());
        for i in 0..stable_pv_len {
            stable_pv[i] = info.pv_table[0][i];
        }

        // Record cumulative nodes at this depth (for EBF calculation)
        if (depth as usize) < MAX_PLY {
            info.depth_nodes[depth as usize] = info.nodes;
            info.completed_depth = depth;
        }

        // UCI info output
        let elapsed = info.start_time.elapsed().as_millis() as u64;
        // Exact node count: the global counter only updates at 4096-node
        // flushes, so on its own it reports 0 / 4096 / 8192... at shallow
        // depths — garbage for nodes-per-depth measurement. Add this thread's
        // unflushed delta.
        let global = info.global_nodes.load(Ordering::Relaxed)
            + (info.nodes - info.last_flushed_nodes.get());
        let nps = if elapsed > 0 { global * 1000 / elapsed } else { 0 };
        let score_str = crate::tt::format_uci_score(prev_score, crate::tt::wdl_material(board));

        // Extract PV from PV table, extend with TT if short
        // Track game history hashes throughout to stop at threefold repetition
        let mut pv_str = String::new();
        {
            let mut seen_hashes: Vec<u64> = board.undo_stack.iter().map(|u| u.hash).collect();
            seen_hashes.push(board.hash);
            let mut pv_board = board.clone();
            let mut pv_moves = 0usize;

            // Use PV table first (stop at repetition)
            let pv_len = info.pv_len[0].min(MAX_PLY);
            for i in 0..pv_len {
                let pv_mv = info.pv_table[0][i];
                // Legality guard: pv_table can carry a stale sibling-line move
                // (e.g. a fail-high / stable_pv restore that overran pv_len, or
                // an unguarded child-PV copy at the propagation site). Printing
                // it verbatim would emit an illegal PV move — a cutechess
                // "Illegal PV move" warning and a latent forfeit risk
                // (the same class of bug guarded at the TT-cutoff stuff
                // site). Stop the PV at the first move not legal in the
                // current pv_board, mirroring the TT-extension tail below.
                if pv_mv == NO_MOVE
                    || !crate::movepicker::is_pseudo_legal(&pv_board, pv_mv)
                    || !pv_board.is_legal(pv_mv, pv_board.pinned(), pv_board.checkers())
                {
                    break;
                }
                pv_board.make_move(pv_mv);
                // Emit the move BEFORE testing for the repetition it creates: the
                // move is legal and is the engine's actual choice, so dropping it
                // loses information and, when a line repeats on its second move,
                // collapses the whole PV to a single ply.
                if !pv_str.is_empty() { pv_str.push(' '); }
                pv_str.push_str(&pv_board.uci_move(pv_mv));
                pv_moves += 1;
                if seen_hashes.iter().filter(|&&h| h == pv_board.hash).count() >= 2 { break; }
                seen_hashes.push(pv_board.hash);
            }

            // Extend with TT toward `pv_target_plies` (see its doc): a length
            // past the completed depth for an ordinary score, the exact mate
            // distance for a mate score. An earlier version tested the gate at
            // `pv_moves < depth` while the loop ran to `depth + 5`, so a PV one
            // move shorter than `depth` was extended by six while a PV of
            // exactly `depth` was not extended at all — alternating long/short
            // PVs across iterations, visible in CCRL broadcasts as every other
            // line being truncated.
            {
                let target = pv_target_plies(prev_score, depth);
                while pv_moves < target {
                    // The current position's hash is already in `seen_hashes` (the
                    // table walk above pushed it, or it is the root). Pushing it again
                    // here, as this loop used to, counted the junction twice and cut the
                    // PV at its first return there as if it were a threefold.
                    if pv_board.halfmove >= 100 { break; }

                    let pv_tt = info.tt.probe(pv_board.hash);
                    if !pv_tt.hit || pv_tt.best_move == NO_MOVE { break; }
                    let pv_legal = generate_legal_moves(&pv_board);
                    let mut found = NO_MOVE;
                    for i in 0..pv_legal.len {
                        let m = pv_legal.get(i);
                        if move_matches(m, pv_tt.best_move) {
                            found = m;
                            break;
                        }
                    }
                    if found == NO_MOVE { break; }
                    if !pv_str.is_empty() { pv_str.push(' '); }
                    pv_str.push_str(&pv_board.uci_move(found));
                    pv_board.make_move(found);
                    pv_moves += 1;
                    if seen_hashes.iter().filter(|&&h| h == pv_board.hash).count() >= 2 { break; }
                    seen_hashes.push(pv_board.hash);
                }
            }
        }

        // MultiPV: primary line carries `multipv 1` only when MultiPV>1, so the
        // default (MultiPV=1) line is byte-identical to before.
        let mpv_tok = if info.multipv > 1 { "multipv 1 " } else { "" };
        if !info.silent {
            println!(
                "info depth {} seldepth {} {}{} nodes {} nps {} time {} hashfull {} tbhits {} pv {}",
                depth, info.sel_depth, mpv_tok, score_str,
                global, nps, elapsed,
                info.tt.hashfull(), info.tb_hits, pv_str
            );
        }
        if let Some(log) = info.iter_log.as_mut() {
            log.push(IterRecord { depth, best_move, score, nodes: global, time_ms: elapsed as u64 });
        }

        // Nothing can beat a mate in one, and nothing avoids being mated in
        // one, so once either is proved there is no better move left to find
        // and the remaining think time is pure waste. Placed AFTER this
        // iteration's `info` line so the GUI still receives the score and PV.
        // Only when a clock is actually in force: an `infinite`/analysis search
        // must keep reporting, and fixed-node or fixed-depth runs have their
        // own contract. `score` is a completed iteration's settled value here.
        //
        // The gate asks "is a clock binding this search NOW", not "was this
        // search started as infinite". Those are not the same question on the
        // ponder path, which is the path this break exists for: `go ponder`
        // sets `limits.infinite` and never clears it, and the post-ponderhit
        // arming above publishes soft/hard/floor/baseline but deliberately not
        // `time_limit` (the ponder deadlines live in the atomics so the UCI
        // thread can publish them into a running search). A gate phrased around
        // the `infinite` flag is therefore unreachable for the whole lifetime
        // of a pondered move.
        //
        // `ponderhit_time` is the deadline trio's publish flag, so it is both
        // the earliest and the only universal "our clock has started" signal —
        // in particular the `go ponder movetime` hit publishes nothing else.
        // Load it with Acquire like every other reader of that flag. Genuine
        // analysis (`go infinite` with no hit) has both terms zero and stays
        // protected.
        //
        // The failure this removes is losing a won game on the clock while the
        // engine re-proves a mate it already holds — a deployment problem our
        // SPRT harness cannot see, because adjudication ends those games first.
        if score.abs() >= MATE_IN_MAX_PLY
            && MATE_SCORE - score.abs() <= 2
            && (info.time_limit > 0
                || info.ponderhit_time.load(std::sync::atomic::Ordering::Acquire) > 0)
        {
            break;
        }

        // MultiPV secondary lines (analysis only). Save/restore the primary
        // line's pv so the rest of this iteration's TM/ponder logic is
        // unaffected, and the final bestmove stays the primary move.
        if info.multipv > 1 && !info.silent && !info.should_stop() {
            let saved_pv = info.pv_table[0];
            let saved_len = info.pv_len[0];
            info.root_ban.clear();
            if saved_len > 0 {
                info.root_ban.push(saved_pv[0]);
            }
            for pv_idx in 1..info.multipv {
                if info.should_stop() {
                    break;
                }
                let sc = negamax(board, info, -INFINITY, INFINITY, depth, 0, false);
                // A stop DURING this search makes negamax return 0 (the
                // convention at every call site). The pre-loop `should_stop`
                // check cannot catch that, and `pv_len` is still non-zero from
                // the aborted search — so the slot was emitted as a bogus
                // `score cp 0` carrying a full, plausible-looking PV. Any GUI
                // or kibitzer reading MultiPV saw a fabricated 0.00 line.
                // Mirror the post-recursion stop-check used elsewhere.
                if info.should_stop() {
                    break;
                }
                if info.pv_len[0] == 0 {
                    break;
                }
                // Build PV string from pv_table[0] via the SHARED guarded
                // helper — do NOT join pv_table[0] verbatim here. The legality
                // walk is dormant at the default MultiPV=1 (this loop is
                // `1..info.multipv`), which makes it easy to skip, but it is a
                // live illegal-PV emitter for anyone running MultiPV>1.
                // Printing an illegal PV move is a critical bug, so this logic
                // is shared, not re-derived.
                let line_pv = build_pv_string(info, board, depth, sc);
                let line_score = crate::tt::format_uci_score(sc, crate::tt::wdl_material(board));
                let s_elapsed = info.start_time.elapsed().as_millis() as u64;
                let s_global = info.global_nodes.load(Ordering::Relaxed)
                    + (info.nodes - info.last_flushed_nodes.get());
                let s_nps = if s_elapsed > 0 { s_global * 1000 / s_elapsed } else { 0 };
                println!(
                    "info depth {} seldepth {} multipv {} {} nodes {} nps {} time {} hashfull {} tbhits {} pv {}",
                    depth, info.sel_depth, pv_idx + 1, line_score,
                    s_global, s_nps, s_elapsed, info.tt.hashfull(), info.tb_hits, line_pv
                );
                let next = info.pv_table[0][0];
                info.root_ban.push(next);
            }
            info.root_ban.clear();
            info.pv_table[0] = saved_pv;
            info.pv_len[0] = saved_len;
        }

        // (Best-move stability and score trend are tracked earlier in this
        // loop body, before the ponder pair is published — see there.)

        // Forced-move detection. Once-per-search verification
        // that the chosen best move is meaningfully better than all alternatives.
        // Fires at depth boundaries 8+ (state == None), excludes best_move at root,
        // and runs a narrow-window search at reduced depth. If the alternative
        // collapses by `margin` or more, the position is "forced" and the TM
        // multiplier scales soft DOWN — this is the position-intrinsic signal
        // Coda was missing (every other signal is search-progress-derived,
        // correlated with stability_factor).
        //
        // - Strong (depth 8-11, margin 400cp): soft × 0.386
        // - Weak   (depth 12+,   margin 170cp): soft × 0.627
        //
        // Sticky once set — the verification itself is expensive (depth ~3-5
        // re-search with NMP/RFP/probcut gated by excluded_move) so we run it
        // at most once per search. Skip for mate scores and early depths.
        // TC gate: skip the detector when the floor already occupies ≥ 1/3 of
        // the soft budget. At high-inc TCs (e.g. 60+5 → floor 2.45s vs soft
        // 6.4s = 38%) the detector's downward multiplier can't push
        // adjusted_soft below the floor by a meaningful amount — verification
        // cost is paid but actual spend barely changes, measured at ~13 Elo
        // worse than not running it at all. At low-inc TCs the floor fraction
        // stays small and the detector pays back (~+2.8 Elo at LTC).
        //
        // Behaviour table:
        // 60+5: floor/soft = 0.38 → skip
        // 60+1: floor/soft = 0.14 → fire
        // LTC:  floor/soft = 0.00 → fire
        //
        // Additional gate: skip at NO-INC TCs. At 1+0, 3+0, 60+0, 180+0 live
        // play showed a time-forfeit regression — detector verification at
        // depth 3-5 costs 50-150ms per move, and with no increment to recover
        // it that overhead accumulates until the clock runs out.
        //
        // Key this on `tm_no_inc` (true only when our increment is exactly
        // zero), NOT on `info.soft_floor == 0`. The latter also fires at STC
        // 10+0.1, where `inc == overhead == 100ms` makes soft_floor 0 by
        // coincidence — that disabled the forced-move detector at STC for
        // about -3 Elo.
        //
        // Post-ponderhit reachability: `soft_floor` used to be armed to the
        // whole post-hit slice, which made `floor_dominates` unconditionally
        // true and kept the detector off the ponder path entirely — an
        // accidental guard, not a designed one. Now that soft_floor is the
        // small anti-stockpile value, the detector IS reachable after a
        // ponderhit, and `tm_no_inc` is the gate that has to hold. That is why
        // the infinite branch of start_search classifies the clock: on the
        // ponder path `tm_no_inc` was forced false, so a no-increment TC would
        // otherwise have run the detector for the first time on exactly the
        // configuration the no-inc gate was added for.
        let floor_dominates = info.soft_floor * 3 >= info.soft_limit;
        let no_inc = info.tm_no_inc;
        if info.tm_forced_state == ForcedState::None
            && depth >= 8
            && best_move != NO_MOVE
            && info.soft_limit > 0
            && !floor_dominates
            && !no_inc
            && !info.should_stop()
            && !is_mate_score(prev_score)
        {
            let forced_margin_weak = tp(&TM_FORCED_MARGIN_WEAK);
            let forced_margin_strong = tp(&TM_FORCED_MARGIN_STRONG);
            let margin = if depth >= 12 { forced_margin_weak } else { forced_margin_strong };
            let r_beta = (prev_score - margin).max(-MATE_SCORE + 1);
            // r_depth = (min(12, depth-1) - 1) / 2 — caps verification at depth 5.
            let r_depth = (depth.min(13) - 2) / 2;

            // Save PV state — the verification call at ply=0 will overwrite
            // pv_table[0] with the alternative line, which corrupts the
            // bestmove path. Save and restore around the call.
            let saved_pv_len = info.pv_len[0];
            let mut saved_pv: [Move; MAX_PLY + 1] = [NO_MOVE; MAX_PLY + 1];
            for i in 0..saved_pv_len { saved_pv[i] = info.pv_table[0][i]; }

            info.excluded_move[0] = best_move;
            let value = negamax(board, info, r_beta - 1, r_beta, r_depth, 0, false);
            info.excluded_move[0] = NO_MOVE;

            // Restore PV state regardless of stop flag (the saved PV is the
            // current iteration's completed result).
            info.pv_len[0] = saved_pv_len;
            for i in 0..saved_pv_len { info.pv_table[0][i] = saved_pv[i]; }

            if !info.stop.load(Ordering::Relaxed) && value < r_beta {
                info.tm_forced_state = if depth >= 12 {
                    ForcedState::Weak
                } else {
                    ForcedState::Strong
                };
            }
        }

        // Drain the cross-thread best-move-change slots on EVERY completed
        // iteration, before the dynamic-TM block below may or may not consume
        // them. The slots are a one-iteration window (see take_bmc_window);
        // draining inside the TM block instead made the window as wide as the
        // gap between two iterations that both satisfy
        // `soft_limit > 0 && depth >= 4 && !should_stop()`.
        //
        // That gap is the whole ponder. `go ponder` runs with soft_limit == 0
        // (UCI marks the search infinite and no budget exists until
        // ponderhit), so every ponder iteration's changes piled into one
        // window and the FIRST post-ponderhit iteration read them as though a
        // single iteration had produced them. With the live knobs the intended
        // per-iteration maximum is 1.00 + 2.315 = 3.32; a 30-iteration ponder
        // on 4 threads banking ~30 changes gives 1.00 + 2.315 * 30/4 = 18.4,
        // which pins the factor product at the increment ceiling and then at
        // tm_max_time — roughly one extra iteration of spend, at the frontier
        // about a doubling of the first post-hit iteration. Depths 1-3 and
        // stopped iterations bank the same way, just narrower.
        //
        // Unconditional rather than a one-shot drain at the post-ponderhit
        // arming block: arming is one of several ways to skip the TM block,
        // and this keeps the invariant "the slots hold changes since main's
        // previous completed iteration" true on every path, including
        // Threads == 1 where the write side is ungated too.
        let bmc_window = info.take_bmc_window();

        // Dynamic TM: a multiplicative factor product applied to the soft
        // budget, clamped to max_time — there is no separate cap. A bounded
        // product (~9.5× max) against a wide hard window (46% of clock, from
        // compute_tm_budgets) lets the factors express real variety without
        // overflowing; max_time (60% of clock) is the only single-move
        // ceiling. Two of the factors are beyond the standard set: the
        // cross-move score trend (#5) and cross-thread instability (#6).
        if info.soft_limit > 0 && depth >= 4 && !info.should_stop() {
            // Mate early-emit: if we've found a forced mate and the best move
            // has held for at least one further iteration, stop deepening —
            // more search cannot improve on a forced mate, and burning the
            // soft budget (and the post-ponderhit floor below) on a position
            // we've already solved just wastes clock and looks terrible (18.8s
            // to play a mate-in-1 at 60+10 under ponder, in one observed
            // game). Require stability >= 1 so a one-iteration mate flicker
            // that later flips doesn't cause a premature emit. Also sets the
            // floor to 0 so the stockpile-prevention sleep is skipped.
            //
            // The `prev_score > 0` gate matters: a sign-agnostic check also
            // fires when we are stably LOSING by force, stopping the search
            // instead of hunting longer defenses or swindle lines with the
            // budget we still have.
            if prev_score > 0 && is_mate_score(prev_score) && info.tm_best_stable >= 1 {
                info.soft_floor = 0;
                break;
            }
            // Factor 1: Stability multiplier, indexed by the consecutive-stable
            // count. Defaults (see the TM_STAB_* tunables):
            //   0 stable:  1.75× (uncertain, search more)
            //   1 stable:  1.22×
            //   2 stable:  0.90× (settling)
            //   3 stable:  0.80×
            //   4+ stable: 0.74× (confident, search less)
            // One table lookup covers what is often split into a stability
            // factor plus a separate best-move-change factor.
            //
            // The [0] entry is the sensitive one and its range is deliberately
            // capped below 2.6: an initial multiplier around 2.5 overshoots the
            // opening badly even with the phase damp applied (opening spend
            // ~37% of clock against a healthy ~21%, worth tens of Elo at
            // moderate-inc TCs). Keep it near the ceiling of what the opening
            // can afford, not at the value the middlegame would prefer.
            let stability_table: [f64; 5] = [
                tp(&TM_STAB_0_100) as f64 / 100.0,
                tp(&TM_STAB_1_100) as f64 / 100.0,
                tp(&TM_STAB_2_100) as f64 / 100.0,
                tp(&TM_STAB_3_100) as f64 / 100.0,
                tp(&TM_STAB_4_100) as f64 / 100.0,
            ];
            let stability_idx = (info.tm_best_stable as usize).min(4);
            // Surprise term: an unpredicted reply reads the table N/100 steps
            // less stable (linear between entries; index floored at 0). See
            // TM_SURPRISE_STAB_STEPS_100. Non-surprise path is the plain lookup.
            let stability_multiplier = if info.tm_surprise {
                let steps = tp(&TM_SURPRISE_STAB_STEPS_100).max(0) as f64 / 100.0;
                let x = (stability_idx as f64 - steps).max(0.0);
                let lo = x.floor() as usize;
                let hi = (lo + 1).min(4);
                let t = x - lo as f64;
                stability_table[lo] + (stability_table[hi] - stability_table[lo]) * t
            } else {
                stability_table[stability_idx]
            };

            // Factor 2: Aspiration fail-low bonus.
            // Formula: 1.0 + 0.34 × min(2, count), range [1.00, 1.68]
            //   0 fails: 1.00× (baseline)
            //   1 fail:  1.34×
            //   2+ fails: 1.68× (cap)
            // Captures the upward instability signal.
            let failed_low_multiplier =
                1.0 + (tp(&TM_FAIL_LOW_BONUS_1000) as f64 / 1000.0) * (info.tm_asp_fail_low.min(2) as f64);

            // Factor 3: Forced-move multiplier (position-intrinsic).
            //   Strong: 0.386× (alternative -400cp behind)
            //   Weak:   0.627× (alternative -170cp behind)
            //   None:   1.00×
            let forced_move_multiplier = match info.tm_forced_state {
                ForcedState::Strong => tp(&TM_FORCED_STRONG_1000) as f64 / 1000.0,
                ForcedState::Weak   => tp(&TM_FORCED_WEAK_1000) as f64 / 1000.0,
                ForcedState::None   => 1.0,
            };

            // Factor 4: Best-move subtree-size multiplier.
            // Formula: (1.62 - nodes_fraction) × 1.4, range ~[0.87, 2.27]
            //   nodes_fraction = best_move_nodes / total_nodes
            //   high fraction (>0.6): confident → reduce time
            //   low fraction (<0.3):  uncertain → increase time
            let mut subtree_frac = -1.0f64; // diagnostic only; -1 = not computed
            let subtree_size_multiplier = if depth > 9 && best_move != NO_MOVE {
                let best_nodes = info.root_move_nodes[root_move_index(best_move)];
                let total = info.nodes;
                if total > 0 {
                    let frac = best_nodes as f64 / total as f64;
                    subtree_frac = frac;
                    // C1: base tunable-ized and re-centered (see
                    // TM_SUBTREE_BASE_100 in tunables!). Floor 0.55 bounds the
                    // discount on total-consensus moves (frac -> 1).
                    let base = tp(&TM_SUBTREE_BASE_100) as f64 / 100.0;
                    ((base - frac) * (tp(&TM_SUBTREE_MULT_100) as f64 / 100.0)).max(0.55)
                } else {
                    1.0  // default when no node data
                }
            } else {
                1.0  // early depths: neutral
            };

            // Factor 5: Score-trend multiplier (falling-eval). The signal
            // `score_drop` (= tm_prev_score - prev_score, in cp; positive =
            // eval FELL this iteration) was already computed but discarded.
            // 5 of 10 surveyed top engines (SF fallingEval, Obsidian,
            // PlentyChess) feed it into the TM product:
            // give MORE time when the eval is falling (position worsening —
            // don't snap-move into trouble) and LESS when it's stable or
            // improving (calm/winning — move on). Shaped after a
            // clamp(0.8 + 0.05*(prev-cur)) form but in cp units. CENTERED AT 1.0
            // when drop==0, so the flat-eval common case (most moves) leaves
            // the baseline allocation untouched and no retune is required to
            // test direction. Range [0.80, 1.45].
            let score_trend_multiplier = {
                let drop = score_drop as f64;
                // Cross-MOVE deterioration: prev-`go` final score − current
                // running score (both our-side-to-move → sign-comparable).
                // Positive = worsening across the game horizon; add time. Gated
                // on a real previous move (sentinel) and non-decisive scores.
                // is_decisive (not is_mate_score): TB scores (~28600-28800) sit
                // below the mate band and would otherwise pin the factor at a
                // clamp rail. Ceiling
                // raised to 1.55 to give the combined term headroom in
                // worsening positions.
                let cross = if info.tm_cross_prev_score != i32::MIN
                    && !is_decisive(prev_score)
                    && !is_decisive(info.tm_cross_prev_score)
                {
                    (info.tm_cross_prev_score - prev_score) as f64
                } else {
                    0.0
                };
                // The 1.00 floor is deliberate: this factor may add time, never
                // subtract it. A sub-1.0 rail allocates up to 20% LESS time
                // when our own eval is RISING, and that is exactly the shape
                // that precedes blunders. Measured over 317,887 plies: plies
                // whose depth dipped >=3 ply against the local baseline had
                // 2.05x the eval swing into them, spent half the time (0.12s vs
                // 0.22s), and were 1.86x more likely to be followed by a
                // >=400cp reversal. The "more time when worsening" half of the
                // term is validated and stays.
                (1.0 + 0.0025 * drop + (tp(&CROSS_MOVE_TREND) as f64 * 1e-4) * cross)
                    .clamp(1.00, 1.55)
            };

            // Combined multiplier — the standard factors + score-trend + cross-thread.
            // Max product ~ 2.50 × 1.68 × 1.0 × 2.27 × 1.45 = 13.8×
            // Min product ~ 0.75 × 1.0  × 0.386 × 0.87 × 0.80 = 0.20×
            // Factor 6: cross-thread best-move instability (concept from SF,
            // Threads>1 only) — this iteration's pool-wide best-move changes,
            // drained above. See `bmc_instability_factor`.
            let cross_thread_instability = bmc_instability_factor(bmc_window, info.num_threads);

            let mut multiplier = stability_multiplier
                * failed_low_multiplier
                * forced_move_multiplier
                * subtree_size_multiplier
                * score_trend_multiplier
                * cross_thread_instability;
            // No-inc clamp: factor product up to 6.5× at no-inc TCs blows
            // adjusted_soft past hard_time via iteration-overflow even with
            // the smaller no-inc opt baseline — observed at 3+0 as a run of a
            // dozen moves each spending exactly hard = 10% of clock. Cap the
            // multiplier so adjusted_soft stays well below hard at no-inc,
            // letting the soft check actually fire and giving per-move
            // variability instead of uniform hard-cap saturation.
            if info.tm_no_inc {
                multiplier = multiplier.min(2.5);
            } else {
                // Low-increment ceiling. When the increment is small RELATIVE
                // TO THE CLOCK it can't refill a run of deep moves, so cap the
                // factor product. The discriminator is
                // inc_cover = inc / (timeLeft/mtg): ~0.04 at 600+1 (capped),
                // ~0.24 at 10+0.1 and ~0.4 at 600+10 (both ~uncapped). The
                // ceiling is cmin at inc_cover->0, rising to cmax at
                // inc_cover >= TM_INC_COVER_REF/100. mtg here is
                // TM_DEFAULT_MTG (the inc-path sudden-death mtg).
                let base_move = (info.tm_time_left / tp(&TM_DEFAULT_MTG).max(2) as u64).max(1);
                let inc_cover = (info.tm_our_inc as f64) / (base_move as f64);
                let ref_cover = (tp(&TM_INC_COVER_REF) as f64 / 100.0).max(0.001);
                let inc_factor = (inc_cover / ref_cover).clamp(0.0, 1.0);
                let cmin = tp(&TM_MULT_CEIL_MIN_10X) as f64 / 10.0;
                let cmax = tp(&TM_MULT_CEIL_MAX_10X) as f64 / 10.0;
                let inc_ceiling = (cmin + (cmax - cmin) * inc_factor).max(1.0);
                multiplier = multiplier.min(inc_ceiling);
            }

            // adjusted_soft = soft × multiplier, clamped to max_time (the ONLY
            // cap).
            let adjusted_soft_raw = (info.soft_limit as f64 * multiplier) as u64;
            let adjusted_soft = adjusted_soft_raw.min(info.tm_max_time).max(1);
            // Phase-0 instrumentation: snapshot the factor values in force.
            // The last snapshot before the search stops is "the budget the
            // move was played under" — read back by the TMDebug summary line.
            if TM_DEBUG.load(Ordering::Relaxed) {
                info.tm_dbg = TmDbg {
                    stab: stability_multiplier,
                    fail_low: failed_low_multiplier,
                    forced: forced_move_multiplier,
                    subtree: subtree_size_multiplier,
                    trend: score_trend_multiplier,
                    frac: subtree_frac,
                    product: multiplier,
                    adjusted_soft,
                };
            }
            // Compatibility aliases for downstream code that references
            // `scale` / `max_adjusted`. `scale` retained for TMDebug output.
            // Subtract tm_baseline so soft is measured from the TM-start
            // moment, not search start. tm_baseline is 0 for normal `go`
            // (unchanged behaviour); set to elapsed-at-ponderhit when
            // post-ponderhit dynamic TM arms above.
            // Re-read the clock here rather than reusing the iteration-top
            // `elapsed` snapshot: that one predates the info-line print and any
            // forced-move verification (50-150ms), which lets an extra
            // iteration start past the soft budget on exactly the iteration the
            // detector fires.
            let elapsed_now = info.start_time.elapsed().as_millis() as u64;
            let elapsed_since_tm = elapsed_now.saturating_sub(info.tm_baseline);
            if elapsed_since_tm >= adjusted_soft {
                break;
            }

            // Next-iteration estimate: stop if next iteration would exceed time limit.
            // Use 2x last iteration time as estimate (exponential branching).
            // Check both hard_limit (normal) and ponderhit_time (after ponderhit).
            // Without this, ponder searches start arbitrarily deep iterations after
            // ponderhit, get stopped mid-search, and leave incomplete TT entries.
            let effective_hard = {
                // A1: Acquire — hard is the trio's publish flag (see the
                // load at the top of the ID loop).
                let ph = info.ponderhit_time.load(std::sync::atomic::Ordering::Acquire);
                if ph > 0 { ph } else { info.hard_limit }
            };
            if effective_hard > 0 {
                let iter_elapsed = iter_start.elapsed().as_millis() as u64;
                // Use elapsed_now, not the iteration-top `elapsed` snapshot: the
                // A4 fix re-read the clock for the soft check but this hard-window
                // estimate still used the stale value taken before the info print
                // and the 50-150ms forced-move verification, granting an
                // unaffordable next iteration that then dies mid-search. Also
                // stop outright once already past the hard budget (the old
                // `effective_hard > elapsed` guard let a new iteration start when
                // elapsed had already crossed hard).
                if elapsed_now >= effective_hard {
                    break;
                }
                if (effective_hard - elapsed_now) < 2 * iter_elapsed {
                    break;
                }
            }
        }
    }

    // Publish this move's final score for the NEXT `go`'s cross-move trend
    // term. `info.last_score` holds the last completed iteration's score;
    // sign-comparable across our consecutive moves (opponent moves between).
    // Publish ONLY from searches that produced a played game move: a
    // clock-managed search
    // (soft_limit > 0, which includes a `go ponder` converted by ponderhit
    // at the top of the ID loop), any search that saw a ponderhit
    // (ponderhit_time is cleared by the UCI thread before every spawn and
    // set only on a hit — covers a hit whose deadline expired before the
    // next iteration could arm soft_limit), or the ponderhit fresh-search
    // path (`go movetime` with a real clock attached, abs_clock > 0). A
    // pondered-and-MISSED search scores a sibling position we never
    // reached, and analysis `go`s (infinite / depth / nodes / bare
    // movetime) score arbitrary positions — publishing those trends the
    // next real move's budget against the wrong position, pinning the
    // factor at a clamp rail (reproduced: +55% opt for the whole move).
    // Not publishing keeps the PREVIOUS real move's score, which stays
    // position-correct across a miss.
    // Acquire pairs with the UCI thread's Release stores (P2 deadline trio
    // and the P1/low-time instant-stop markers). A hit racing this load can
    // read 0 and skip the publish — benign, see above.
    let ponderhit_seen =
        info.ponderhit_time.load(std::sync::atomic::Ordering::Acquire) > 0;
    if info.completed_depth >= 1
        && (info.soft_limit > 0
            || ponderhit_seen
            || (limits.movetime > 0 && limits.abs_clock > 0))
    {
        info.tm_cross_prev_score = info.last_score;
        info.tm_publish_prediction = true;
    }

    // Don't stockpile: if the ID loop finished below the soft_floor (e.g. all
    // iterations were TT hits in a repetitive endgame), wait out the rest of
    // the floor time before emitting. Prevents clock growth from instant emits
    // at 1s-inc bullet. Polls the EXTERNAL stop flag so
    // the UCI thread can still interrupt — `info.stop` cannot serve here
    // because the line below sets it ourselves (to halt helpers), and on the
    // ponderhit fresh-search path the floor can equal the entire remaining
    // clock, so an un-interruptible sleep would block `stop`/`quit` for that
    // long. Skip when there's no time budget (depth/node-limited search) or
    // when already stopped.
    //
    // Set the shared stop flag BEFORE the sleep so helper threads stop
    // searching immediately rather than burning CPU through the entire
    // stockpile-prevention window: otherwise they run until their own
    // hard_limit or until main unblocks, wasting tens to hundreds of ms of CPU
    // per ponderhit grace window at blitz+inc. The main thread already has its
    // best move here and is only waiting to emit.
    // Never sleep out the floor on a forced mate — we've solved the position
    // and should emit immediately (covers mate paths that bypass the dynamic-TM
    // loop above: depth<4 mate, single-legal-move). prev_score holds the last
    // completed-iteration score.
    if info.soft_floor > 0 && !is_mate_score(prev_score) && !info.stop.load(Ordering::Relaxed) {
        info.stop.store(true, Ordering::Relaxed);
        loop {
            // A2: GUI `stop`/`quit` aborts the floor wait. external_stop is
            // set only by the UCI thread (never by search internals), so it
            // unambiguously means "emit bestmove NOW".
            if info.external_stop.load(Ordering::Acquire) { break; }
            let elapsed = info.start_time.elapsed().as_millis() as u64;
            // Floor is a duration measured from tm_baseline (0 for normal
            // `go`; elapsed-at-ponderhit for post-ponderhit dynamic TM).
            let elapsed_since_tm = elapsed.saturating_sub(info.tm_baseline);
            if elapsed_since_tm >= info.soft_floor { break; }
            let remaining = info.soft_floor - elapsed_since_tm;
            std::thread::sleep(std::time::Duration::from_millis(remaining.min(25)));
        }
    }

    // TM diagnostic: one-line per-move summary of the TM signals that
    // fired during this search. Gated by UCI option TMDebug — default
    // off. Format is parseable: key=value space-separated, prefixed by
    // `info string tm-debug` so cutechess captures it.
    if TM_DEBUG.load(Ordering::Relaxed) {
        use std::io::Write;
        let total_elapsed = info.start_time.elapsed().as_millis() as u64;
        let elapsed_since_tm = total_elapsed.saturating_sub(info.tm_baseline);
        // Append to /tmp/coda_tm_debug.log — cutechess strips `info string`
        // from its own log, so writing to a file is the most reliable way
        // to collect per-move data across a gauntlet. File path is fixed
        // for simplicity; concurrent processes append safely (single
        // small line at a time, no fsync needed for diagnostics).
        let path = format!("/tmp/coda_tm_debug_{}.log", std::process::id());
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true).append(true).open(&path) {
            // Overshoot: how far past the in-force soft budget the move
            // actually ran (iteration-boundary quantization diagnostic).
            // Only meaningful when the factor block ever ran (adjusted_soft>0).
            let overshoot = if info.tm_dbg.adjusted_soft > 0 {
                elapsed_since_tm as i64 - info.tm_dbg.adjusted_soft as i64
            } else {
                0
            };
            let _ = writeln!(
                f,
                "tm-debug depth={} bestmove={} score={} \
                 elapsed={} elapsed_since_ph={} soft={} hard={} floor={} \
                 tm_baseline={} stab={} bmc={} asp_fl={} asp_fh={} forced={:?} \
                 cross_prev={} \
                 stabf={:.2} flf={:.2} forcedf={:.3} subf={:.2} subfrac={:.3} \
                 trendf={:.2} mult={:.2} adjsoft={} overshoot={} \
                 behindf={:.3} surprise={}",
                info.completed_depth,
                move_to_uci(best_move),
                info.last_score,
                total_elapsed,
                elapsed_since_tm,
                info.soft_limit,
                info.hard_limit,
                info.soft_floor,
                info.tm_baseline,
                info.tm_best_stable,
                info.tm_best_move_changes,
                info.tm_asp_fail_low,
                info.tm_asp_fail_high,
                info.tm_forced_state,
                if info.tm_cross_prev_score == i32::MIN { "none".to_string() }
                else { info.tm_cross_prev_score.to_string() },
                info.tm_dbg.stab,
                info.tm_dbg.fail_low,
                info.tm_dbg.forced,
                info.tm_dbg.subtree,
                info.tm_dbg.frac,
                info.tm_dbg.trend,
                info.tm_dbg.product,
                info.tm_dbg.adjusted_soft,
                overshoot,
                info.tm_behind_dbg,
                info.tm_surprise as u8,
            );
        }
    }

    // Final info line at search end: the per-iteration print above fires only
    // at completed depths, so a mid-iteration stop (node limit, hard time)
    // under-reported total nodes by up to a full iteration (~29% observed at
    // `go nodes 15000`), corrupting any NPS/nodes-from-logs analysis. Emit the
    // true totals once before returning (SF prints the same final update).
    //
    // The PV must be INCLUDED here. Omitting it (on the assumption that GUIs
    // keep the last full-line PV) breaks broadcast parsers that render the PV
    // from the *latest* info line, which then show a short or empty PV on the
    // played move. Re-emit the current
    // (bestmove-consistent) PV so the last line is always complete. pv_table[0]
    // here holds the adopted final line (deepest completed, or the banked
    // partial on a mid-iteration abort); build_pv_string applies the same
    // legality guard as the per-iteration print.
    let global = info.global_nodes.load(Ordering::Relaxed)
        + (info.nodes - info.last_flushed_nodes.get());
    if !info.defer_final_info {
        emit_final_info(info, board, global);
    }

    best_move
}

/// SNAP-forensics hooks (CODA_TRACE_LINE). `trace_gate!` fires when a node ON
/// the traced line is about to discard the line's NEXT move via a named gate;
/// `trace_node!` fires when an on-line node itself is cut before its move
/// loop (or visited). Zero-cost when tracing is off (empty-vec check).
macro_rules! trace_gate {
    ($info:expr, $hash:expr, $ply:expr, $mv:expr, $gate:literal, $depth:expr, $mc:expr) => {
        if !$info.trace_hashes.is_empty() {
            let p = $ply as usize;
            if p < $info.trace_hashes.len()
                && $info.trace_hashes[p] == $hash
                && $info.trace_line_mv[p] == $mv
            {
                eprintln!("TRACE gate={} ply={} depth={} mc={}", $gate, $ply, $depth, $mc);
            }
        }
    };
}
macro_rules! trace_node {
    ($info:expr, $hash:expr, $ply:expr, $what:literal, $depth:expr) => {
        if !$info.trace_hashes.is_empty() {
            let p = $ply as usize;
            if p < $info.trace_hashes.len() && $info.trace_hashes[p] == $hash {
                eprintln!("TRACE node={} ply={} depth={}", $what, $ply, $depth);
            }
        }
    };
}

/// True when a TT entry carries an actual search bound (main search `depth >= 0`
/// or quiescence `depth == -1`) rather than an eval-only cache stub (`depth == -2`,
/// sentinel `score == -INFINITY`). Any reader inspecting `tt_entry.score` must
/// require this so eval-only stubs do not masquerade as real upper bounds.
#[inline]
fn tt_has_search_bound(entry: &TTEntry) -> bool {
    entry.hit && entry.flag != TT_FLAG_NONE && entry.depth >= -1
}

/// Negamax alpha-beta search.
/// Main negamax search with all pruning, extensions, and reductions.
fn negamax(
    board: &mut Board,
    info: &mut SearchInfo,
    mut alpha: i32,
    mut beta: i32,
    mut depth: i32,
    ply: i32,
    cut_node: bool, // true at expected cut nodes (child of all-node, non-first child of PV)
) -> i32 {
    let ply_u = ply as usize;

    // Reset PV length FIRST — before any early return below — so the parent's
    // PV propagation reads `pv_len[ply_u+1] == 0` for nodes that take a
    // short-circuit path (draw, MAX_PLY, mate-dist). Without this, a child
    // early-return leaves stale pv_len from a prior sibling at this ply, and
    // the parent copies illegal moves out of pv_table[ply_u+1]. Symptom was
    // "Illegal PV move" warnings from cutechess at root.
    if ply_u <= MAX_PLY {
        info.pv_len[ply_u] = 0;
    }

    // Drawn-position detection must run BEFORE the MAX_PLY guard. At ply
    // >= MAX_PLY in drawn-material or repetition positions, the fall-back
    // `apply_halfmove_scale(info.eval(board), halfmove)` returns a possibly-
    // nonzero scaled eval — eval doesn't know about insufficient material
    // or repetition (only halfmove via the scale itself handles 50mr).
    if ply > 0 {
        let draw_score: i32 = 0;
        if is_rule50_draw(board) {
            return draw_score;
        }
        if board.is_insufficient_material() {
            return draw_score;
        }
        if board.is_repetition_draw(ply) {
            return draw_score;
        }
    }

    // Guard against stack overflow — only reached for non-drawn positions
    // at ply >= MAX_PLY.
    if ply_u >= MAX_PLY {
        return apply_halfmove_scale(info.eval(board), board.halfmove);
    }

    // Leaf node — dispatch to quiescence at the TOP of negamax,
    // after the draw checks + MAX_PLY guard but BEFORE the interior preamble
    // (reductions reset, mate-distance pruning, TT prefetch, enemy_attacks /
    // xray computation, TB probe, TT probe). Dispatching later makes every
    // depth<=0 entry (~14% of calls) pay that whole preamble and re-run draw checks,
    // prefetch and a second TT probe inside quiescence, plus a duplicate
    // `info.nodes += 1` (~10% boundary node-count inflation that also leaked
    // into the TM node-fraction signal). SF dives to qsearch as the
    // first thing in search(). Quiescence independently does nodes++, seldepth,
    // stop/time and draw checks, so nothing is lost. Two deliberate semantic
    // deltas (both SF-consistent): boundary nodes no longer get the interior
    // TB probe, nor negamax mate-distance pruning (qsearch's TT cutoff at
    // depth >= -1 is a superset of the depth-0 requirement).
    if depth <= 0 {
        return quiescence(board, info, alpha, beta, ply);
    }

    // TREESTATS: interior-node entry, bucketed by entry depth (captured once
    // so cutoff/width counters below use the same bucket).
    let ts_bucket = depth.min(31) as usize;
    info.stats.nodes_by_depth[ts_bucket] += 1;
    trace_node!(info, board.hash, ply, "visit", depth);

    // Reset the reductions slot at node entry so NMP and any other
    // pre-move-loop child call reads "no prior reduction", not a sibling's
    // stale LMR value from an earlier visit to this ply.
    if ply_u <= MAX_PLY {
        info.reductions[ply_u] = 0;
    }

    // Mate distance pruning — applies to all nodes (standard form)
    let is_pv = beta - alpha > 1;
    {
        let mating_score = MATE_SCORE - ply - 1;
        if mating_score < beta {
            beta = mating_score;
            if alpha >= mating_score { return mating_score; }
        }
        let mated_score = -MATE_SCORE + ply;
        if mated_score > alpha {
            alpha = mated_score;
            if beta <= mated_score { return mated_score; }
        }
    }

    // Prefetch TT bucket early to hide memory latency
    info.tt.prefetch(board.hash);

    // (PV length already cleared at function entry, before early returns.)

    // Track seldepth
    if ply > info.sel_depth {
        info.sel_depth = ply;
    }

    // Check time periodically
    if info.nodes & 1023 == 0
        && info.should_stop() {
            return 0;
        }

    if info.stop.load(Ordering::Relaxed) {
        return 0;
    }

    info.nodes += 1;


    // (Draw detection lives above the MAX_PLY guard — see the note there.)

    // Syzygy tablebase probe at interior nodes.
    // Probe WDL when piece count is within TB range. Returns a score that
    // causes a cutoff, so the search doesn't waste time in solved endgames.
    // Only at non-root (ply > 0) and non-excluded (not in singular verification).
    //
    // tb_floor / tb_ceiling: a non-cutting TB hit is ground truth, and which
    // side of the value it pins depends on the sign. A definite WIN is a lower
    // bound — the true value can still be higher (a mate inside the table) —
    // so it raises alpha and floors the result. A definite LOSS is an upper
    // bound: the true value can only be lower (we may be mated sooner), never
    // higher. Search must not return / store outside these.
    let mut tb_floor: Option<i32> = None;
    let mut tb_ceiling: Option<i32> = None;
    // A centipawn RFP result cannot refute a proven TB loss. Track only nodes
    // with concrete tablebase provenance; a blanket loss-window guard was too
    // broad in testing.
    let mut tb_loss_rfp_guard = false;
    if ply > 0 && info.excluded_move[ply_u] == NO_MOVE {
        if let Some(ref tb) = info.syzygy {
            // SF SyzygyProbeDepth gate: at the maximum loaded piece count,
            // only probe when depth >= tb_probe_depth — the depth<gate
            // frontier is the most numerous, least-rewarding layer to probe
            // (a cutoff there saves only a tiny qsearch, but the probe pays
            // full FEN-roundtrip + table-decompression on a cache miss).
            // Below the max piece count we always probe (smaller tables,
            // deeper endgame, a cutoff prunes more).
            let pc = crate::bitboard::popcount(board.occupied()) as usize;
            let max_pc = tb.max_pieces();
            let tb_band_loss = is_loss(beta) && beta > -MATE_IN_MAX_PLY;
            if tb_band_loss && pc == max_pc && depth < info.tb_probe_depth {
                // The probe-depth gate skipped a position which is otherwise
                // covered by the loaded tables.
                tb_loss_rfp_guard = true;
            } else if tb_band_loss && pc == max_pc.saturating_add(1) {
                // A legal capture may take the next ply into the tables. Pseudo
                // attacks are intentionally conservative; a false positive
                // here only declines one shallow RFP cutoff.
                let us_attacks = board.attacks_by_color(board.side_to_move);
                let enemy_pieces = board.colors[flip_color(board.side_to_move) as usize];
                tb_loss_rfp_guard = us_attacks & enemy_pieces != 0;
            }
            if pc <= max_pc && (pc < max_pc || depth >= info.tb_probe_depth) {
                if let Some(wdl) = tb.probe_wdl(board) {
                    info.tb_hits += 1;
                    if wdl < -1 && tb_band_loss {
                        tb_loss_rfp_guard = true;
                    }
                    // wdl from ambiguous_wdl_to_score: ±20000 = definite, ±1 = ambiguous, 0 = draw
                    // Only use large TB scores for definite Win/Loss.
                    // Ambiguous results (CursedWin=1, MaybeLoss=-1) stay small
                    // so the search treats them as near-draw, not resignation triggers.
                    let tb_score = if wdl > 1 {
                        TB_WIN - ply  // definite win
                    } else if wdl < -1 {
                        -TB_WIN + ply  // definite loss
                    } else {
                        wdl  // ambiguous (±1) or draw (0): use as-is
                    };

                    // Draw and ambiguous cursed-win/blessed-loss keep their
                    // exact near-draw treatment. A decisive WDL result only
                    // bounds the score: a win may hide a faster mate, and a
                    // loss may hide being mated sooner. Neither establishes
                    // the opposite bound merely by lying outside the window.
                    if (-1..=1).contains(&wdl) { return tb_score; }

                    if wdl > 1 && tb_score >= beta { return tb_score; }
                    if wdl < -1 && tb_score <= alpha { return tb_score; }
                    // Keep searching when the bound cannot close the window,
                    // even if a win lies below alpha or a loss above beta.
                    // Preserve the TB floor/ceiling for the final return and TT
                    // store, without weakening an already stronger alpha.
                    if tb_score > 0 {
                        alpha = alpha.max(tb_score);
                        tb_floor = Some(tb_score);
                    } else {
                        // A TB loss must NOT raise alpha: alpha claims the value
                        // is at least this high, and for a loss the bound runs
                        // the other way. Raising it let the subtree answer with a
                        // *shallower* loss — the losing side, one ply further
                        // into the table, probes at `ply + 1` and reports
                        // `-(TB_WIN - (ply + 1))`, which beats the floor by
                        // exactly one ply and is returned instead. The drift
                        // shows up in the root score: a position whose table node
                        // sits one ply away reported TB_WIN - 2 rather than
                        // TB_WIN - 1.
                        tb_ceiling = Some(tb_score);
                    }
                }
            }
        }
    }

    // Cuckoo cycle detection: proactive repetition avoidance (Stockfish/Berserk)
    // If we're losing (alpha < 0) and a repetition can be forced, raise alpha to draw score.
    if ply > 0 && alpha < 0 && FEAT_CUCKOO.load(Ordering::Relaxed) && crate::cuckoo::has_game_cycle(board, ply) {
        alpha = 0;
        if alpha >= beta {
            return alpha;
        }
    }

    // Probe transposition table
    let mut tt_move = NO_MOVE;
    let alpha_orig = alpha;
    let tt_entry = info.tt.probe(board.hash);
    let tt_hit = tt_entry.hit;

    // Prefetch the five correction-history rows corrected_eval will read
    // (~240 lines / a few hundred cycles from here on the common paths).
    // The tables total ~3MB (cont_corr alone 2.8MB) and are evicted by
    // NNUE weight traffic between nodes, so these reads otherwise miss.
    // All indices derive from board state available right now. Wasted on
    // TT-cutoff / in-check exits — measured +0.5% median cycles, 63/100
    // positive pairs, sign-test p=0.006 (same-binary toggle protocol).
    prefetch_corr_rows(info, board, ply_u);
    let tt_cur_gen = info.tt.current_generation();
    let tt_cross_gen = tt_hit && tt_entry.generation != tt_cur_gen;
    info.stats.tt_probes += 1;
    if tt_hit {
        info.stats.tt_hits += 1;
        if tt_cross_gen {
            info.stats.tt_cross_gen_hits += 1;
        }
    }

    // Sticky PV flag: once a position is searched as PV, it stays PV in the TT.
    // Used to reduce LMR for moves that lead to historically important positions.
    let tt_pv = is_pv || (tt_hit && tt_entry.tt_pv);
    // Do not let a same-ply exclusion search (singular verification) overwrite
    // the outer node's PV marker: it re-enters this ply non-PV with no TT hit,
    // would write `false` here, and the outer node's real children then inherit
    // a false PV context for their fail-low stores (Zeus, tb-state audit
    // 2026-09-12). The marker belongs to the outer node; the excluded search
    // reads it and leaves it alone.
    if info.excluded_move[ply_u] == NO_MOVE {
        info.tt_pv_stack[ply_u] = tt_pv;
    }

    if tt_hit {
        tt_move = tt_entry.best_move;

        if info.excluded_move[ply_u] == NO_MOVE && ply > 0 {
            let tt_depth = tt_entry.depth;
            // 50mr mate/TB downgrade now happens inside score_from_tt
            // (SF value_from_tt placement), so every consumer
            // below sees the sanitized score.
            let tt_score = score_from_tt(tt_entry.score, ply, board.halfmove);

            // Halfmove-gated TT cutoff: TT scores are stored without halfmove
            // context. Near the 50-move cliff a cached mate-in-N may be unreachable,
            // and a stored bound may be over/understated by the time we revisit.
            // Gate ALL return-from-TT paths (direct + bounds-narrow collapse +
            // near-miss + QS) on TT_CUTOFF_HALFMOVE_MAX. Window-narrowing is still
            // applied — it only biases the search, while returning a stale
            // tt_score is unsafe.
            let halfmove_ok = tt_halfmove_ok(tt_score, board.halfmove);
            // Require +1 ply of TT depth for a fail-high (LOWER) cutoff, as
            // SF/Obsidian/PlentyChess do: fail-lows accept at tt_depth>=depth
            // but fail-highs need tt_depth>=depth+1. A symmetric `>= depth` is
            // notably more permissive on fail-highs.
            if tt_depth > depth - (tt_score <= beta) as i32 && FEAT_TT_CUTOFF.load(Ordering::Relaxed) {
                // Unified TT cutoff with node-type guard (Alexandria pattern):
                // At non-PV nodes, accept TT cutoff when:
                // - a fail-high entry meets a cut node (the node type that
                //   expects it); a fail-low entry cuts at ANY non-PV node — an
                //   all-node expects it, and a cut node holding a fail-low
                //   entry has already been refuted at this depth once.
                //   (Previously symmetric: fail-low cut only at all-nodes.)
                // - TT bound type matches (LOWER for fail-high, UPPER for fail-low)
                let score_above_beta = tt_score >= beta;
                let bound_matches = if score_above_beta {
                    tt_entry.flag == TT_FLAG_LOWER || tt_entry.flag == TT_FLAG_EXACT
                } else {
                    tt_entry.flag == TT_FLAG_UPPER || tt_entry.flag == TT_FLAG_EXACT
                };
                // The node-level `is_pv` was captured BEFORE mate-distance
                // pruning, which may since have collapsed a PV window to zero.
                // In that case the TT cutoff SHOULD fire (we're effectively at
                // a zero window) but the stale is_pv blocks it, so recompute
                // from the post-mate-dist window. alpha here is still
                // alpha_orig — TT narrowing happens after this check.
                let tt_cut_is_pv = beta - alpha > 1;
                // Wrong-bound decay. The entry is deep enough to decide this
                // node but bounded on the other side of beta, so it cannot
                // cut and only takes a slot that a usable entry could hold.
                // Lower its stored depth by one ply: an entry that keeps
                // being reached from windows it cannot answer loses its
                // replacement priority a ply at a time, while one that does
                // cut is never touched. Same "stale deep entries should not
                // be trusted at full weight" reasoning as the child check
                // below, gated at the same node depth.
                if !tt_cut_is_pv && !bound_matches && depth >= crate::tt::TT_DEEP_ENTRY_DEPTH
                    && info.tt.decay_wrong_bound(board.hash, tt_depth, tt_entry.flag)
                {
                    info.stats.tt_bound_decays += 1;
                }
                // Child-consistency verification for DEEP cutoffs (concept
                // from SF, independently re-implemented): at depth>=7,
                // make the TT move, probe the child's entry, unmake; decline
                // the cutoff when the child's (negated) value contradicts the
                // cutoff direction — rejects stale/one-sided deep cutoffs.
                // Cost: one board-only make/unmake + one probe, deep cutoffs
                // only. Reuse the result for bounds collapse too, so a rejected
                // direct cutoff cannot immediately return through that fallback.
                let child_disagrees = !tt_cut_is_pv && bound_matches && halfmove_ok
                    && tt_cutoff_child_disagrees(info, board, tt_move, tt_score, beta, depth, ply);
                if !tt_cut_is_pv && (cut_node || !score_above_beta) && bound_matches
                    && halfmove_ok
                    && !child_disagrees
                {
                    info.stats.tt_cutoffs += 1;
                    if tt_cross_gen {
                        info.stats.tt_cross_gen_cutoffs += 1;
                    }
                    // Defence-in-depth: validate tt_move is fully legal before
                    // stuffing it into pv_table. This is a path that *could*
                    // plant an illegal move (hash collision, torn write
                    // surviving the XOR check) — empirically it never fires,
                    // but the cost is O(1) and the failure mode is an illegal
                    // PV move and a forfeited game.
                    if tt_move != NO_MOVE && ply_u <= MAX_PLY
                        && crate::movepicker::is_pseudo_legal(board, tt_move)
                        && board.is_legal(tt_move, board.pinned(), board.checkers())
                    {
                        info.pv_table[ply_u][0] = tt_move;
                        info.pv_len[ply_u] = 1;
                    } else if ply_u <= MAX_PLY {
                        info.pv_len[ply_u] = 0;
                    }
                    // TT cutoff cont-hist malus: penalize opponent's last quiet move
                    // in context of our move before that (Alexandria pattern).
                    // "Your move led to a position we already know is lost for you."
                    //
                    // Read pieces from moved_piece_stack (set pre-move, so it
                    // holds the pre-promotion pawn), NOT board.piece_at(to)
                    // (post-move, reports the promoted piece). The write side
                    // — beta-cutoff bonuses — uses moved_piece_stack, and any
                    // asymmetry here lands the malus for promotion moves in the
                    // queen/rook bin, where reads never look.
                    let stack_len = board.undo_stack.len();
                    if score_above_beta && stack_len >= 2 && ply_u >= 2 {
                        let opp_undo = &board.undo_stack[stack_len - 1];
                        let our_undo = &board.undo_stack[stack_len - 2];
                        if opp_undo.mv != NO_MOVE && opp_undo.captured == NO_PIECE_TYPE
                            && our_undo.mv != NO_MOVE
                        {
                            let opp_gp = info.moved_piece_stack[ply_u - 1] as usize;
                            let our_gp = info.moved_piece_stack[ply_u - 2] as usize;
                            let opp_to = info.moved_to_stack[ply_u - 1] as usize;
                            let our_to = info.moved_to_stack[ply_u - 2] as usize;
                            if opp_gp > 0 && opp_gp < crate::movepicker::CONT_PLANES
                                && our_gp > 0 && our_gp < crate::movepicker::CONT_PLANES
                                && opp_to < 64 && our_to < 64
                            {
                                let malus = -((155 * depth).min(385));
                                History::update_shared_cont(
                                    &info.cont.t[our_gp][our_to][opp_gp][opp_to],
                                    malus,
                                );
                            }
                        }
                    }
                    return tt_score;
                }

                // Fall through: use TT bounds to narrow alpha/beta window at non-PV nodes.
                // Gated on halfmove_ok for the same reason the returns below are:
                // near the 50-move cliff the stored tt_score is untrustworthy. At a
                // zero-window node this narrowing can only ever fully collapse the window
                // (tt_score > alpha implies tt_score >= beta), and the collapse-return
                // below IS halfmove-gated — so without this gate, past the halfmove
                // threshold the node falls through with an inverted window
                // (alpha >= beta) and searches + TT-stores a degenerate full-depth
                // bound.
                if halfmove_ok && !child_disagrees {
                    match tt_entry.flag {
                        TT_FLAG_LOWER => {
                            // At a zero window, raising alpha to a lower bound
                            // above it collapses the window, i.e. it IS a
                            // fail-high cutoff. Apply the same node-type rule as
                            // the direct cutoff above (`cut_node ||
                            // !score_above_beta`): at an expected all-node a
                            // fail-high entry must not cut, so it must not
                            // narrow its way into one either.
                            if beta - alpha_orig == 1 && tt_score > alpha && cut_node {
                                alpha = tt_score;
                            }
                        }
                        TT_FLAG_UPPER => {
                            if beta - alpha_orig == 1 && tt_score < beta {
                                beta = tt_score;
                            }
                        }
                        _ => {}
                    }
                }

                if alpha >= beta && halfmove_ok {
                    if tt_move != NO_MOVE {
                        info.stats.tt_cutoffs += 1;
                        if tt_cross_gen {
                            info.stats.tt_cross_gen_cutoffs += 1;
                        }
                        // Defence-in-depth: validate tt_move (see note at first cutoff site).
                        if ply_u <= MAX_PLY
                            && crate::movepicker::is_pseudo_legal(board, tt_move)
                            && board.is_legal(tt_move, board.pinned(), board.checkers())
                        {
                            info.pv_table[ply_u][0] = tt_move;
                            info.pv_len[ply_u] = 1;
                        } else if ply_u <= MAX_PLY {
                            info.pv_len[ply_u] = 0;
                        }

                        // History bonus for TT cutoff: reinforce move ordering.
                        // Promotions count as NOISY here. Classifying non-capture
                        // promotions as quiet (asymmetric with tt_move_noisy)
                        // makes promo cutoffs write main-history bonuses into
                        // from/to cells that genuine quiets then read.
                        // Promos are ordered in the capture stage (MVV promo bonus
                        // + capt-hist empty slot), so the capture branch below is
                        // the one the read side actually consults.
                        let tt_piece = board.piece_at(move_from(tt_move));
                        let tt_is_cap = board.is_capture(tt_move)
                            || is_promotion(tt_move);
                        if !tt_is_cap && tt_piece != NO_PIECE {
                            let bonus = history_bonus(depth);
                            let tt_enemy_attacks = board.attacks_by_color(flip_color(board.side_to_move));
                            History::update_history(
                                info.history.main_entry(move_from(tt_move), move_to(tt_move), tt_enemy_attacks),
                                bonus,
                            );
                        } else if tt_is_cap && tt_piece != NO_PIECE {
                            let bonus = capture_history_bonus(depth);
                            let cpt_pt = board.captured_piece_type(tt_move);
                            let ct = if move_flags(tt_move) == FLAG_EN_PASSANT {
                                captured_type(PAWN)
                            } else if cpt_pt != NO_PIECE_TYPE {
                                captured_type(cpt_pt)
                            } else {
                                0 // empty
                            };
                            History::update_cont_history(
                                &mut info.history.capture[go_piece(tt_piece)][move_to(tt_move) as usize][ct],
                                bonus,
                            );
                        }
                    } else if ply_u <= MAX_PLY {
                        info.pv_len[ply_u] = 0;
                    }
                    // TT score dampening: at non-PV nodes with non-mate lower-bound cutoffs,
                    // blend the TT score toward beta to prevent score inflation
                    if beta - alpha_orig == 1
                        && tt_entry.flag == TT_FLAG_LOWER
                        && !is_decisive(tt_score)
                    {
                        let w10 = tp(&TT_DAMP_TT_WEIGHT_10X);
                        return (w10 * tt_score + 10 * beta) / (w10 + 10);
                    }
                    return tt_score;
                }
            } else if tt_depth >= depth - 1
                && beta - alpha_orig == 1
                && !is_decisive(tt_score)
                && FEAT_TT_NEARMISS.load(Ordering::Relaxed)
                && halfmove_ok
            {
                // TT near-miss cutoffs: accept entries 1 ply short with a score margin
                let margin = 80;
                if tt_entry.flag == TT_FLAG_LOWER && tt_score - margin >= beta {
                    info.stats.tt_near_miss += 1;
                    return tt_score - margin;
                }
                if tt_entry.flag == TT_FLAG_UPPER && tt_score + margin <= alpha {
                    info.stats.tt_near_miss += 1;
                    return tt_score + margin;
                }
            }
        }
    }

    // (Leaf-node quiescence dispatch happens at the top of negamax.)

    // Compute checkers, in_check. `pinned` is computed later, just before
    // ProbCut: only the move loops read it, so the RFP / NMP / razoring exits
    // above that point never pay for the pin scan.
    let checkers = checkers_for_node(info, board, ply_u);
    let in_check = checkers != 0;

    // Compute static eval for pruning and LMR improving detection.
    //
    // Three variables — same value at different processing stages:
    //   raw_eval    : halfmove-INDEPENDENT  (what goes in/out of TT, also
    //                                        passed to corrhist *update*)
    //   scaled_eval : halfmove-scaled, pre-correction (corrhist sees this as
    //                                                   its input base)
    //   static_eval : scaled + corrected (what pruning/LMR decisions use)
    //
    // Keeping these separate fixes the TT staleness bug where a position
    // first seen at hm=20 stored an eval scaled against hm=20, then
    // revisited at hm=85 used the stale-scaled value — worth about -8 Elo
    // under aggressive `(100-hm)/100` scaling. TT stores raw_eval; every
    // consumer scales fresh.
    let mut static_eval = -INFINITY;
    let mut raw_eval = -INFINITY;
    let mut scaled_eval = -INFINITY;
    let mut improving = false;
    let mut tt_static_eval_hit = false;
    if !in_check {
        // Consumer threshold matches pack_data's static_eval clamp range
        // (-4095..4095). Stores that pass -INFINITY (in-check positions
        // where eval is undefined) get clamped to -4095; we reject that
        // value here and recompute. This is a SENTINEL test, not a range
        // check, which is why it is one-sided: nothing ever writes a
        // positive sentinel. (The +4095 rail needs ~41 pawns of raw eval,
        // about four spare queens — constructible, never played. Thor,
        // NNUE audit 47ec0b3: 11.0M TT static-eval uses, zero differing
        // from a fresh eval.) The legitimate-eval-at-exactly-(-4095)
        // false positive case (~-40 pawns) is rare enough that re-eval
        // is harmless.
        if FEAT_TT_STATIC_EVAL.load(Ordering::Relaxed) && tt_hit && tt_entry.static_eval > -4095 {
            raw_eval = tt_entry.static_eval;
            info.stats_tt_static_eval_hits += 1;
            tt_static_eval_hit = true;
        } else {
            raw_eval = raw_eval_for_node(info, board, ply_u);
            // Eval-only TT writeback: when we paid for an NNUE eval AND
            // there's no existing TT entry, seed the TT with static_eval
            // so later visits of this position (from different move
            // orders or ID re-searches) skip the NNUE call.
            //
            // Phase-2 NPS lever: reduces
            // evals/node (Coda 0.677).
            //
            // Safety:
            //   - Gated on `!tt_hit` so we never overwrite a real entry
            //     with a shallow stub.
            //   - depth=-2 means `tt_depth >= depth` is false for any
            //     real search depth, so this entry never triggers TT
            //     cutoffs or alpha/beta window narrowing.
            //   - flag=TT_FLAG_UPPER + score=-INFINITY makes any
            //     score read trivially rejected.
            //   - tt_move=NO_MOVE preserves IIR behaviour at this
            //     position on later visits.
            //   - tt_pv carries current node's is_pv context so PV
            //     propagation is correct on re-visit.
            if !tt_hit && FEAT_TT_STORE.load(Ordering::Relaxed) {
                info.tt.store(board.hash, -2, -INFINITY, TT_FLAG_UPPER, NO_MOVE, raw_eval, is_pv);
            }
        }
        scaled_eval = apply_halfmove_scale(raw_eval, board.halfmove);
        // Apply correction history to the halfmove-scaled value
        static_eval = if FEAT_CORRECTION.load(Ordering::Relaxed) { corrected_eval(info, board, scaled_eval, ply_u) } else { scaled_eval };
        if ply_u < MAX_PLY {
            info.static_evals[ply_u] = static_eval;
        }
        // Improving: our eval is better than 2 plies ago.
        //
        // When ply-2 was in-check, static_evals[ply-2] is -INFINITY (see the
        // else branch below), so a naive `static_eval > static_evals[ply-2]`
        // trivialises to true and improving fires on every post-check
        // comeback, inflating RFP/LMP/futility/LMR. Fall back to ply-4 when
        // ply-2 is unavailable (as SF does), and skip entirely when neither
        // ply is usable.
        if ply >= 2 && ply_u >= 2 {
            let prev2 = info.static_evals[ply_u - 2];
            if prev2 > -INFINITY + 1 {
                improving = static_eval > prev2;
            } else if ply_u >= 4 {
                let prev4 = info.static_evals[ply_u - 4];
                if prev4 > -INFINITY + 1 {
                    improving = static_eval > prev4;
                }
                // else: leave improving=false (no usable baseline).
            }
        }
    } else {
        if ply_u < MAX_PLY {
            info.static_evals[ply_u] = -INFINITY;
        }
    }

    // Clear the grandchild cutoff counter so the `cutoff_count[ply+1]`
    // read in LMR reflects only fail-highs under THIS node's subtree
    // (grandchild cutoff-counter reset, technique from SF).
    info.cutoff_count[ply_u + 2] = 0;

    // Detect if TT move is noisy. Captures, EP, AND promotions
    // (including non-capture promotions — they create a queen, so they are
    // tactically loud). This must stay symmetric with the other
    // quiet/noisy classifications of the TT move in this file.
    let tt_move_noisy = tt_move != NO_MOVE && {
        board.is_capture(tt_move)
            || is_promotion(tt_move)
    };

    // Internal Iterative Reduction: reduce depth when no TT move exists.
    // Restricted to PV/cut nodes (Obsidian/Berserk/Stormphrax pattern).
    let is_pv = beta - alpha_orig > 1;

    // Threat square from null-move failure
    let mut threat_sq: i32 = -1;

    // Hindsight reduction: when parent was LMR-reduced and both sides
    // think the position is quiet, reduce depth further.
    // Gate on prior_reduction: require the parent to have been cut by at
    // least 2 plies, so a marginal 1-ply reduction cannot license a second one.
    let prior_reduction = if ply_u >= 1 { info.reductions[ply_u - 1] } else { 0 };
    if !in_check && ply >= 1 && depth >= tp10(&HINDSIGHT_MIN_DEPTH_10X) && ply_u >= 1
        && prior_reduction >= 2
        && info.static_evals[ply_u - 1] > -(MATE_IN_MAX_PLY)
        && static_eval > -INFINITY
        && FEAT_HINDSIGHT.load(Ordering::Relaxed)
    {
        // Both sides optimistic about their position (eval_sum > threshold)
        // correlates with quiet positions where reduction is safe.
        let eval_sum = info.static_evals[ply_u - 1] + static_eval;
        if eval_sum > tp(&HINDSIGHT_THRESH) {
            depth -= 1;
        }
    }

    // Hindsight extension (a common cross-engine pattern — Stockfish,
    // Alexandria, Halogen, Stormphrax): mirror of the
    // reduction. When parent reduced by at least 2 plies but the combined
    // eval shows position has worsened (eval_sum <= 0), extend +1 ply to
    // find the threat we missed. Non-PV only (PV already searched fully).
    // Threshold 2 (was 3): #3557 +1.0 H1 at 177k games, 2026-09-13.
    if !in_check && ply >= 1 && ply_u >= 1
        && !is_pv
        && prior_reduction >= 2
        && info.static_evals[ply_u - 1] > -(MATE_IN_MAX_PLY)
        && static_eval > -INFINITY
        && FEAT_HINDSIGHT.load(Ordering::Relaxed)
    {
        let eval_sum = info.static_evals[ply_u - 1] + static_eval;
        if eval_sum <= 0 {
            depth += 1;
        }
    }

    // Null-move pruning setup (cheap masks; full enemy_attacks is deferred
    // until after Razoring and RFP so early cutoffs skip slider generation).
    let us = board.side_to_move;
    let them_color = flip_color(us);
    let stm_non_pawn = board.colors[us as usize]
        & !(board.pieces[PAWN as usize] | board.pieces[KING as usize]);
    // Guard against consecutive null moves
    let prev_was_null = !board.undo_stack.is_empty()
        && board.undo_stack[board.undo_stack.len() - 1].mv == NO_MOVE;

    // Pawn-only threat bitboard (two shifts): needed by RFP below and reused
    // by `attacks_by_color_with_pawns` and LMR if the node survives RFP.
    let their_pawns = board.pieces[PAWN as usize] & board.colors[them_color as usize];
    let enemy_pawn_attacks: u64 = crate::setwise::pawn_attacks_setwise(their_pawns, them_color);
    let has_pawn_threats = (enemy_pawn_attacks & stm_non_pawn) != 0;

    // RFP runs BEFORE NMP (consensus order: SF/Obsidian/Berserk all
    // run the free static prune first, so the null search only sees nodes
    // static pruning couldn't cut). The reorder is Elo-neutral on its own, but
    // it removes the mechanism that kills shallow NMP — NMP-first intercepts
    // free RFP cutoffs — which is what enables the min-depth de-gate below.
    if !in_check {
        // Razoring. 10/10 stronger engines have the
        // qsearch-verified non-PV form: when static eval is hopelessly below
        // alpha at shallow depth, drop to qsearch and trust its fail-low.
        // Runs before RFP (consensus order: razor -> RFP -> NMP).
        if !is_pv
            && ply > 0
            && FEAT_RAZOR.load(Ordering::Relaxed)
            && depth <= tp10(&RAZOR_DEPTH_10X)
            && alpha.abs() < tp(&RAZOR_ALPHA_MAX)
            && info.excluded_move[ply_u] == NO_MOVE
            && static_eval + tp(&RAZOR_MULT) * depth <= alpha
        {
            info.stats.razor_attempts += 1;
            let v = quiescence(board, info, alpha, alpha + 1, ply);
            // When alpha already represents a substantial advantage, a QS
            // result that only grazes it is weak evidence that no quiet move
            // can preserve that advantage. Search those marginal cases.
            let weak_winning_confirmation =
                alpha > tp(&RAZOR_WEAK_ALPHA) && v > alpha - tp(&RAZOR_WEAK_MARGIN);
            if v <= alpha && !weak_winning_confirmation {
                info.stats.razor_cutoffs += 1;
                return v;
            }
        }

        // Reverse Futility Pruning (Static Null Move Pruning) — pre-NMP site.
        // RFP TT quiet guard: skip RFP when TT has a quiet best move (Tucano/Weiss).
        // If we know a good quiet move exists, don't prune based on static eval alone.
        let tt_move_is_quiet = tt_move != NO_MOVE
            && !board.is_capture(tt_move)
            && !is_promotion(tt_move);
        // TB/mate guard: every peer skips RFP when eval is near mate/TB range.
        // Without this, RFP could cut a node where NNUE sees forced mate. (RFP audit RFP-3)
        if depth <= tp(&RFP_DEPTH) && ply > 0 && !tt_pv && !tt_move_is_quiet && info.excluded_move[ply_u] == NO_MOVE && FEAT_RFP.load(Ordering::Relaxed)
            && static_eval.abs() < MATE_SCORE - 200 {
            let mut margin = if improving { depth * tp(&RFP_MARGIN_IMP) } else { depth * tp(&RFP_MARGIN_NOIMP) };
            // Root-depth-aware relaxation: + depth*(root_depth-thresh)+ *coef/100.
            // Zero at STC (root_depth <= thresh); grows with both remaining
            // depth and how deep the overall search is, so deep RFP at LTC
            // demands much more confidence. One formula, one tunable set.
            margin += (depth * (info.root_depth - tp(&RFP_ROOT_THRESH)).max(0) * tp(&RFP_ROOT_COEF)) / 100;
            let deep_extra = (depth - tp10(&RFP_DEEP_KNEE_10X)).max(0);
            if deep_extra > 0 {
                margin += deep_extra * tp(&RFP_DEEP_LINEAR);
            }
            // Widen margin when opponent pawns attack our pieces (Minic/Berserk pattern)
            if has_pawn_threats { margin += margin / 3; }
            // Opponent improving: the parent's static eval (opponent's view)
            // plus ours is negative, i.e. our position is worse than it looked
            // one ply up, so the opponent's last move gained. Demand the
            // not-improving margin's extra confidence on top: the per-depth
            // step is the gap between Coda's own two RFP margin tunables, so no
            // new constant. Skipped when the parent was in check (its slot
            // holds the -INFINITY sentinel).
            if ply_u >= 1 {
                let parent_eval = info.static_evals[ply_u - 1];
                if parent_eval > -INFINITY + 1 && parent_eval + static_eval < 0 {
                    margin += depth * (tp(&RFP_MARGIN_NOIMP) - tp(&RFP_MARGIN_IMP)).max(0);
                }
            }
            // No qsearch confirmation of the cut: qsearch stands pat on this
            // same corrected eval, already above beta, so it can never refute
            // one (0 of 1.36M in warm-TT games). A real confirmation must search.
            if static_eval - margin >= beta && !tb_loss_rfp_guard {
                trace_node!(info, board.hash, ply, "rfp_cut", depth);
                info.stats.rfp_cutoffs += 1;
                // RFP_AUDIT (diagnostic): null-verify this static cutoff with
                // the SAME R formula real NMP uses (sans post-capture +1), and
                // count rejections per depth. The cutoff is returned regardless
                // — behavior-preserving, measurement-only. Nested audits are
                // suppressed via rfp_audit_active (each verification subtree
                // contains its own RFP cutoffs). Skipped when a null move is
                // unsound/meaningless (pawn-only, consecutive null, mate beta).
                if RFP_AUDIT.load(Ordering::Relaxed)
                    && !info.rfp_audit_active
                    && stm_non_pawn != 0
                    && !prev_was_null
                    && beta.abs() < MATE_IN_MAX_PLY
                    && !info.stop.load(Ordering::Relaxed)
                {
                    let d_idx = depth.clamp(0, 23) as usize;
                    info.stats.rfp_audit_attempts[d_idx] += 1;
                    // Bucket this audited cutoff by the
                    // SPREAD of the five correction-source cp contributions
                    // (disagreement = low eval confidence). Computed only under
                    // RFP_AUDIT — zero production cost.
                    let var_bucket = {
                        let stm = board.side_to_move as usize;
                        let div = tp(&CORR_HIST_DIV) as i64;
                        let grain = tp(&CORR_HIST_GRAIN_T) as i64;
                        let scale = (div * grain).max(1);
                        let pawn_idx = (board.pawn_hash as usize) & (CORR_HIST_SIZE - 1);
                        let c1 = info.corr.pawn[stm][pawn_idx].load(Ordering::Relaxed) as i64 * tp(&CORR_W_PAWN) as i64 / scale;
                        let wnp = (board.non_pawn_key[WHITE as usize] as usize) & (CORR_HIST_SIZE - 1);
                        let c2 = info.corr.np[stm][WHITE as usize][wnp].load(Ordering::Relaxed) as i64 * tp(&CORR_W_NP) as i64 / scale;
                        let bnp = (board.non_pawn_key[BLACK as usize] as usize) & (CORR_HIST_SIZE - 1);
                        let c3 = info.corr.np[stm][BLACK as usize][bnp].load(Ordering::Relaxed) as i64 * tp(&CORR_W_NP) as i64 / scale;
                        let c4 = cont_corr_value(info, ply_u) * tp(&CORR_W_CONT) as i64 / scale;
                        let c5 = if let Some(last) = board.undo_stack.last() {
                            if last.mv != NO_MOVE {
                                let ti = ((board.hash ^ last.hash) as usize) & (CORR_HIST_SIZE - 1);
                                info.corr.trans[stm][ti].load(Ordering::Relaxed) as i64 * tp(&CORR_W_TRANS) as i64 / scale
                            } else { 0 }
                        } else { 0 };
                        let mx = c1.max(c2).max(c3).max(c4).max(c5);
                        let mn = c1.min(c2).min(c3).min(c4).min(c5);
                        let spread = mx - mn;
                        if spread < 8 { 0 } else if spread < 24 { 1 } else { 2 }
                    };
                    info.stats.rfp_audit_var_attempts[var_bucket] += 1;
                    let mut r = tp10(&NMP_BASE_R_10X) + depth / tp10(&NMP_DEPTH_DIV_10X);
                    if static_eval > beta {
                        let eval_r = ((static_eval - beta) / tp(&NMP_EVAL_DIV)).min(tp10(&NMP_EVAL_MAX_10X));
                        r += eval_r;
                    }
                    if depth - r < 1 { r = depth - 1; }
                    info.rfp_audit_active = true;
                    board.make_null_move();
                    if let Some(acc) = &mut info.nnue_acc { acc.push(DirtyPiece::null_move()); }
                    if info.threat_stack.active { info.threat_stack.push(crate::types::NO_MOVE, crate::types::NO_PIECE_TYPE); }
                    if ply_u <= MAX_PLY {
                        info.moved_piece_stack[ply_u] = 0;
                        info.moved_to_stack[ply_u] = 0;
                    }
                    let null_score = -negamax(board, info, -beta, -beta + 1, depth - r, ply + 1, !cut_node);
                    if let Some(acc) = &mut info.nnue_acc { acc.pop(); }
                    if info.threat_stack.active { info.threat_stack.pop(); }
                    board.unmake_null_move();
                    info.rfp_audit_active = false;
                    if null_score < beta && !info.stop.load(Ordering::Relaxed) {
                        info.stats.rfp_audit_fp[d_idx] += 1;
                        info.stats.rfp_audit_var_fp[var_bucket] += 1;
                    }
                }
                // Blend toward the stand-pat-style midpoint (RFP_RET_BLEND_PCT,
                // see the tunable). Both ends are >= beta here, because the
                // cut needs static_eval - margin >= beta, so any blend is
                // still a fail-high. Decisive betas are left alone so that a
                // mate or TB bound never gets averaged with a centipawn
                // eval. static_eval is already outside the mate band (gate
                // above). At 0 this is exactly the old return.
                let ret = static_eval - margin;
                let pct = tp(&RFP_RET_BLEND_PCT);
                if pct != 0 && !is_decisive(beta) {
                    let mid = (static_eval + beta) / 2;
                    return ret + (mid - ret) * pct / 100;
                }
                return ret;
            }
        }
    }


    // Full enemy attack map, deferred past TB, cuckoo, TT, Razoring, and RFP
    // cutoffs. Reuses `enemy_pawn_attacks` computed above.
    let enemy_attacks: u64 = board.attacks_by_color_with_pawns(them_color, enemy_pawn_attacks);
    let threat_count = popcount(enemy_pawn_attacks & stm_non_pawn) as i32;
    let any_threat_count = popcount(enemy_attacks & stm_non_pawn) as i32;
    let our_king_sq = board.king_sq(us);
    let king_zone = crate::attacks::king_attacks(our_king_sq as u32) | (1u64 << our_king_sq);
    let king_zone_pressure = popcount(enemy_attacks & king_zone) as i32;

    let nmp_threat_margin =
        (king_zone_pressure - (tp10(&NMP_KING_ZONE_MAX_10X) - 1)).max(0) * 64
        + (any_threat_count - 2).max(0) * 64;

    if depth >= tp10(&NMP_MIN_DEPTH_10X) && !in_check && ply > 0 && stm_non_pawn != 0
        && beta - alpha == 1 && static_eval >= beta + nmp_threat_margin
        && !prev_was_null  // Prevent consecutive null moves
        && ply >= info.nmp_min_ply  // Ply barrier: verification subtree cannot re-trigger NMP (audit B1)
        && beta.abs() < MATE_IN_MAX_PLY  // Skip NMP for mate/TB scores
        && info.excluded_move[ply_u] == NO_MOVE  // Skip NMP during SE verification
        && FEAT_NMP.load(Ordering::Relaxed)
    {
        info.stats.nmp_attempts += 1;
        // Adaptive reduction: scales with depth and eval margin above beta
        let mut r = tp10(&NMP_BASE_R_10X) + depth / tp10(&NMP_DEPTH_DIV_10X);
        // Reduce more after captures: opponent just captured, null move more likely to work.
        // NOT a cross-engine consensus: SF's R is flat, and Obsidian keys on
        // the CURRENT node's ttMoveNoisy instead (a shape that has failed four
        // separate SPRTs here). This term is kept purely on Coda's own
        // evidence — worth ~+3.5 Elo with a retune, and removing it costs.
        if !board.undo_stack.is_empty() && board.undo_stack[board.undo_stack.len() - 1].captured != NO_PIECE_TYPE {
            r += 1;
        }
        if static_eval > beta {
            let eval_r = ((static_eval - beta) / tp(&NMP_EVAL_DIV)).min(tp10(&NMP_EVAL_MAX_10X));
            r += eval_r;
        }
        // Clamp so null-move search is at least depth 1
        if depth - r < 1 {
            r = depth - 1;
        }

        board.make_null_move();
        info.tt.prefetch(board.hash);
        let null_key = board.hash; // save hash for threat detection after unmake
        if let Some(acc) = &mut info.nnue_acc { acc.push(DirtyPiece::null_move()); }
        if info.threat_stack.active { info.threat_stack.push(crate::types::NO_MOVE, crate::types::NO_PIECE_TYPE); }
        // Set the null sentinel on moved_piece_stack /
        // moved_to_stack at ply_u. Without this, the child at ply+1 reads
        // stale (piece, to) from a prior sibling move at this ply, feeding
        // cont-hist and LMR-history adjustment with
        // unrelated data. Stockfish sets the null sentinel similarly.
        if ply_u <= MAX_PLY {
            info.moved_piece_stack[ply_u] = 0;
            info.moved_to_stack[ply_u] = 0;
        }
        let null_score = -negamax(board, info, -beta, -beta + 1, depth - r, ply + 1, !cut_node);
        if let Some(acc) = &mut info.nnue_acc { acc.pop(); }
        if info.threat_stack.active { info.threat_stack.pop(); }
        board.unmake_null_move();

        if info.stop.load(Ordering::Relaxed) {
            return 0;
        }

        if null_score >= beta {
            // Return null score directly (no dampening — no top engine uses it)
            // Clamp mate scores to beta to avoid inflated mate distance
            let nmp_score = if is_decisive(null_score) { beta } else { null_score };

            // Every null-move cutoff is verified by a reduced search, to guard
            // against zugzwang. This used to be gated on a separate depth knob
            // (NMP_VERIFY_DEPTH_10X), but at its live value it rounded to the
            // same depth as the NMP activation gate, so every cutoff was
            // already verified; un-verifying the shallowest cutoffs lost
            // (#4691, -5.0) and LTC tune #4643 walked the knob below the gate,
            // where it had no effect at all. Verification is now unconditional.
            {
                info.stats.nmp_verify += 1;
                // Set ply barrier so NMP cannot fire again inside the verification
                // subtree. Every peer engine sets such a barrier; ours spans three
                // quarters of the depth the verification search itself covers.
                // Without this, NMP can verify itself, defeating zugzwang detection.
                let old_nmp_min_ply = info.nmp_min_ply;
                info.nmp_min_ply = ply + 3 * (depth - r) / 4;
                // Verification re-searches current position (no move made), so ply stays same
                let v_score = negamax(board, info, beta - 1, beta, depth - r, ply, false);
                info.nmp_min_ply = old_nmp_min_ply;
                // Stop-during-verification returns 0 from negamax; with
                // beta <= 0 (fail-low re-searches / losing branches),
                // `0 >= beta` is true and we'd return `nmp_score` (the
                // unverified null_score) as a real cutoff. Mirror the
                // post-recursion stop-check pattern used at every other
                // negamax call site in this function.
                if info.stop.load(Ordering::Relaxed) {
                    return 0;
                }
                if v_score >= beta {
                    info.stats.nmp_cutoffs += 1;
                    return nmp_score;
                }
                info.stats.nmp_verify_fail += 1;
            }
        } else {
            // NMP failed low: extract opponent's best reply from TT for threat detection
            let threat_entry = info.tt.probe(null_key);
            if threat_entry.hit && threat_entry.best_move != NO_MOVE {
                threat_sq = move_to(threat_entry.best_move) as i32;
            }
        }
    }

    // SF one-liner: a static eval already at/above beta counts
    // as improving for the whole move loop, even if it's worse than 2 plies
    // ago — the node is beating its window. Placed after NMP/RFP (both read
    // the plain 2-ply definition, matching SF's ordering); upgrades LMP's
    // (2 - improving) divisor, ProbCut's margin and LMR's !improving bump
    // for the remainder of the node.
    if !in_check && static_eval >= beta {
        improving = true;
    }

    // IIR: moved after NMP so null search uses full depth, not IIR-reduced depth.
    // All 6 reference engines run NMP at full depth; IIR only applies to the
    // moves loop. Running IIR first silently reduces null depth by 1 at cut nodes.
    if depth >= tp10(&IIR_MIN_DEPTH_10X) && tt_move == NO_MOVE && !in_check && (is_pv || cut_node) && FEAT_IIR.load(Ordering::Relaxed) {
        depth -= 1;
    }

    // (RFP moved above NMP — see pre-NMP site.)

    // First reader of `pinned` (ProbCut, then the main move loop). The board
    // is back in this node's position after NMP / razoring, so this equals the
    // value it would have had at node entry.
    let pinned = board.pinned();

    // ProbCut: at moderate+ depths, if a shallow search of captures with
    // raised beta confirms the position is winning, prune the node.
    //
    // Two subtleties in this gate:
    // - !is_pv is required. SF/Obsidian/Berserk all restrict ProbCut to
    //   non-PV nodes; pruning a PV node on a raised-beta shallow search is too
    //   aggressive for a node whose score we need exactly.
    // - the "TT says no chance" skip must use the PLY-ADJUSTED score and gate
    //   on the bound type. A LOWER bound < probcut_beta means "score is AT
    //   LEAST X" — not "no chance at probcut_beta", since the true score can
    //   be much higher. Only UPPER/EXACT bounds are evidence of a ceiling.
    let probcut_margin = (tp(&PROBCUT_MARGIN)
        - (improving as i32) * tp(&PROBCUT_MARGIN_IMP))
        .max(1);
    let probcut_root_over = (info.root_depth - tp(&PROBCUT_ROOT_THRESH)).max(0);
    let probcut_fade_span = tp(&PROBCUT_ROOT_FADE_10X).max(10);
    let probcut_fade_num = (probcut_fade_span - 10 * probcut_root_over).clamp(0, probcut_fade_span);
    let probcut_beta = beta + probcut_margin
        + (tp(&PROBCUT_ROOT_MARGIN) * probcut_fade_num) / probcut_fade_span;
    let probcut_min_depth_10x = tp(&PROBCUT_MIN_DEPTH_10X)
        + (tp(&PROBCUT_ROOT_MIN_DEPTH_10X) * probcut_fade_num) / probcut_fade_span;
    let probcut_min_depth = (probcut_min_depth_10x + 5) / 10;
    let probcut_tt_noshot = if tt_has_search_bound(&tt_entry)
        && tt_entry.depth >= depth - tp(&PROBCUT_TT_DEPTH_SLACK)
    {
        let adj_score = score_from_tt(tt_entry.score, ply, board.halfmove);
        (tt_entry.flag == TT_FLAG_UPPER || tt_entry.flag == TT_FLAG_EXACT)
            && adj_score < probcut_beta
    } else {
        false
    };
    if !in_check && ply > 0 && !is_pv && depth >= probcut_min_depth
        && beta.abs() < MATE_IN_MAX_PLY  // skip for mate/TB scores
        && info.excluded_move[ply_u] == NO_MOVE  // skip during SE verification
        && !probcut_tt_noshot  // TT says no chance
        && king_zone_pressure < tp10(&PROBCUT_KING_ZONE_MAX_10X)  // A3: skip in high-threat positions
        && FEAT_PROBCUT.load(Ordering::Relaxed)
    {
        // The audit found no failed full-depth confirmations among sampled
        // promotions. Give promotion candidates a modestly lower threshold
        // without changing ordinary captures.
        let pc_tt_beta = if is_promotion(tt_move) {
            probcut_beta - 32
        } else {
            probcut_beta
        };
        let pc_tt_see_threshold = (pc_tt_beta - static_eval).max(0);
        // Improving-conditioned ProbCut depth: search one ply shallower when
        // improving. Bundled near-miss; tuned with the LMP/ProbCut cluster.
        let pc_depth = depth - 4 - improving as i32;
        let pc_tt_move = if tt_move_noisy
            && is_pseudo_legal(board, tt_move)
            && board.is_legal(tt_move, pinned, checkers)
            && see_ge(board, tt_move, pc_tt_see_threshold)
        {
            tt_move
        } else {
            NO_MOVE
        };
        let mut pc_picker = QMovePicker::new(board, pc_tt_move, pinned, checkers);
        pc_picker.generate_and_score(board, &info.history);
        loop {
            let mv = pc_picker.next(board);
            if mv == NO_MOVE { break; }

            let candidate_beta = if is_promotion(mv) {
                probcut_beta - 32
            } else {
                probcut_beta
            };
            let candidate_see_threshold = (candidate_beta - static_eval).max(0);
            if !see_ge(board, mv, candidate_see_threshold) { continue; }

            let pc_moved_pt = board.piece_type_at(move_from(mv));
            // Colored mover, read before make_move — written to the cont-hist
            // context stack after the move so the ply+1 child reads THIS move
            // as its parent (see stack write below).
            let pc_moved_piece = board.piece_at(move_from(mv));
            let pc_captured_pt = board.captured_piece_type(mv);
            let pc_dirty = if let Some(net) = info.nnue_net.as_deref() {
                build_dirty_piece(mv, board.side_to_move, pc_moved_pt, pc_captured_pt, &board.castle_rooks, net)
            } else { DirtyPiece::recompute() };

            if let Some(acc) = &mut info.nnue_acc { acc.push(pc_dirty); }
        if info.threat_stack.active { info.threat_stack.push(crate::types::NO_MOVE, crate::types::NO_PIECE_TYPE); }
            if !board.make_move(mv) {
                if let Some(acc) = &mut info.nnue_acc { acc.pop(); }
        if info.threat_stack.active { info.threat_stack.pop(); }
                continue;
            }
                    if info.threat_stack.active {
                        info.threat_stack.absorb_deltas(board);
                    }
            info.tt.prefetch(board.hash);

            // Record this move on the cont-hist context stack before recursing.
            // ProbCut was the only recursion site that skipped this; without it
            // the ply+1 child (and its beta-cutoff cont-hist writes) read a
            // stale sibling's [piece][to] slot, corrupting the shared table.
            // Overwritten by the main move loop's own write, so no restore
            // needed. Mirrors the main loop (piece_at(from) -> go_piece).
            if pc_moved_piece != NO_PIECE && ply_u <= MAX_PLY {
                info.moved_piece_stack[ply_u] = go_piece(pc_moved_piece) as u8;
                info.moved_to_stack[ply_u] = move_to(mv);
            }

            // Cheap qsearch verification before expensive negamax (Stockfish pattern)
            let mut score = -quiescence(board, info, -candidate_beta, -candidate_beta + 1, ply + 1);

            // Only do deeper search if qsearch also beats the candidate's beta.
            if score >= candidate_beta && pc_depth > 0 {
                score = -negamax(board, info, -candidate_beta, -candidate_beta + 1, pc_depth, ply + 1, !cut_node);
            }

            board.unmake_move();
            if let Some(acc) = &mut info.nnue_acc { acc.pop(); }
        if info.threat_stack.active { info.threat_stack.pop(); }

            if info.stop.load(Ordering::Relaxed) {
                return 0;
            }

            if score >= candidate_beta {
                info.stats.probcut_cutoffs += 1;
                // TT stores the RAW verified score (a tighter lower bound than
                // the dampened value) and preserves the sticky PV flag — matches
                // Stockfish. Prior code stored `dampened` and
                // hardcoded tt_pv=false, losing both pruning information on
                // future probes and the PV stickiness used by LMR reduction
                // decisions. Return value is still dampened for normal
                // scores — score was verified at probcut_beta = beta+margin,
                // not beta. Decisive mate/TB scores are exact enough that
                // margin subtraction corrupts their distance/range; SF avoids
                // damped decisive ProbCut returns.
                // Stored depth = verification depth + 1 (the ProbCut move
                // itself). SF/Obsidian/Plenty all keep this invariant; the
                // old `depth - 3` overstated verification by 1 ply whenever
                // `improving` reduced pc_depth, and stored -1/0 for the
                // qsearch-only shallow case (SF stores 1 there).
                info.tt.store(
                    board.hash, pc_depth.max(0) + 1, score_to_tt(score, ply),
                    TT_FLAG_LOWER, mv, raw_eval, tt_pv,
                );
                if is_decisive(score) {
                    return score;
                }
                return score - (candidate_beta - beta);
            }
        }
    }

    if tt_static_eval_hit && depth >= 3 {
        info.materialize_tt_barrier(board);
    }

    // Continuation history lookup from search stack.
    let safe_ply = ply_u.min(MAX_PLY - 1);
    let mut prev_piece_for_cont: usize = 0; // go_piece index (1-12), 0 = none
    let mut prev_to_for_cont: u8 = 0;
    let mut prev2_piece_for_cont: usize = 0; // ply-2 (grandparent move)
    let mut prev2_to_for_cont: u8 = 0;

    // Ply-1: parent's move (for continuation history)
    if ply_u >= 1 {
        let gp = info.moved_piece_stack[ply_u - 1] as usize;
        let to_sq = info.moved_to_stack[ply_u - 1];
        if gp != 0 {
            prev_piece_for_cont = gp;
            prev_to_for_cont = to_sq;
        }
    }

    // Ply-2: grandparent's move (correct — uses stack, not stale board.piece_at)
    if ply_u >= 2 {
        let gp2 = info.moved_piece_stack[ply_u - 2] as usize;
        let to_sq2 = info.moved_to_stack[ply_u - 2];
        if gp2 != 0 {
            prev2_piece_for_cont = gp2;
            prev2_to_for_cont = to_sq2;
        }
    }

    // Pawn history pointer for this position's pawn structure
    let ph_idx = (board.pawn_hash as usize) & (PAWN_HIST_SIZE - 1);

    // Use MovePicker for staged move generation
    let prev_move = if !board.undo_stack.is_empty() {
        board.undo_stack[board.undo_stack.len() - 1].mv
    } else {
        NO_MOVE
    };
    let pawn_hist_ref = Some(&info.pawn_hist[ph_idx] as &[[i16; 64]; 13]);
    // At the root, search this thread's own best move from its last completed
    // iteration first. Under Lazy SMP the shared TT's root entry may have been
    // written by another thread; ordering this thread's root by it would make
    // the thread re-search someone else's choice first. Ordering only — every
    // other use of tt_move above (cutoffs, extensions, reductions) is unchanged.
    let order_move = if ply == 0
        && info.root_prev_best != NO_MOVE
        && info.excluded_move[ply_u] == NO_MOVE
    {
        info.root_prev_best
    } else {
        tt_move
    };
    let mut picker = if in_check {
        MovePicker::new_evasion(order_move, safe_ply, checkers, pinned, &info.history, &info.cont, prev_move, pawn_hist_ref, enemy_attacks, &info.moved_piece_stack, &info.moved_to_stack)
    } else {
        MovePicker::new(board, order_move, safe_ply, checkers, pinned, &info.history, &info.cont, prev_move, pawn_hist_ref, enemy_attacks, &info.moved_piece_stack, &info.moved_to_stack)
    };
    picker.threat_sq = threat_sq;

    let mut best_move = NO_MOVE;
    let mut best_score = -INFINITY;
    let mut move_count = 0i32;
    // Count of how many moves at THIS node have raised alpha so far. Later
    // moves reduce more proportionally (alpha_raises reduction) — once
    // improving moves are found, the rest are progressively less likely to beat
    // them. Only fires at PV nodes (cut nodes break on first fail-high).
    let mut alpha_raise_count = 0i32;
    // EXPERIMENT (Starzix T1 #1): track PVS fail-high cascades at this node.
    // Each child that triggers a re-search (LMR failed high → re-search at
    // full depth, or zero-window PVS failed high → full-window re-search)
    // increments. On the eventual beta cutoff, scale the history bonus by
    // this count — more fail-highs at this node = stronger signal that the
    // cutoff move is genuinely good.
    let mut num_fail_highs: i32 = 0;
    // Track quiet moves searched before beta cutoff for history penalty
    let mut quiets_tried = [NO_MOVE; 64];
    let mut quiets_count = 0usize;

    // Track captures searched before beta cutoff for capture history penalty
    let mut captures_tried: [(u8, u8, u8); 32] = [(0, 0, 0); 32]; // (piece, to, victim)
    let mut n_captures_tried = 0usize;

    // Skip-quiets flag: once LMP fires, skip remaining quiets without
    // re-running the gates. Note this is NOT bench-neutral despite reading
    // like a pure short-circuit — it moves the bench ~22%, and the mechanism
    // for that has never been localised.
    let mut skip_quiets = false;

    // Phase-blended shallow quiet-pruning knobs (LMP base, SEE quiet
    // multiplier), resolved once per node: 4 popcounts on the node's board.
    // Endgames want harder shallow quiet pruning than middlegames; see
    // PHASE_MAT_LO/HI in `tunables!`.
    let phase_mat = phase_material(board);
    let lmp_base = round10(phase_blend(phase_mat,
        LMP_BASE_10X.load(Ordering::Relaxed), LMP_BASE_END_10X.load(Ordering::Relaxed)));
    let see_quiet_mult = phase_blend(phase_mat, tp(&SEE_QUIET_MULT), tp(&SEE_QUIET_MULT_END));

    // PV TT-move depth floor. At a PV node the TT move is searched first and
    // full-window, so its search IS the PV line. When that move comes from an
    // entry we have strong reason to trust, a new_depth of 0 would hand it to
    // qsearch, which searches captures, evasions and at most its own TT move
    // (quiet or not; #5413 measured excluding quiet TT moves there at -1.6):
    // the reply line is then mostly scored by the child's stand-pat,
    // discarding exactly the line the entry vouched for. Flooring its new_depth at one ply restores a real reply
    // search for one move per PV node, which is cheap.
    //
    // "Strong reason to trust" reuses Coda's own thresholds, not a new knob:
    // - deep: `tt_entry.depth >= TT_DEEP_ENTRY_DEPTH`, the depth from which
    //   the TT already treats an entry as expensive enough for its extra
    //   consistency checks. The floor only bites when new_depth <= 0, i.e. at
    //   most a ply or two of depth remains, so such an entry carries several
    //   plies more evidence than this node is about to spend.
    // - decisive: a mate/TB-band score, whose line can continue with a quiet
    //   move that qsearch cannot find. `tt_entry.depth >= 1` restricts this to
    //   main-search stores (qsearch stores at depth -1), so a capture-only
    //   proof does not qualify.
    // Evaluated here, before any make_move, because score_from_tt reads this
    // node's halfmove clock.
    let pv_tt_depth_floor = is_pv
        && tt_hit
        && tt_move != NO_MOVE
        && tt_entry.depth >= 1
        && (tt_entry.depth >= crate::tt::TT_DEEP_ENTRY_DEPTH
            || is_decisive(score_from_tt(tt_entry.score, ply, board.halfmove)));

    loop {
        let mv = picker.next(board);
        if mv == NO_MOVE { break; }

        // Skip excluded move (singular extension verification search)
        if mv == info.excluded_move[ply_u] {
            continue;
        }

        // MultiPV: at the root, skip moves already assigned to a higher PV
        // line. root_ban is empty except during MultiPV>1 secondary searches,
        // so single-PV play is byte-identical.
        if ply_u == 0 && !info.root_ban.is_empty() && info.root_ban.iter().any(|&m| m == mv) {
            continue;
        }
        // `go searchmoves`: at the root, search only the listed moves. Empty
        // (the normal case) leaves play byte-identical.
        if ply_u == 0 && !info.root_allow.is_empty() && !info.root_allow.contains(&mv) {
            continue;
        }

        // Legality check: evasion picker returns legal moves, non-evasion needs explicit check.
        // Not in check here, so king moves are tested against the enemy-attack
        // map this node already holds (exact without checkers; see the method).
        if !in_check && !board.is_legal_unchecked_side(mv, pinned, enemy_attacks) {
            continue;
        }

        // Count before pruning: move ordering position affects LMR/LMP thresholds.
        // Pruned moves still count for LMR/LMP purposes — later moves in the ordering
        // should be reduced more regardless of whether earlier moves were pruned.
        move_count += 1;
        info.stats.moves_searched += 1;

        let from = move_from(mv);
        let to = move_to(mv);
        let flags = move_flags(mv);

        // Check if capture BEFORE making the move
        let is_cap = board.is_capture(mv);
        let is_promo = is_promotion(mv);

        if skip_quiets && !is_cap && !is_promo {
            trace_gate!(info, board.hash, ply, mv, "skip_quiets", depth, move_count);
            continue;
        }

        // Late Move Pruning (reordered FIRST, SF Step-14 order): at shallow
        // depths, skip late quiet moves by movecount BEFORE SEE/futility filter
        // them. Running LMP last (the prior Coda order) meant its count check
        // only saw SEE/futility survivors — a pre-filtered residual that made
        // count-pruning riskier and kept LMP_BASE blunt. SF/Berserk/
        // Obsidian all set skipQuiets before SEE/futility.
        // Formula: (LMP_BASE + depth²) / (2 - improving); check carve at depth<4.
        if ply > 0 && !in_check && depth >= 1 && depth <= tp10(&LMP_DEPTH_10X)
            && !is_cap && !is_promo
            && !is_loss(best_score)
            && beta < MATE_IN_MAX_PLY  // forced-win guard: don't count-prune quiets while proving a win
            && FEAT_LMP.load(Ordering::Relaxed)
        {
            let mut lmp_limit = (lmp_base + depth * depth) / (2 - improving as i32);
            // Predictive margin dimension: a static eval already far below alpha
            // is the best in-node signal that this will fail low, so spend fewer
            // quiets on it. Guarded on static_eval being real (it is -INFINITY
            // in check, though !in_check above already excludes that).
            // Shallow searches want a larger margin here — see LMP_ROOT_KNEE.
            let lmp_margin = tp(&LMP_MARGIN_THRESH)
                + (tp(&LMP_ROOT_KNEE) - info.root_depth).max(0) * tp(&LMP_ROOT_COEF);
            if static_eval > -INFINITY && alpha - static_eval >= lmp_margin {
                lmp_limit = (lmp_limit * tp(&LMP_MARGIN_PCT) / 100).max(1);
            }
            // The gives_direct_check carve sits inside the movecount test — only
            // pay the check-detection call when the count prune would actually
            // fire (node-count identical).
            if move_count > lmp_limit && (depth >= 4 || !board.gives_direct_check(mv)) {
                trace_gate!(info, board.hash, ply, mv, "lmp", depth, move_count);
                info.stats.lmp_prunes += 1;
                skip_quiets = true;
                picker.skip_remaining_quiets();
                continue;
            }
        }

        // SEE capture pruning: at shallow depths, prune captures that lose
        // material. SF-shaped margin: base depth*MULT plus a capture-history
        // relaxation so historically-good captures (cutoff producers) survive a
        // lower base. Prune if SEE < -margin.
        if is_cap && ply > 0 && !in_check && depth <= tp10(&SEE_CAP_DEPTH_10X)
            && mv != tt_move && !is_loss(best_score)
            && FEAT_SEE_PRUNE.load(Ordering::Relaxed)
        {
            let cap_ch = crate::movepicker::capt_hist_score_static(board, &info.history, mv);
            let cap_margin = (depth * tp(&SEE_CAP_MULT) + cap_ch * tp(&SEE_CAP_HIST) / 1024).max(0);
            if !see_ge(board, mv, -cap_margin) {
                trace_gate!(info, board.hash, ply, mv, "see_cap", depth, move_count);
                continue;
            }
        }

        // Estimated LMR depth for pre-MakeMove pruning (SEE quiet, futility).
        // Computed once and shared — no depth ceiling; at high depths lmr_d
        // collapses to 1, so thresholds naturally become permissive.
        let lmr_d = if move_count > 1 && depth >= 2 {
            // Table is centi-ply; gates want integer plies (floor = old value).
            let r = lmr_reduction((depth as usize).min(63) as i32, (move_count as usize).min(63) as i32) / LMR_SCALE;
            if r > 0 { (depth - r).max(1) } else { depth }
        } else {
            depth
        };

        // Futility pruning. Deliberately ABOVE SEE-quiet so the cheap static
        // prune fires first and SEE-quiet only runs see_ge on the survivors;
        // 5/6 reference engines order it this way.
        // Skip quiet moves when static eval + margin is below alpha. Uses shared
        // lmr_d for both gate and margin.
        if ply > 0 && static_eval > -INFINITY && !in_check
            && !is_cap && !is_promo
            && !is_loss(best_score)
            && beta < MATE_IN_MAX_PLY  // forced-win guard: don't futility-prune quiets while proving a win
            && FEAT_FUTILITY.load(Ordering::Relaxed)
            && lmr_d <= tp(&FUT_LMR_DEPTH)
        {
            let main_hist = info.history.main_score(from, to, enemy_attacks);
            let hist_adj = main_hist / 128;
            let threats_adj = any_threat_count * tp(&FUT_THREATS_MARGIN);
            let mc_adj = (move_count * tp(&FUT_MC_PER_MOVE)).min(lmr_d * tp(&FUT_PER_DEPTH));
            let futility_value = static_eval + tp(&FUT_BASE) + lmr_d * tp(&FUT_PER_DEPTH) + hist_adj + threats_adj - mc_adj;
            // Direct-check carve-out + strong-history exemption: a move that
            // gives check, or one our own history rates highly, is not futile.
            if futility_value <= alpha && main_hist < tp(&FUT_HIST_EXEMPT) && !board.gives_direct_check(mv) {
                trace_gate!(info, board.hash, ply, mv, "futility", depth, move_count);
                info.stats.futility_prunes += 1;
                // Unlike LMP, futility is move-specific: main history and the
                // reduced depth can differ across the ordered quiet tail. Let
                // later quiets face their own predicate instead of assuming
                // this first failure proves that every remaining move fails.
                continue;
            }
        }

        // SEE quiet pruning: prune quiet moves landing on attacked squares.
        // Use lmrDepth² scaling (matching Stockfish/Berserk/Obsidian).
        if ply > 0 && !in_check
            && !is_cap && !is_promo
            && mv != tt_move
            && !is_loss(best_score)
            && beta < MATE_IN_MAX_PLY  // forced-win guard: don't SEE-prune quiets while proving a win
            && FEAT_SEE_PRUNE.load(Ordering::Relaxed)
        {
            let see_quiet_threshold = -see_quiet_mult * lmr_d * lmr_d;
            if !see_ge(board, mv, see_quiet_threshold) {
                trace_gate!(info, board.hash, ply, mv, "see_quiet", depth, move_count);
                info.stats.see_prunes += 1;
                continue;
            }
        }

        // Singular extensions: verify the TT move is uniquely best by re-searching
        // this node with it excluded, at reduced depth and a window just below
        // the TT score. Outcomes: singular (+1, +2 with DEXT margin), multi-cut
        // (return without searching), or a negative extension (-1/-2/-3) when
        // alternatives are competitive. NMP, ProbCut, RFP, TT cutoffs and the
        // node-end TT store are all gated on excluded_move during the
        // verification search.
        let mut singular_extension = 0i32;
        if mv == tt_move
            && tt_move != NO_MOVE
            && ply > 0
            // Shallow searches start singular verification later — see SE_ROOT_KNEE.
            && depth >= tp10(&SE_DEPTH_10X)
                + (tp(&SE_ROOT_KNEE) - info.root_depth).max(0) * tp(&SE_ROOT_COEF) / 10
            // Deliberately NO !in_check gate. None of SF/Obsidian/Berserk/
            // Stormphrax gate SE on check, and gating it means a deep in-check
            // node's TT move (often the single forced evasion — maximally
            // singular) is never extended and gets no multicut or negative
            // extension either. Mechanically safe:
            // the SE path reads no static_eval (-INFINITY in check); the
            // correction_value margin input is position-keyed.
            && info.excluded_move[ply_u] == NO_MOVE
            && tt_hit
            && tt_entry.flag != TT_FLAG_UPPER
            && tt_entry.depth >= depth - tp(&SE_TT_DEPTH_SLACK)
            && FEAT_SINGULAR.load(Ordering::Relaxed)
        {
            // 50mr downgrade applies here too (SF: singular ttValue
            // is value_from_tt output). A downgraded mate lands in the TB
            // band and is still filtered by the !is_decisive gate below, so
            // the old over-extension concern (downgraded scores sneaking past
            // a mate-only < MATE_IN_MAX_PLY check) no longer applies.
            let tt_score_local = score_from_tt(tt_entry.score, ply, board.halfmove);

            // Skip SE for mate scores (margin comparison meaningless)
            if !is_decisive(tt_score_local) {
let singular_beta = tt_score_local - depth;
                let singular_depth = (depth - 1) / 2;

                info.excluded_move[ply_u] = tt_move;
                let singular_score = negamax(board, info, singular_beta - 1, singular_beta, singular_depth, ply, false);
                info.excluded_move[ply_u] = NO_MOVE;

                if info.stop.load(Ordering::Relaxed) {
                    return 0;
                }

                // Multi-cut fires on the verification VALUE: an alternative
                // that reaches beta by itself is a cutoff in its own right,
                // whether or not the lowered singular_beta also clears beta.
                // When singular_beta < beta the fail-soft score is still a
                // lower bound (it cleared singular_beta), and clearing beta
                // as well means the node fails high without the TT move.
                // Before this, such nodes fell through to a negative
                // extension and paid for a reduced TT-move search plus the
                // alternatives before cutting on the same evidence.
                let multicut_bound = singular_beta.max(beta);
                if singular_score >= multicut_bound {
                    // Multi-cut: alternatives are also good enough — prune the whole node.
                    // Return singular_score (SF pattern) — tighter score
                    // for downstream TT propagation than singular_beta floor.
                    // EXCEPT decisive scores: singular_score is fail-soft from a
                    // reduced (depth-1)/2 search with the TT move EXCLUDED — a
                    // mate/TB score from it is unproven at this node's depth and
                    // would be TT-stored at full depth as LOWER. SF gates with
                    // !is_decisive and falls through; Obsidian/Berserk return
                    // singularBeta. Suppressing multicut entirely in mate
                    // shapes tested WORSE here, so keep FIRING and fix only the
                    // returned value.
                    //
                    // The decisive fallback returns the threshold the
                    // verification actually proved, `multicut_bound`. When
                    // singular_beta >= beta that is singular_beta, unchanged;
                    // when singular_beta < beta, returning singular_beta would
                    // report a fail-high node with a score below beta, so the
                    // proven bound is beta.
                    info.stats.multicut += 1;
                    if is_decisive(singular_score) {
                        return multicut_bound;
                    }
                    return singular_score;
                }

                if singular_score < singular_beta {
                    // TT move is singular — no competitive alternatives.
                    //
                    // SF-pattern additive extensions with PV/quiet/
                    // correction-aware margins. PV nodes get LARGER margin
                    // (suppressed); quiet TT moves get SMALLER margin (easier);
                    // large |corrhist| REDUCES the margin (eval is uncertain →
                    // double-extend MORE readily). DEXT_CAP propagation gates the additive
                    // count so cumulative extensions stay safe.
                    //
                    // Yin/Yang frame: aggressive extensions on tactical hits
                    // ENABLE more aggressive pruning of the rest. Default
                    // BASE term puts us in a sensible starting basin; SPSA
                    // explores the equilibrium where pruning compensates.
                    let is_tt_quiet = !is_cap && !is_promo;
                    let corr_abs = correction_value(info, board, ply_u).abs();
                    let dext_margin = tp(&DEXT_MARGIN_PV) * is_pv as i32
                                    - tp(&DEXT_MARGIN_QUIET) * is_tt_quiet as i32
                                    - tp(&DEXT_MARGIN_CORR) * corr_abs / 128
                                    + tp(&DEXT_MARGIN_BASE);

                    singular_extension = 1;
                    info.stats.singular_ext += 1;
                    if info.double_ext_count[ply_u] < tp(&DEXT_CAP) {
                        let de = (singular_score < singular_beta - dext_margin) as i32;
                        singular_extension += de;
                        if de > 0 { info.stats.double_ext += 1; }
                    }
                } else if tt_score_local >= beta {
                    // TT move fails high and alternatives competitive — strong reduce
                    // 3 plies at non-PV. A TT move failing high while the
                    // alternatives stay competitive is the strongest evidence
                    // we have that a node is NOT singular, so it takes the
                    // largest negative step we apply anywhere.
                    singular_extension = competitive_se_reduction(-3, singular_score, singular_beta);
                    info.stats.negative_ext += 1;
                } else if cut_node {
                    // Cut node with competitive alternatives — moderate reduce
                    singular_extension = competitive_se_reduction(-2, singular_score, singular_beta);
                    info.stats.negative_ext += 1;
                }
                // Expected all-node (or PV) with competitive alternatives and
                // a TT score below beta: no reduction, the TT move keeps its
                // full depth. Both remaining rungs carry evidence that the
                // node will cut (the TT move already beats beta, or the node
                // is expected to cut) so the TT move can be searched cheaply
                // and an alternative relied on. Here neither holds: the node
                // is expected to fail low, every move has to be refuted, and
                // "an alternative reaches singular_beta" (a margin BELOW the
                // TT score) says nothing about the TT move being any less
                // likely to be best. Reducing it only weakens the refutation
                // of the move most likely to matter.
            }
        }

        // Save moved piece before MakeMove for consistent history indexing
        let moved_piece = board.piece_at(from);
        let moved_pt = board.piece_type_at(from);

        // Record on search stack for correct ply-2+ cont hist lookups
        if moved_piece != NO_PIECE && ply_u <= MAX_PLY {
            info.moved_piece_stack[ply_u] = go_piece(moved_piece) as u8;
            info.moved_to_stack[ply_u] = to;
        }
        let captured_pt = if is_cap {
            board.captured_piece_type(mv)
        } else {
            NO_PIECE_TYPE
        };

        // There is deliberately NO history-based pruning here. It is standard
        // in SF/Obsidian, but three attempts — Coda's own form, SF's form with
        // SF's constants, and SF's form with SPSA-tuned constants — each lost
        // 7-9 Elo. The signal history carries in Coda is already spent in move
        // ordering and in the LMR/futility depth adjustments; pruning on it
        // again double-counts. Re-add only with a contextual (not raw-threshold)
        // formulation.

        // (Futility pruning runs above SEE-quiet; Late Move Pruning runs
        // earlier still, right after the skip_quiets check — SF Step-14 order.)

        // Bad noisy pruning: skip losing captures when eval is far below alpha.
        // The optimistic bound credits what the capture could gain: the
        // victim's eval-unit value plus a capture-history term, so a losing
        // QxR is not judged by the same bound as a losing QxP, and captures
        // that have historically produced cutoffs keep a wider bound (the same
        // signal the SEE-capture gate above already uses).
        // Applied before MakeMove. Direct-check carve-out: don't prune moves
        // that give direct check.
        if FEAT_BAD_NOISY.load(Ordering::Relaxed) && is_cap && !in_check && ply > 0 && depth <= tp10(&BAD_NOISY_DEPTH_10X) && mv != tt_move
            && !is_promo && !is_loss(best_score)
            && static_eval > -INFINITY
            && static_eval + depth * tp(&BAD_NOISY_MARGIN)
                + see_value(captured_pt) * tp(&SEE_MATERIAL_SCALE) / 100 * tp(&BNFP_VICTIM_PCT) / 100
                + crate::movepicker::capt_hist_score_static(board, &info.history, mv) / tp(&BNFP_CAPT_HIST_DIV).max(1)
                <= alpha
            && !see_ge(board, mv, 0)
            && !board.gives_direct_check(mv)
        {
            trace_gate!(info, board.hash, ply, mv, "bad_noisy", depth, move_count);
            continue;
        }

        // Pre-make TT prefetch: issue the child-bucket fetch
        // BEFORE build_dirty_piece + NNUE push + make_move + threat absorb, so
        // ~all of that work overlaps the DRAM latency (vs the old post-make
        // prefetch, which had only the short pre-probe window). key_after is an
        // approximate hash (exact for the common cases; see board.rs) —
        // prefetch-only; the real probe below uses the true post-make hash.
        trace_gate!(info, board.hash, ply, mv, "searched", depth, move_count);
        info.tt.prefetch(board.key_after(mv));

        // Build NNUE dirty piece info BEFORE make_move
        let dirty = if let Some(net) = info.nnue_net.as_deref() {
            build_dirty_piece(mv, us, moved_pt, captured_pt, &board.castle_rooks, net)
        } else { DirtyPiece::recompute() };

        // Push NNUE accumulator
        if let Some(acc) = &mut info.nnue_acc { acc.push(dirty); }
        if info.threat_stack.active { info.threat_stack.push(crate::types::NO_MOVE, crate::types::NO_PIECE_TYPE); }

        if !board.make_move(mv) {
            if let Some(acc) = &mut info.nnue_acc { acc.pop(); }
        if info.threat_stack.active { info.threat_stack.pop(); }
            continue;
        }
        // Store threat deltas from make_move into accumulator stack
        if info.threat_stack.active {
            info.threat_stack.absorb_deltas(board);
        }

        // Check if move gives check (opponent is now in check after make_move).
        // The child at ply + 1 reads the same checker set from the hint slot
        // instead of recomputing it.
        let child_checkers = board.checkers();
        let gives_check = child_checkers != 0;
        if ply_u + 1 <= MAX_PLY {
            info.checkers_hint[ply_u + 1] = (board.hash, child_checkers);
        }

        let extension = 0;
        // `extension` is 0: there is no promotion-imminent (7th-rank pawn
        // push) extension here, and none of the 18 stronger engines surveyed
        // has one either. Coda carried one twice and it measured as noise both
        // times — removing it was worth Elo, as was removing the analogous
        // recapture extension.

        // FEAT_EXTENSIONS ablation (NO_EXTENSIONS=1). The flag used to gate the
        // recapture and 7th-rank promotion extensions; both were removed
        // (10a4ed7, 56f07e0) and took the flag's only read sites with them,
        // leaving it silently inert. Re-wired here to the extension mechanism
        // that survives: suppress POSITIVE singular/double extensions only.
        // Negative `singular_extension` values are reductions, and the
        // multi-cut above is a pruning device — both stay on, so the flag
        // isolates exactly what its name claims. The singular_ext/double_ext
        // counters above still count DETECTIONS, not applications.
        // Root-decidedness gate (see SE_ROOT_DECIDED_CP). Suppresses only the
        // POSITIVE extension, deliberately leaving the singular search, its
        // multi-cut and the negative extensions in place: ablating the whole SE
        // machinery costs 1.49x nodes in balanced endgames, where the negative
        // extensions are load-bearing, while suppressing positive extensions
        // alone is what buys the 0.15x in the decided ones. Shares the
        // FEAT_EXTENSIONS mechanism, which already means exactly this.
        if singular_extension > 0
            && (!FEAT_EXTENSIONS.load(Ordering::Relaxed) || info.root_decided)
        {
            singular_extension = 0;
        }

        let mut new_depth = depth - 1 + extension + singular_extension;

        // Propagate double extension counter to child
        if ply_u < MAX_PLY {
            info.double_ext_count[ply_u + 1] = info.double_ext_count[ply_u]
                + if singular_extension >= 2 { 1 } else { 0 };
        }

        if new_depth < 0 {
            new_depth = 0;
        }

        // PV TT-move depth floor (see `pv_tt_depth_floor`).
        if pv_tt_depth_floor && mv == tt_move && new_depth <= 0 {
            new_depth = 1;
        }

        let score;

        // Track quiet moves for history penalty on beta cutoff
        if !is_cap && !is_promo && quiets_count < 64 {
            quiets_tried[quiets_count] = mv;
            quiets_count += 1;
        }

        // Track captures for capture history penalty on beta cutoff
        // Store piece/to/captured for history updates after search.
        // Non-capture promotions tracked with ct=0 (empty slot) — they train
        // capture history, so they must also be malus-eligible or the empty
        // slot only ever inflates.
        if (is_cap || is_promo) && n_captures_tried < 32
            && moved_piece != NO_PIECE {
                let ct = if flags == FLAG_EN_PASSANT {
                    captured_type(PAWN)
                } else if captured_pt != NO_PIECE_TYPE {
                    captured_type(captured_pt)
                } else {
                    0
                };
                captures_tried[n_captures_tried] = (go_piece(moved_piece) as u8, to, ct as u8);
                n_captures_tried += 1;
            }

        // Late Move Reductions (LMR) + Principal Variation Search (PVS)
        let mut reduction = 0i32;
        // Explicit `move_count > 1 && mv != tt_move` guards (defensive,
        // bench-neutral). Currently safe via LMR_TABLE zero-init at
        // depth<3 / move<3, but if the table is ever populated differently
        // this would start reducing the TT move. Mirrors the guard
        // on the `lmr_cap_reduction` block below. Named rather than
        // line-numbered: the pointer that was here had rotted by ~2400 lines.
        // NOTE: `!in_check` is deliberately ABSENT — see the check-relief
        // change below, which lets late evasions be reduced.
        if !is_cap && !is_promo
            && move_count > 1 && mv != tt_move
            && FEAT_LMR.load(Ordering::Relaxed) {
            let d = (depth as usize).min(63);
            let m = (move_count as usize).min(63);
            reduction = lmr_reduction(d as i32, m as i32); // CENTI-PLY from here to the floor below

            if reduction >= LMR_SCALE {
                // Reduce less at PV nodes where accuracy matters most
                if beta - alpha > 1 {
                    reduction -= LMR_SCALE;
                }

                // Reduce more at expected cut nodes. A flat +1 at every non-PV
                // node — not distinguishing expected cut nodes (fail-high) from
                // all-nodes — leaves Elo on the table. The cross-engine idea is
                // to reduce substantially harder at cut nodes, harder still when
                // there is no TT move, and less at all-nodes. Coda's form: cut
                // nodes get the tunable LMR_CUTNODE_BUMP (+1 if no TT move),
                // all-nodes keep +1. The magnitudes are ours and SPSA owns them.
                if !is_pv {
                    reduction += if cut_node {
                        tp(&LMR_CUTNODE_BUMP_CENTI) + ((tt_move == NO_MOVE) as i32) * LMR_SCALE
                    } else {
                        // Depth-decaying all-node inflation (SF shape): the
                        // flat +1 ply reduced the deep tree as hard as the
                        // shallow one; proportional-and-decaying reduces more
                        // shallow, less deep. `reduction` here is the raw
                        // table value (PV subtraction can't have fired at an
                        // all-node), matching SF applying it to r.
                        reduction * tp(&LMR_ALLNODE_DECAY_NUM) / (256 * depth + 285)
                    };
                }

                // Reduce later moves more once this node has already raised
                // alpha (alpha_raises reduction). Fixed-point ×10. At cut nodes this is
                // 0 (they break on the first fail-high before alpha rises), so it
                // only sharpens late-move reduction at PV nodes where several
                // improving moves have already been found.
                // CONTINUOUS (commit 2): x10 = /10 * LMR_SCALE without the floor.
                reduction += alpha_raise_count * LMR_ALPHA_RAISE_10X.load(Ordering::Relaxed) * 10;

                // Reduce less when the position is improving
                if improving {
                    reduction -= LMR_SCALE;
                }

                // Evasions are eligible for LMR, but retain the same one-ply
                // protection that Coda already gives moves which give check.
                // In-check nodes have no usable static evaluation and usually
                // have a narrow move set, so applying the full ordinary quiet
                // reduction is unnecessarily aggressive.
                if in_check {
                    reduction -= LMR_SCALE;
                }

                // Reduce more when TT move is a capture
                if tt_move_noisy {
                    reduction += LMR_SCALE;
                }

                // Reduce more when opponent has few non-pawn pieces (simpler position)
                // Note: board is post-make_move, so side_to_move IS the opponent
                let opp_non_pawn = board.colors[board.side_to_move as usize]
                    & !(board.pieces[PAWN as usize] | board.pieces[KING as usize]);
                if popcount(opp_non_pawn) < 3 {
                    reduction += LMR_SCALE;
                }

                // Reduce less when moving a piece away from a pawn-attacked square.
                // Pawn attacks only, as originally measured: the term was written
                // against enemy pawn attacks and silently widened to every enemy
                // attack when `enemy_attacks` was broadened for history indexing.
                if enemy_pawn_attacks & (1u64 << from) != 0 {
                    reduction -= LMR_SCALE;
                }

                // Reduce less when move gives check (Obsidian/Alexandria/Berserk pattern)
                if gives_check {
                    reduction -= LMR_SCALE;
                }

                // Reduce less when position was previously a PV node (Alexandria/Obsidian/Seer pattern).
                // Sticky: once a position is searched as PV, tt_pv stays set even at non-PV nodes.
                if tt_pv {
                    reduction -= LMR_SCALE;
                }

                // LMR correction: TT bound already below alpha.
                // Exclude eval-only stubs (depth == -2, sentinel score -INFINITY),
                // whose sentinel score would otherwise always satisfy <= alpha.
                if tt_has_search_bound(&tt_entry) {
                    let tt_score_node = score_from_tt(tt_entry.score, ply, board.halfmove);
                    // TT already says this node can't beat alpha.
                    if tt_score_node <= alpha {
                        reduction += clock_blend(info.root_depth, tp(&LMR_TTALPHA_CENTI), tp(&LMR_TTALPHA_SHALLOW_CENTI));
                    }
                }

                // cutoff_count: the child ply keeps failing high under
                // this node — refutations come easy down there, so late moves
                // need less depth to refute. SF consensus term.
                if info.cutoff_count[ply_u + 1] > 2 {
                    reduction += tp(&LMR_CUTOFF_CNT_CENTI);
                    if !is_pv && !cut_node {
                        reduction += tp(&LMR_CUTOFF_ALLNODE_CENTI);
                    }
                }

                // Continuous history adjustment: good history reduces less, bad more
                // Uses main history + ply-1 + ply-2 continuation history (consensus).
                // Ply-2 weighted at half to avoid over-scaling the total.
                // Main history carries twice the weight of a single
                // continuation ply, since it aggregates over every context
                // rather than one specific predecessor.
                let mut hist_score = info.history.main_score(from, to, enemy_attacks) * 2;
                if moved_piece != NO_PIECE {
                    let gp = go_piece(moved_piece);
                    if prev_piece_for_cont != 0 {
                        hist_score += info.cont.t[prev_piece_for_cont][prev_to_for_cont as usize][gp][to as usize].load(std::sync::atomic::Ordering::Relaxed) as i32;
                    }
                    if prev2_piece_for_cont != 0 {
                        hist_score += info.cont.t[prev2_piece_for_cont][prev2_to_for_cont as usize][gp][to as usize].load(std::sync::atomic::Ordering::Relaxed) as i32 / 2;
                    }
                    // Pawn history: pawn-structure-aware move quality (SF/Alexandria pattern).
                    // Uses the node-level ph_idx (parent pawn hash) — this code runs
                    // post-make_move, and board.pawn_hash here is the CHILD hash, which
                    // for pawn moves reads an unrelated bucket (a write/read
                    // mismatch).
                    hist_score += info.pawn_hist[ph_idx][gp][to as usize] as i32;
                }
                // CONTINUOUS: sub-ply history adjustment (a +8000 history at
                // DIV=12000 now subtracts 0.67 ply instead of 0).
                let hist_adj = hist_score * LMR_SCALE / tp(&LMR_HIST_DIV);
                reduction -= hist_adj;

                // Complexity-aware LMR: reduce less when correction history
                // magnitude is high (uncertain eval → search deeper).
                // Reduce by the corrhist magnitude over a tunable divisor
                // (LMR_COMPLEXITY_DIV), so the size of the step is ours.
                //
                // Compare against `scaled_eval` (pre-correction, post-hm-scale)
                // so "complexity" measures only the corrhist delta magnitude,
                // not the halfmove scaling factor. Using raw_eval here would
                // conflate corrhist drift with halfmove decay, artificially
                // inflating complexity in long-halfmove positions.
                if scaled_eval > -INFINITY {
                    let complexity = (static_eval - scaled_eval).abs();
                    reduction -= complexity * LMR_SCALE / tp(&LMR_COMPLEXITY_DIV); // CONTINUOUS
                }

                // Child-eval LMR (see LMR_CHILD_EVAL_DIV). The board is
                // post-make_move, so this is the eval the child would compute
                // itself: TT static eval if present, else NNUE, handed down
                // via eval_hint so the child does not evaluate twice. Skipped
                // when the child is in check (no static eval there) and when
                // alpha is a decisive score (the gap would be meaningless).
                if !gives_check && !crate::tt::is_decisive(alpha) && ply_u + 1 <= MAX_PLY {
                    let child_tt = info.tt.probe(board.hash);
                    let child_raw = if FEAT_TT_STATIC_EVAL.load(Ordering::Relaxed)
                        && child_tt.hit && child_tt.static_eval > -4095
                    {
                        child_tt.static_eval
                    } else {
                        let ev = info.eval(board);
                        info.eval_hint[ply_u + 1] = (board.hash, ev);
                        ev
                    };
                    let child_scaled = apply_halfmove_scale(child_raw, board.halfmove);
                    let child_eval = if FEAT_CORRECTION.load(Ordering::Relaxed) {
                        corrected_eval(info, board, child_scaled, ply_u + 1)
                    } else {
                        child_scaled
                    };
                    // Shortfall of the move's resulting position below alpha,
                    // from this node's side: positive = looks bad, reduce more.
                    let shortfall = alpha + child_eval;
                    let cap = tp(&LMR_CHILD_EVAL_CAP_CENTI);
                    reduction += (shortfall * LMR_SCALE / tp(&LMR_CHILD_EVAL_DIV)).clamp(-cap, cap); // CONTINUOUS
                }

                // Threat-density LMR: reduce less when multiple pieces are
                // under pawn attack. Tactical positions need deeper search.
                // Fixed-point divisor: stored × 10. Avoids tp10 swallowing
                // sub-integer SPSA precision on this multiplicative use.
                reduction -= threat_count * 10 * LMR_SCALE / LMR_THREAT_DIV_10X.load(Ordering::Relaxed).max(1); // CONTINUOUS

                // King-pressure LMR modifier: reduce less when enemy has
                // many attackers on our king zone. Parent-node signal reused
                // from NMP/ProbCut gates — tactical king positions need depth.
                reduction -= king_zone_pressure * 10 * LMR_SCALE / LMR_KING_PRESSURE_DIV_10X.load(Ordering::Relaxed).max(1); // CONTINUOUS

                // Clamp: allow up to ONE PLY of extension (the battery's
                // reduce-less terms used to saturate at zero; a move with
                // superb history, a check, tt_pv and a wide window can now
                // earn deeper search rather than merely un-reduced), never
                // reduce past depth 1. A partial ply below zero still floors
                // to 0 at the /LMR_SCALE step, so the extension only fires
                // when the terms push a FULL ply past zero. Quiets only; the
                // capture block keeps its zero floor.
                if reduction < -LMR_SCALE {
                    reduction = -LMR_SCALE;
                }
                if reduction > (new_depth - 1) * LMR_SCALE {
                    reduction = (new_depth - 1) * LMR_SCALE;
                }
                if reduction < -LMR_SCALE {
                    reduction = -LMR_SCALE;
                }
            }
        }

        // LMR for captures: use separate capture LMR table with capture history adjustments
        if is_cap && !is_promo && move_count > 1 && mv != tt_move && FEAT_LMR.load(Ordering::Relaxed) {
            // Only reduce at non-PV nodes (zero window search). Reducing PV
            // captures by a share of the table was measured and lost.
            if beta - alpha == 1 {
                let d = (depth as usize).min(63);
                let m = (move_count as usize).min(63);
                reduction = lmr_cap_reduction(d as i32, m as i32); // CENTI-PLY

                if reduction >= LMR_SCALE {
                    // Continuous capture history adjustment: `capt_hist /
                    // LMR_HIST_DIV_CAP`, mirroring quiet-LMR's `hist_score /
                    // LMR_HIST_DIV` (a common cross-engine shape). Must NOT be a step
                    // function (±1 at some |capt_hist| threshold): the
                    // step-vs-continuous asymmetry against quiet LMR forces
                    // SPSA to compress LMR_C_CAP below LMR_C_QUIET, because a
                    // binary fire gives it no other way to express the tactical
                    // capt_hist signal.
                    //
                    // NOTE (2026-08-27 audit): that asymmetry is now fixed, but
                    // a LARGER discontinuity in the same parameter remains — the
                    // `reduction >= LMR_SCALE` gate above. Unlike the quiet
                    // table this one has no additive base, so at LMR_C_CAP=240
                    // it sits below 1 ply for most of d<=8 / m<=5 and the whole
                    // battery below is skipped there. Moving LMR_C_CAP shifts
                    // both the base AND whether any of this runs at all. If the
                    // compression persists, suspect the gate, not capt_hist.
                    if moved_piece != NO_PIECE && captured_pt != NO_PIECE_TYPE {
                        let ct = if flags == FLAG_EN_PASSANT { captured_type(PAWN) } else { captured_type(captured_pt) };
                        let capt_hist_val = info.history.capture[go_piece(moved_piece)][to as usize][ct] as i32;
                        reduction -= capt_hist_val * LMR_SCALE / tp(&LMR_HIST_DIV_CAP); // CONTINUOUS
                    }

                    // Victim-value relief: a capture of a higher-value piece
                    // reduces less. Units and seed derivation at the
                    // LMR_CAP_VICTIM_CENTI tunable. EP and pawn victims give 0.
                    if captured_pt != NO_PIECE_TYPE {
                        let excess = (see_value(captured_pt) - see_value(PAWN)).max(0);
                        reduction -= excess * tp(&LMR_CAP_VICTIM_CENTI) / 100; // CONTINUOUS
                    }

                    // Reduce less for captures that give check
                    if gives_check {
                        reduction -= LMR_SCALE;
                    }

                    // Capturing evasions get the same one-ply protection as
                    // quiet evasions; only genuinely late captures remain
                    // reduced after the floor below.
                    if in_check {
                        reduction -= LMR_SCALE;
                    }

                    // TT-says-below-alpha term, applied to noisy moves
                    // too. Same tunables and eval-stub guard as the quiet block.
                    if tt_has_search_bound(&tt_entry) {
                        let tt_score_node = score_from_tt(tt_entry.score, ply, board.halfmove);
                        if tt_score_node <= alpha {
                            reduction += clock_blend(info.root_depth, tp(&LMR_TTALPHA_CENTI), tp(&LMR_TTALPHA_SHALLOW_CENTI));
                        }
                    }

                    // cutoff_count — applied before the
                    // quiet/noisy split, so captures get it too. Same
                    // tunables as the quiet block.
                    if info.cutoff_count[ply_u + 1] > 2 {
                        reduction += tp(&LMR_CUTOFF_CNT_CENTI);
                        if !is_pv && !cut_node {
                            reduction += tp(&LMR_CUTOFF_ALLNODE_CENTI);
                        }
                    }

                    if reduction < 0 {
                        reduction = 0;
                    }
                    // Never reduce past depth 1. Same `new_depth == 0` re-clamp
                    // as the quiet-LMR path above.
                    if reduction > (new_depth - 1) * LMR_SCALE {
                        reduction = (new_depth - 1) * LMR_SCALE;
                    }
                    if reduction < 0 {
                        reduction = 0;
                    }
                }
            }
        }

        // Root-depth-aware LMR relaxation: reduce LESS when the overall
        // search is deep. Grows with how deep the search reaches, so late moves
        // are searched closer to full depth. NOT zero at STC: measured warm-TT
        // at 250ms/move this fires on 61% of moves (7% opening, 100% late
        // middlegame). See the LMR_ROOT_THRESH block for the measurement. Deliberately one formula and one tunable set, rather
        // than separate STC/LTC shapes.
        if reduction >= LMR_SCALE {
            // CONTINUOUS: /100 * LMR_SCALE(=100) cancels exactly.
            reduction -= (info.root_depth - tp(&LMR_ROOT_THRESH)).max(0) * tp(&LMR_ROOT_COEF_10X) / 10;
            if reduction < 0 { reduction = 0; }
        }

        // FLOOR once: centi-ply accumulator -> integer plies. Everything
        // downstream (reductions[] stack for hindsight, doDeeper margin,
        // lmr_depth) keeps integer semantics. floor(floor-composed terms)
        // reproduces the old integer arithmetic bit-for-bit at defaults.
        reduction /= LMR_SCALE;

        // Store reduction for child's hindsight gating
        // Hindsight slot stays non-negative (its readers compare to 0/2/3).
        info.reductions[ply_u] = reduction.max(0);

        // Track nodes per root move for node-based time management
        let nodes_before = if ply == 0 { info.nodes } else { 0 };

        // != 0: a negative reduction is a one-ply extension of the zero-window
        // probe; the re-search guard `new_depth > lmr_depth` is then false, so
        // the deeper probe stands and PVS proceeds at new_depth as usual.
        if reduction != 0 {
            info.stats.lmr_searches += 1;

            // LMR: reduced depth, zero window
            trace_gate!(info, board.hash, ply, mv, "lmr_reduced", reduction, move_count);
            let lmr_depth = new_depth - reduction;
            let mut lmr_score = -negamax(board, info, -alpha - 1, -alpha, lmr_depth, ply + 1, true);

            // The reduction applies to the reduced search ONLY: zero the slot
            // before any re-search so children of the (near-)full-depth
            // re-searches don't read a stale prior_reduction and mis-fire
            // hindsight reduce/extend (SF and Stormphrax both zero their
            // reduction slot after the reduced search).
            info.reductions[ply_u] = 0;

            if lmr_score > alpha { info.stats.ts_lmr_failhigh += 1; }
            if lmr_score > alpha && !info.stop.load(Ordering::Relaxed) {
                // LMR failed high: doDeeper/doShallower before re-search.
                //
                // Both margins below are CENTIPAWNS. Coda once used
                // `new_depth` (an integer depth, 5-20) directly as the
                // do_shallower margin; it happened to land in a workable
                // range, which masked the unit error for a long time.
                num_fail_highs += 1; // LMR fail-high cascade (Starzix pattern).
                let mut do_deeper_adj = 0;
                if lmr_score > best_score + 60 + 10 * reduction {
                    do_deeper_adj = 1;
                } else if lmr_score < best_score + 20 {
                    do_deeper_adj = -1;
                }

                // Mutate new_depth itself so the adjustment persists into the
                // full-window PVS re-search below (SF/Obsidian/Alexandria/
                // Stormphrax all mutate newDepth). Applying it inline instead
                // runs the PV re-search SHALLOWER than the zero-window search
                // that justified it.
                new_depth += do_deeper_adj;
                // Guard: only re-search when new_depth actually changed from lmr_depth.
                // do_shallower with reduction==1 makes new_depth == lmr_depth — the
                // re-search would duplicate the already-completed LMR search. Every
                // reference engine guards with `if new_depth > lmr_depth`.
                if new_depth > lmr_depth {
                    info.stats.ts_lmr_research += 1;
                    lmr_score = -negamax(board, info, -alpha - 1, -alpha, new_depth, ply + 1, !cut_node);
                }

                // Post-LMR-research cont-hist nudge (Berserk pattern).
                // After the zero-window re-search, nudge cont-hist
                // based on whether re-search confirmed or refuted the LMR prediction:
                //   score >= beta:  re-search confirmed move good → +bonus
                //   score <= alpha: re-search confirmed move bad  → -malus
                //   else (alpha < score < beta): PVS decides; no nudge here.
                // Adds signal density beyond beta-cutoff updates. Quiet moves only.
                if !is_cap && moved_piece != NO_PIECE {
                    let nudge_depth = (new_depth - 1).max(1);
                    let nudge_bonus = if lmr_score >= beta {
                        history_bonus(nudge_depth)
                    } else if lmr_score <= alpha {
                        -history_bonus(nudge_depth)
                    } else {
                        0
                    };
                    if nudge_bonus != 0 {
                        let gp_mv = go_piece(moved_piece);
                        // base = current cont_hist + main_hist / 2 (concept from Stormphrax).
                        let main_score_v = info.history.main_score(from, to, enemy_attacks);
                        let ch_offsets = [1usize, 2, 4, 6];
                        for &off in &ch_offsets {
                            if ply_u >= off {
                                let prior_piece = info.moved_piece_stack[ply_u - off] as usize;
                                let prior_to = info.moved_to_stack[ply_u - off] as usize;
                                if prior_piece > 0 && prior_piece < crate::movepicker::CONT_PLANES && prior_to < 64 {
                                    // Uniform bonus across offsets {1,2,4,6},
                                    // as Berserk/Alexandria/Stormphrax do —
                                    // NOT a [bonus, b/2, b/2, b/2] taper.
                                    let ch_b = nudge_bonus;
                                    let cur_cont = info.cont.t[prior_piece][prior_to][gp_mv][to as usize].load(std::sync::atomic::Ordering::Relaxed) as i32;
                                    let base = cur_cont + main_score_v / 2;
                                    History::update_cont_history_with_base(
                                        &info.cont.t[prior_piece][prior_to][gp_mv][to as usize],
                                        cur_cont,
                                        base,
                                        ch_b,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            if lmr_score > alpha && lmr_score < beta && !info.stop.load(Ordering::Relaxed) {
                // PVS failed high: full window re-search
                score = -negamax(board, info, -beta, -alpha, new_depth, ply + 1, false);
            } else {
                score = lmr_score;
            }
        } else if move_count > 1 && FEAT_PVS.load(Ordering::Relaxed) {
            // PVS: zero-window for non-first moves
            let mut pvs_score = -negamax(board, info, -alpha - 1, -alpha, new_depth, ply + 1, !cut_node);
            if pvs_score > alpha && pvs_score < beta && !info.stop.load(Ordering::Relaxed) {
                num_fail_highs += 1; // Starzix T1 #1: PVS fail-high cascade.
                // Failed high: full window re-search
                pvs_score = -negamax(board, info, -beta, -alpha, new_depth, ply + 1, false);
            }
            score = pvs_score;
        } else {
            // First move: always full window. Child cut_node: at a PV node the
            // first child is itself a PV node (never a cut node) -> false; at a
            // non-PV node the first child's expected type is the negation of
            // this node's (all-node -> child is cut; cut-node -> first child is
            // all after the cutoff move) -> !cut_node, the usual node-type
            // alternation.
            // Hardcoding `false` here mislabels every non-PV first move as an
            // all-node and disables the NMP/IIR/TT-cutoff node-type guards
            // along that whole spine.
            let child_cut = if is_pv { false } else { !cut_node };
            score = -negamax(board, info, -beta, -alpha, new_depth, ply + 1, child_cut);
        }

        board.unmake_move();
        if let Some(acc) = &mut info.nnue_acc { acc.pop(); }
        if info.threat_stack.active { info.threat_stack.pop(); }

        // Accumulate nodes for this root move
        if ply == 0 {
            let idx = root_move_index(mv);
            info.root_move_nodes[idx] += info.nodes - nodes_before;
        }

        if info.stop.load(Ordering::Relaxed) {
            return 0;
        }

        if score > best_score {
            best_score = score;
            best_move = mv;

            if score > alpha {
                alpha = score;
                alpha_raise_count += 1;

                // Update triangular PV table
                if ply_u <= MAX_PLY {
                    info.pv_table[ply_u][0] = mv;
                    let child_len = if ply_u < MAX_PLY { info.pv_len[ply_u + 1] } else { 0 };
                    let copy_len = child_len.min(MAX_PLY - ply_u);
                    for i in 0..copy_len {
                        info.pv_table[ply_u][1 + i] = info.pv_table[ply_u + 1][i];
                    }
                    info.pv_len[ply_u] = 1 + child_len;
                }

                if alpha >= beta {
                    info.stats.beta_cutoffs += 1;
                    info.cutoff_count[ply_u] += 1;
                    if move_count == 1 { info.stats.first_move_cutoffs += 1; }
                    info.stats.cuts_by_depth[ts_bucket] += 1;
                    if move_count == 1 { info.stats.first_cuts_by_depth[ts_bucket] += 1; }
                    // First-move fail-high source split:
                    // class 0 = cutoff move is the TT move, 1 = noisy
                    // (capture/promo), 2 = quiet; separately condition on
                    // whether a TT move existed at this node at all.
                    {
                        let cls = if mv == tt_move { 0 }
                            else if is_cap || is_promo { 1 } else { 2 };
                        info.stats.cut_by_source[cls] += 1;
                        if move_count == 1 { info.stats.first_cut_by_source[cls] += 1; }
                        // True quiet-stage ordering quality: the cutter's rank
                        // AMONG QUIETS (quiets_tried includes the cutter).
                        if cls == 2 && quiets_count > 0 {
                            info.stats.cut_quiet_rank_sum += quiets_count as u64;
                            if quiets_count == 1 { info.stats.cut_quiet_rank1 += 1; }
                        }
                        let had_tt = (tt_move != NO_MOVE) as usize;
                        info.stats.cut_by_ttpresence[had_tt] += 1;
                        if move_count == 1 { info.stats.first_cut_by_ttpresence[had_tt] += 1; }
                    }
                    info.stats.cutoff_movecount_sum += move_count as u64;
                    info.stats.cutoff_movecount_sq_sum += (move_count as u64) * (move_count as u64);

                    // Beta cutoff - update history for quiet moves.
                    // The !is_promo gate matters: letting non-capture promotions
                    // take the quiet branch writes main/cont/pawn-history
                    // bonuses for a move the picker orders in the CAPTURE stage,
                    // polluting cells that genuine quiets read (quiets_tried
                    // already excludes promos). They belong in the capture
                    // branch, training the capt-hist empty slot the read side
                    // uses — SF capture_stage semantics.
                    if !is_cap && !is_promo {
                        // Depth-boost on a big fail-high. Two triggers
                        // (Stormphrax: cutoff beat static eval; improving) can
                        // stack for +2 depth.
                        let bonus_depth = depth
                            + if !in_check && static_eval <= best_score { 1 } else { 0 }
                            + if improving { 1 } else { 0 };
                        // numFailHighs multiplicative scaling (Starzix pattern)
                        // — more cascades = stronger cutoff confidence.
                        let raw_bonus = history_bonus(bonus_depth);
                        let scale_factor = num_fail_highs.min(tp10(&NFH_CAP_10X));
                        // Fixed-point divisor (stored × 10).
                        let mut bonus = raw_bonus + raw_bonus * scale_factor * 10 / NFH_DIV_10X.load(Ordering::Relaxed).max(1);
                        // At non-PV nodes, amplify the cutoff move's bonus by the
                        // number of moves searched before it cut off (more
                        // competition survived = stronger signal). Best-move bonus
                        // only — the malus is left unscaled.
                        if !is_pv {
                            let siblings = (quiets_count + n_captures_tried) as i32;
                            bonus += bonus * siblings / tp(&HIST_SIBLING_DIV);
                        }
                        // Malus magnitude: separate constants, same scaling chain
                        // (identical to bonus at default tunables → bench-identical).
                        let raw_malus = history_malus(bonus_depth);
                        let malus = raw_malus + raw_malus * scale_factor * 10 / NFH_DIV_10X.load(Ordering::Relaxed).max(1);

                        // Update main history
                        History::update_history(
                            info.history.main_entry(from, to, enemy_attacks),
                            bonus,
                        );

                        // Update continuation history at plies 1, 2, 4, 6
                        // Ply-1 at full bonus, plies 2/4/6 at half bonus (Obsidian pattern)
                        if moved_piece != NO_PIECE {
                            let gp_mv = go_piece(moved_piece);
                            // base = current cont_hist + main_hist / 2 (concept from Stormphrax).
                            let main_score_v = info.history.main_score(from, to, enemy_attacks);
                            let ch_offsets = [1usize, 2, 4, 6];
                            for &off in ch_offsets.iter() {
                                if ply_u >= off {
                                    let prior_piece = info.moved_piece_stack[ply_u - off] as usize;
                                    let prior_to = info.moved_to_stack[ply_u - off] as usize;
                                    if prior_piece > 0 && prior_piece < crate::movepicker::CONT_PLANES && prior_to < 64 {
                                        // B1: uniform bonus (see LMR nudge site above).
                                        let ch_bonus = bonus;
                                        let cur_cont = info.cont.t[prior_piece][prior_to][gp_mv][to as usize].load(std::sync::atomic::Ordering::Relaxed) as i32;
                                        let base = cur_cont + main_score_v / 2;
                                        History::update_cont_history_with_base(
                                            &info.cont.t[prior_piece][prior_to][gp_mv][to as usize],
                                            cur_cont,
                                            base,
                                            ch_bonus,
                                        );
                                    }
                                }
                            }
                        }

                        // Update pawn history
                        if moved_piece != NO_PIECE {
                            let gp = go_piece(moved_piece);
                            let v = info.pawn_hist[ph_idx][gp][to as usize] as i32;
                            let clamped = bonus.clamp(-16384, 16384);
                            let new_v = v + clamped - v * clamped.abs() / 16384;
                            info.pawn_hist[ph_idx][gp][to as usize] = new_v.clamp(-32000, 32000) as i16;
                        }

                        // Penalize all quiet moves tried before the cutoff move
                        for i in 0..quiets_count.saturating_sub(1) {
                            let q = quiets_tried[i];
                            let qf = move_from(q);
                            let qt = move_to(q);
                            History::update_history(
                                info.history.main_entry(qf, qt, enemy_attacks),
                                -malus,
                            );

                            // Penalize continuation history at plies 1, 2, 4, 6.
                            // T6: base uses qf,qt move's main_score (the move being malused).
                            {
                                let q_piece = board.piece_at(qf);
                                if q_piece != NO_PIECE {
                                    let gp_q = go_piece(q_piece);
                                    let q_main_score = info.history.main_score(qf, qt, enemy_attacks);
                                    let ch_offsets = [1usize, 2, 4, 6];
                                    for &off in ch_offsets.iter() {
                                        if ply_u >= off {
                                            let prior_piece = info.moved_piece_stack[ply_u - off] as usize;
                                            let prior_to = info.moved_to_stack[ply_u - off] as usize;
                                            if prior_piece > 0 && prior_piece < crate::movepicker::CONT_PLANES && prior_to < 64 {
                                                // B1: uniform penalty (see bonus site above).
                                                let ch_pen = -malus;
                                                let cur_cont = info.cont.t[prior_piece][prior_to][gp_q][qt as usize].load(std::sync::atomic::Ordering::Relaxed) as i32;
                                                let base = cur_cont + q_main_score / 2;
                                                History::update_cont_history_with_base(
                                                    &info.cont.t[prior_piece][prior_to][gp_q][qt as usize],
                                                    cur_cont,
                                                    base,
                                                    ch_pen,
                                                );
                                            }
                                        }
                                    }
                                }
                            }

                            // Penalize pawn history
                            {
                                let q_piece = board.piece_at(qf);
                                if q_piece != NO_PIECE {
                                    let gp = go_piece(q_piece);
                                    let v = info.pawn_hist[ph_idx][gp][qt as usize] as i32;
                                    let clamped = (-malus).clamp(-16384, 16384);
                                    let new_v = v + clamped - v * clamped.abs() / 16384;
                                    info.pawn_hist[ph_idx][gp][qt as usize] = new_v.clamp(-32000, 32000) as i16;
                                }
                            }
                        }

                    } else {
                        // Capture caused beta cutoff: bonus the cutoff capture.
                        // No depth boost here, unlike the quiet site above.
                        let cap_bonus_depth = depth;
                        // numFailHighs multiplicative scaling, as at the quiet
                        // site: more cascades = stronger cutoff confidence.
                        let raw_cap_bonus = capture_history_bonus(cap_bonus_depth);
                        let scale_factor = num_fail_highs.min(tp10(&NFH_CAP_10X));
                        // Fixed-point divisor (stored × 10).
                        let cap_bonus = raw_cap_bonus + raw_cap_bonus * scale_factor * 10 / NFH_DIV_10X.load(Ordering::Relaxed).max(1);
                        // captured_pt == NO_PIECE_TYPE here means a non-capture
                        // promotion (the only non-capture route into this branch):
                        // train slot 0 ("empty") — the slot capt_hist_score_static
                        // reads when ordering non-capture promos.
                        if moved_piece != NO_PIECE {
                            let cpt = if flags == FLAG_EN_PASSANT {
                                captured_type(PAWN)
                            } else if captured_pt != NO_PIECE_TYPE {
                                captured_type(captured_pt)
                            } else {
                                0
                            };
                            History::update_cont_history(
                                &mut info.history.capture[go_piece(moved_piece)][to as usize][cpt],
                                cap_bonus,
                            );
                        }
                    }


                    // Unconditionally penalize all tried captures that didn't cause cutoff
                    // (matching Stockfish/Obsidian — captures that fail should be
                    // penalized regardless of whether the best move was quiet or tactical)
                    {
                        // numFailHighs multiplicative scaling — mirrors the
                        // capture-BONUS path exactly so the failed captures'
                        // penalty tracks the cutoff capture's bonus. Omitting it
                        // here (the easy mistake: this is the least obvious of
                        // the beta-cutoff history updates) slowly inflates
                        // capture-history magnitude relative to the scaled
                        // bonuses and to quiets.
                        let raw_cap_malus = capture_history_malus(depth);
                        let scale_factor = num_fail_highs.min(tp10(&NFH_CAP_10X));
                        let cap_malus = raw_cap_malus + raw_cap_malus * scale_factor * 10 / NFH_DIV_10X.load(Ordering::Relaxed).max(1);
                        // is_promo joins is_cap: a promo cutoff move is the
                        // last captures_tried entry and must not malus itself.
                        let cap_count = if is_cap || is_promo { n_captures_tried.saturating_sub(1) } else { n_captures_tried };
                        for i in 0..cap_count {
                            let (cp, ct, cv) = captures_tried[i];
                            History::update_cont_history(
                                &mut info.history.capture[cp as usize][ct as usize][cv as usize],
                                -cap_malus,
                            );
                        }
                    }
                    break;
                }
            }
        }
    }

    // Check for checkmate or stalemate
    // TREESTATS: node exit — width = moves actually searched at this node
    // (includes cutoff breaks; nodes that pruned before the move loop appear
    // in nodes_by_depth but not here, so 1 − width_cnt/nodes per bucket is
    // the pre-move-loop exit rate, matching the SF-side convention).
    info.stats.width_sum_by_depth[ts_bucket] += move_count as u64;
    info.stats.width_cnt_by_depth[ts_bucket] += 1;

    if move_count == 0 {
        if info.excluded_move[ply_u] != NO_MOVE {
            // Singular verification: no alternative found, return alpha
            return alpha;
        }
        if in_check {
            // Checkmate - return negative mate score adjusted for ply
            return -MATE_SCORE + ply;
        }
        // Stalemate
        return 0;
    }

    // TB floor: a non-cutting winning TB hit established `tb_score` as ground
    // truth. If the local search couldn't beat it, return / store the TB
    // value instead of the sub-TB local result. Without this the next
    // block stores UPPER below TB truth and poisons future probes.
    if let Some(floor) = tb_floor {
        if best_score < floor {
            best_score = floor;
        }
    }
    // TB ceiling: the mirror of the floor for a proven loss. The local search
    // may come back with a less-bad score (see the note at the probe); clamp it
    // so neither the return value nor the TT store claims better than the table
    // allows. The ceiling can be above beta: in that case a LOWER bound is
    // justified only by the search's fail-high, not by the WDL loss alone.
    if let Some(ceiling) = tb_ceiling {
        if best_score > ceiling {
            best_score = ceiling;
        }
    }

    // Store in transposition table (skip during singular verification)
    // Also skip if search was stopped — partial results corrupt the TT.
    // Child nodes that completed before stop are individually valid but
    // the parent's best_score is based on an incomplete move list.
    if info.excluded_move[ply_u] == NO_MOVE && !info.stop.load(Ordering::Relaxed) {
        let flag = if best_score <= alpha_orig {
            TT_FLAG_UPPER
        } else if best_score >= beta {
            TT_FLAG_LOWER
        } else {
            TT_FLAG_EXACT
        };

        // Fail-low node histogram (stats only): depth x margin x quiets.
        if flag == TT_FLAG_UPPER && move_count > 0 && best_score.abs() < MATE_IN_MAX_PLY {
            let d_band = if depth <= 4 { 0 } else if depth <= 8 { 1 } else { 2 };
            let margin = (alpha_orig - best_score).max(0);
            let m_band = if margin < 50 { 0 } else if margin < 150 { 1 }
                else if margin < 300 { 2 } else { 3 };
            let q_band = if quiets_count <= 2 { 0 } else if quiets_count <= 5 { 1 }
                else if quiets_count <= 9 { 2 } else { 3 };
            let idx = m_band * 4 + q_band;
            info.stats.b_probe_nodes[d_band][idx] += 1;
            info.stats.b_probe_quiets[d_band][idx] += quiets_count as u64;
            info.stats.b_probe_late[d_band][idx] += (quiets_count.saturating_sub(2)) as u64;
        }

        // Remember this thread's own root result (the move a T=1 search would
        // find in its root TT entry) for root ordering on the next search.
        if ply == 0 && best_move != NO_MOVE && info.excluded_move[0] == NO_MOVE {
            info.root_prev_best = best_move;
        }

        // Adjust mate score for storage (relative to this position)
        let store_score = score_to_tt(best_score, ply);

        if FEAT_TT_STORE.load(Ordering::Relaxed) {
            // A fail-low under a PV-class parent: no move beat alpha here, so
            // the opponent's last move was good and this node belongs to the PV
            // region on revisit. Inherit the parent's tt_pv into the store.
            let tt_pv = tt_pv || (best_score <= alpha_orig && ply_u > 0 && info.tt_pv_stack[ply_u - 1]);
            info.tt.store(board.hash, depth, store_score, flag, best_move, raw_eval, tt_pv);
        }
    }

    // Fail-low prior-countermove bonus (SF technique, simplified core).
    // When this node fails low with NO best move, the opponent's previous
    // quiet move "worked" — credit it in the cont-hist context of our move
    // before that, so the PARENT tries better siblings sooner. All-nodes are
    // the majority class in a big tree, and without this the search learns
    // nothing from them (history updates would fire only on beta cutoffs and
    // TT cutoffs). Indexing mirrors the TT-cutoff cont-hist malus site
    // (moved_piece_stack, pre-move pieces).
    // NOTE: SF's gate fires only when no move raised alpha
    // (they set their best-move only on alpha raises). Coda tracks a fail-soft
    // best_move below alpha too, so the equivalent condition here is the
    // fail-low bound itself, NOT best_move == NO_MOVE (which never holds).
    if best_score <= alpha_orig
        && info.excluded_move[ply_u] == NO_MOVE
        && !info.stop.load(Ordering::Relaxed)
        && ply_u >= 2
    {
        let stack_len = board.undo_stack.len();
        if stack_len >= 2 {
            let opp_undo = &board.undo_stack[stack_len - 1];
            let our_undo = &board.undo_stack[stack_len - 2];
            if opp_undo.mv != NO_MOVE && opp_undo.captured == NO_PIECE_TYPE
                && our_undo.mv != NO_MOVE
            {
                let opp_gp = info.moved_piece_stack[ply_u - 1] as usize;
                let our_gp = info.moved_piece_stack[ply_u - 2] as usize;
                let opp_to = info.moved_to_stack[ply_u - 1] as usize;
                let our_to = info.moved_to_stack[ply_u - 2] as usize;
                if opp_gp > 0 && opp_gp < crate::movepicker::CONT_PLANES
                    && our_gp > 0 && our_gp < crate::movepicker::CONT_PLANES
                    && opp_to < 64 && our_to < 64
                {
                    let bonus = history_bonus(depth) * tp(&FAIL_LOW_PREV_BONUS_PCT) / 100;
                    History::update_shared_cont(
                        &info.cont.t[our_gp][our_to][opp_gp][opp_to],
                        bonus,
                    );
                }
            }
        }
    }

    // Update pawn-hash correction history when we have a reliable score.
    //
    // Skip when best_move is a capture/promotion: the score delta
    // (best_score - raw_eval) is then dominated by material change, not the
    // positional-eval miscalibration correction history is trying to learn.
    // Training on noisy bestmoves pollutes the tables. Matches Stockfish
    // (skip the update when the best move is a capture/promotion).
    let best_move_noisy = best_move != NO_MOVE && {
        board.is_capture(best_move)
            || is_promotion(best_move)
    };
    // Correction history update: train on BOTH directions of error.
    // Previously gated on `best_score > alpha_orig` (fail-high only), which
    // never trained on fail-low (all-node) positions where static eval was
    // over-optimistic. SF updates on fail-low when the error
    // direction is consistent: bound==Upper && best_score < static_eval means
    // eval predicted higher than any move achieved — train correction downward.
    let corrhist_lower_ok = best_score > alpha_orig   // fail-high: lower bound
        && !(best_score >= beta && best_score <= static_eval); // direction-consistent
    let corrhist_upper_ok = best_score <= alpha_orig  // fail-low: upper bound
        && best_score < static_eval;                   // corrected eval was over-optimistic
    if !in_check
        && !best_move_noisy
        && info.excluded_move[ply_u] == NO_MOVE
        && (corrhist_lower_ok || corrhist_upper_ok)
        // is_decisive covers the mate OR TB range
        && !is_decisive(best_score)
        && scaled_eval > -(MATE_IN_MAX_PLY)
        && !info.stop.load(Ordering::Relaxed)
    {
        // Train the update against the CORRECTED eval (`static_eval`, the
        // residual after correction), like SF/Obsidian/Berserk — NOT the raw
        // `scaled_eval`. Training on raw makes the gravity fixed point the
        // rail itself (magnitude-blind), which manufactures phantom evals in
        // fortress positions; the residual converges to the true correction
        // and self-stabilises. Both are in scaled space, so the err term
        // isolates positional miscalibration rather than halfmove decay.
        update_correction_history(info, board, best_score, static_eval, depth, ply_u);
    }

    // Fail-high score blending: dampen inflated cutoff scores at non-PV nodes.
    //
    // Skip blending when we're inside an SE verification search (excluded_move
    // is set on this ply). The dampened return value would feed into the
    // singular_score → DEXT-margin comparison upstream, biasing DEXT toward
    // single extensions on otherwise-double-extension-eligible TT moves.
    // SE verification needs the raw cutoff score to make the right extension
    // call.
    if best_score >= beta && beta - alpha_orig == 1 && depth >= tp10(&FH_BLEND_DEPTH_10X)
        && !is_decisive(best_score)
        && info.excluded_move[ply_u] == NO_MOVE
        && FEAT_FH_BLEND.load(Ordering::Relaxed)
    {
        // Divisor floor: SPSA can perturb FH_BLEND_OFFSET to 0 AND
        // FH_BLEND_DEPTH_10X low enough that the gate admits depth=0,
        // producing a 0+0 divisor → div-by-zero panic. Clamp.
        return (best_score * depth + beta) / (depth + tp(&FH_BLEND_OFFSET)).max(1);
    }

    best_score
}

/// History bonus: linear depth-based bonus for history updates.
/// Consensus shape across SF/Clarity/Obsidian: a clamped linear-in-depth
/// bonus (min(MAX, MULT*d - OFFSET)), each engine with its own coefficients.
/// Our old depth² formula gave values ~27× too small at low depth to
/// influence move ordering.
fn history_bonus(depth: i32) -> i32 {
    // Offset shape — the consensus linear-in-depth bonus (SF/Clarity/Obsidian
    // all use MULT*d - OFFSET) with Coda's own SPSA-tuned coefficients; same
    // form as our capture-history's `MULT * d - BASE`. Clamped at 0 to avoid
    // negative bonuses at very shallow depth (which would corrupt
    // gravity updates) and at MAX to cap the late-depth plateau.
    (tp(&HIST_BONUS_MULT) * depth - tp(&HIST_BONUS_OFFSET)).clamp(0, tp(&HIST_BONUS_MAX))
}

fn capture_history_bonus(depth: i32) -> i32 {
    (tp(&CAP_HIST_MULT) * depth - tp(&CAP_HIST_BASE)).clamp(0, tp(&CAP_HIST_MAX))
}

/// Malus (penalty) magnitude for quiet-history updates. Same shape as
/// history_bonus but with independent constants — see the tunables!
/// comment at HIST_MALUS_MULT for the cross-engine rationale.
fn history_malus(depth: i32) -> i32 {
    (tp(&HIST_MALUS_MULT) * depth - tp(&HIST_MALUS_OFFSET)).clamp(0, tp(&HIST_MALUS_MAX))
}

/// Malus magnitude for capture-history updates (independent constants).
fn capture_history_malus(depth: i32) -> i32 {
    (tp(&CAP_HIST_MALUS_MULT) * depth - tp(&CAP_HIST_MALUS_BASE)).clamp(0, tp(&CAP_HIST_MALUS_MAX))
}

/// Quiescence search wrapper.
/// Splice `mv` and the child's PV into `pv_table[ply]` after an alpha raise in
/// quiescence. No-op at non-PV nodes (their PV is never read) and at the array
/// edge. `pv_len` is set from the number of entries actually copied, so it can
/// never claim more than the row holds.
#[inline]
fn qs_update_pv(info: &mut SearchInfo, is_pv: bool, ply_u: usize, mv: Move) {
    if !is_pv || ply_u >= MAX_PLY {
        return;
    }
    info.pv_table[ply_u][0] = mv;
    let child_len = info.pv_len[ply_u + 1];
    let copy_len = child_len.min(MAX_PLY - ply_u);
    for i in 0..copy_len {
        info.pv_table[ply_u][1 + i] = info.pv_table[ply_u + 1][i];
    }
    info.pv_len[ply_u] = 1 + copy_len;
}

fn quiescence(
    board: &mut Board,
    info: &mut SearchInfo,
    alpha: i32,
    beta: i32,
    ply: i32,
) -> i32 {
    quiescence_with_depth(board, info, alpha, beta, ply, 0)
}

/// Quiescence search with depth tracking.
fn quiescence_with_depth(
    board: &mut Board,
    info: &mut SearchInfo,
    mut alpha: i32,
    beta: i32,
    ply: i32,
    qs_depth: i32,
) -> i32 {
    info.stats.qnodes += 1;
    info.stats.nodes_by_depth[0] += 1; // TREESTATS: qsearch = bucket 0

    // Triangular PV maintenance, mirroring negamax. QS is where a mate line
    // ends: once negamax runs out of depth the rest of the mate is proved by
    // QS check evasions, and if QS records nothing the root PV stops at the
    // QS boundary. The reporting path then pads the remainder from the TT,
    // which is a *different* line — that is how a "mate 7" info line ends up
    // carrying a PV that mates in 8, or one too short to mate at all.
    // Reset FIRST, before any early return below, so a parent's propagation
    // reads `pv_len[ply+1] == 0` for a child that short-circuits — the same
    // discipline as negamax's entry reset (which covers only the first QS
    // node, not the QS-to-QS recursion).
    // Pure bookkeeping: nothing in the search reads pv_table/pv_len, so node
    // counts are unchanged.
    let qs_pv_node = beta - alpha > 1;
    let qs_pv_ply = ply as usize;
    if qs_pv_ply <= MAX_PLY {
        info.pv_len[qs_pv_ply] = 0;
    }

    // Draw detection: repetition and 50-move rule. No contempt term.
    let draw_score = 0;
    if is_rule50_draw(board) {
        return draw_score;
    }
    // FIDE Art 5.2: insufficient material to mate (any side). Mirrors
    // negamax's guard, which exists for the drawn KB-vs-K class seen in
    // live play. QS recurses capture chains that can transition into drawn
    // KvK / KBvK / KBvKB-same-color without ever re-entering negamax's
    // check, so the parallel guard is needed here too.
    if board.is_insufficient_material() {
        return draw_score;
    }
    if board.is_repetition_draw(ply) {
        return draw_score;
    }

    // Limit quiescence depth to prevent stack overflow, and stop at the same
    // ABSOLUTE horizon negamax enforces. Without the MAX_PLY bound, qsearch
    // entered near the negamax limit recursed to ply ~190, and a checkmate there
    // returned -MATE_SCORE + ply below MATE_IN_MAX_PLY: outside the mate band,
    // so it was treated (and TT-stored) as an ordinary huge eval.
    if qs_depth >= 32 || ply as usize >= MAX_PLY {
        return apply_halfmove_scale(info.eval(board), board.halfmove);
    }

    // Prefetch TT bucket early. (No correction-row prefetch here, unlike
    // negamax: measured no gain on the stand-pat read, and it would fetch
    // five lines at every TT-cutoff and in-check QS node.)
    info.tt.prefetch(board.hash);

    info.nodes += 1;

    // Track seldepth
    if ply > info.sel_depth {
        info.sel_depth = ply;
    }

    // Check time periodically
    if info.nodes & 1023 == 0
        && info.should_stop() {
            return 0;
        }

    if info.stop.load(Ordering::Relaxed) {
        return 0;
    }

    // Cuckoo cycle detection in quiescence
    // Gate QS cuckoo on ply > 0, mirroring the main-search check.
    // Cuckoo's root-boundary STM check is undefined at ply 0.
    if ply > 0 && alpha < 0 && FEAT_CUCKOO.load(Ordering::Relaxed) && crate::cuckoo::has_game_cycle(board, ply) {
        alpha = 0;
        if alpha >= beta {
            return alpha;
        }
    }

    // Probe transposition table
    let tt_entry = info.tt.probe(board.hash);
    let tt_move = if tt_entry.hit { tt_entry.best_move } else { NO_MOVE };

    let tt_hit = tt_entry.hit;
    let tt_cur_gen = info.tt.current_generation();
    info.stats.tt_probes += 1;
    if tt_hit {
        info.stats.tt_hits += 1;
        if tt_entry.generation != tt_cur_gen {
            info.stats.tt_cross_gen_hits += 1;
        }
    }

    if tt_hit && tt_entry.depth >= -1 {
        // 50mr mate/TB downgrade happens inside score_from_tt, so both the
        // cutoff conditions and the returned value use the sanitized score
        // (SF: ttValue is value_from_tt output everywhere).
        let tt_score = score_from_tt(tt_entry.score, ply, board.halfmove);

        // P2: skip QS TT cutoff near 50mr — a stale bound with a plan behind it
        // is unsafe; see `tt_halfmove_ok`.
        let halfmove_ok = tt_halfmove_ok(tt_score, board.halfmove);
        let qs_is_pv = beta - alpha > 1;
        match tt_entry.flag {
            TT_FLAG_EXACT => {
                if !qs_is_pv && halfmove_ok { return tt_score; }
            }
            TT_FLAG_LOWER => {
                if !qs_is_pv && halfmove_ok && tt_score >= beta { return tt_score; }
            }
            TT_FLAG_UPPER => {
                if !qs_is_pv && halfmove_ok && tt_score <= alpha { return tt_score; }
            }
            _ => {}
        }
    }

    // Check detection. The pin scan is deferred to the two move loops below
    // (evasions, captures): most quiescence nodes leave at stand-pat and never
    // read it.
    let qs_checkers = checkers_for_node(info, board, ply as usize);
    let qs_in_check = qs_checkers != 0;

    // When in check, generate all evasion moves using main MovePicker
    // Full history scoring for quiet evasions
    if qs_in_check {
        let qs_pinned = board.pinned();
        let qs_prev_move = if !board.undo_stack.is_empty() {
            board.undo_stack[board.undo_stack.len() - 1].mv
        } else {
            NO_MOVE
        };
        let qs_ph_idx = if !info.pawn_hist.is_empty() {
            (board.pawn_hash as usize) % info.pawn_hist.len()
        } else {
            0
        };
        let qs_pawn_hist_ref = if !info.pawn_hist.is_empty() {
            Some(&info.pawn_hist[qs_ph_idx] as &[[i16; 64]; 13])
        } else {
            None
        };
        // Evasion history reads use enemy_attacks, symmetric with the
        // beta-cutoff writes. Computed here because QS doesn't otherwise need
        // the bitboard.
        let qs_enemy_attacks = board.attacks_by_color(
            crate::types::flip_color(board.side_to_move)
        );
        // Clamp ply to the moved_piece_stack / moved_to_stack bounds.
        // Qsearch can recurse past MAX_PLY via tactical extensions and evasion
        // chains; without this clamp MovePicker::new_evasion indexes
        // `moved_piece_stack[ply - off]` with ply > MAX_PLY and panics — which
        // has thrown a won game in live play.
        let qs_safe_ply = (ply as usize).min(MAX_PLY - 1);
        let mut evasion_picker = MovePicker::new_evasion(
            tt_move, qs_safe_ply, qs_checkers, qs_pinned, &info.history, &info.cont, qs_prev_move, qs_pawn_hist_ref,
            qs_enemy_attacks,
            &info.moved_piece_stack, &info.moved_to_stack,
        );
        let mut best_score = -INFINITY;
        let mut best_move = NO_MOVE;
        let mut move_count = 0i32;

        loop {
            let mv = evasion_picker.next(board);
            if mv == NO_MOVE { break; }

            // Skip quiet evasions once we have a non-losing score:
            // SF searches quiet evasions only while still losing
            // (it skips non-captures inside its !is_loss guard);
            // Obsidian breaks after one quiet. Capture evasions always searched. The gate is
            // only satisfiable after at least one legal move scored, so
            // checkmate detection (move_count == 0) is unaffected.
            let ev_is_cap = board.is_capture(mv);
            if !ev_is_cap && !is_promotion(mv) && !is_loss(best_score) {
                continue;
            }

            let qs_moved_pt = board.piece_type_at(move_from(mv));
            let qs_captured_pt = board.captured_piece_type(mv);
            let qs_dirty = if let Some(net) = info.nnue_net.as_deref() {
                build_dirty_piece(mv, board.side_to_move, qs_moved_pt, qs_captured_pt, &board.castle_rooks, net)
            } else { DirtyPiece::recompute() };

            // Record on search stack so deeper QS evasion's MovePicker::new_evasion
            // reads correct ply-1/ply-2 continuation-history context. Without
            // this, QS evasion chains read stale moved_piece_stack from the
            // ply at which main search entered QS.
            if qs_safe_ply <= MAX_PLY {
                let qs_mp = board.piece_at(move_from(mv));
                if qs_mp != NO_PIECE {
                    info.moved_piece_stack[qs_safe_ply] = go_piece(qs_mp) as u8;
                    info.moved_to_stack[qs_safe_ply] = move_to(mv);
                }
            }

            if let Some(acc) = &mut info.nnue_acc { acc.push(qs_dirty); }
        if info.threat_stack.active { info.threat_stack.push(crate::types::NO_MOVE, crate::types::NO_PIECE_TYPE); }
            if !board.make_move(mv) {
                if let Some(acc) = &mut info.nnue_acc { acc.pop(); }
        if info.threat_stack.active { info.threat_stack.pop(); }
                continue;
            }
                    if info.threat_stack.active {
                        info.threat_stack.absorb_deltas(board);
                    }
            info.tt.prefetch(board.hash);
            move_count += 1;

            let score = -quiescence_with_depth(board, info, -beta, -alpha, ply + 1, qs_depth + 1);
            board.unmake_move();
            if let Some(acc) = &mut info.nnue_acc { acc.pop(); }
        if info.threat_stack.active { info.threat_stack.pop(); }

            if info.stop.load(Ordering::Relaxed) {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
            }
            if score > alpha {
                alpha = score;
                qs_update_pv(info, qs_pv_node, qs_pv_ply, mv);
                if score >= beta {
                    break;
                }
            }
        }

        // Checkmate detection
        if move_count == 0 {
            return -MATE_SCORE + ply;
        }

        // Store in TT (skip if stopped — partial QS results corrupt TT).
        // Never EXACT: a QS score is an approximation (children are
        // captures-only subtrees), and EXACT entries satisfy unconditional
        // EXACT cutoffs and the stand-pat refinement at full confidence.
        // SF/Obsidian all store only LOWER/UPPER in QS.
        let store_score = score_to_tt(best_score, ply);
        let flag = if best_score >= beta {
            TT_FLAG_LOWER
        } else {
            TT_FLAG_UPPER
        };
        if FEAT_TT_STORE.load(Ordering::Relaxed) && !info.stop.load(Ordering::Relaxed) {
            info.tt.store(board.hash, -1, store_score, flag, best_move, -INFINITY, false);
        }
        return best_score;
    }

    // Stand pat - evaluate the current position (only when not in check)
    // Use TT staticEval when available to avoid recomputing. TT stores
    // halfmove-independent values (see SearchInfo::eval doc), so we apply
    // the scale freshly against `board.halfmove` after reading.
    let raw_stand_pat = if FEAT_TT_STATIC_EVAL.load(Ordering::Relaxed)
        && tt_hit
        && tt_entry.static_eval > -4095
    {
        // Threshold matches pack_data's clamp range. -INFINITY sentinels
        // (from in-check TT stores) get clamped to -4095 and would
        // otherwise pass a wider check.
        info.stats_tt_static_eval_hits += 1;
        tt_entry.static_eval
    } else {
        raw_eval_for_node(info, board, (ply as usize).min(MAX_PLY))
    };
    // Apply correction history to the QS stand-pat, mirroring negamax's
    // static-eval path (halfmove-scale THEN corrected_eval).
    // Every reference engine surveyed (SF, Berserk, Obsidian, PlentyChess,
    // Alexandria) corrects the QS stand-pat. It feeds the returned cutoff
    // score, the best_score floor, AND the delta-prune base, so an
    // uncorrected error compounds. TT still stores the RAW value
    // (raw_stand_pat) — correct-on-read discipline is unchanged.
    let scaled_stand_pat = apply_halfmove_scale(raw_stand_pat, board.halfmove);
    let stand_pat = if FEAT_CORRECTION.load(Ordering::Relaxed) {
        // Clamp to MAX_PLY-1, matching `qs_safe_ply` above. The two clamps used
        // to disagree: `qs_safe_ply` (MAX_PLY-1) is what WRITES
        // moved_piece_stack, while this read was clamped to MAX_PLY and
        // `corrected_eval` indexes [ply-1] — so past the limit the write landed
        // at 159 and the read resolved to 159, making the continuation
        // correction read the move played at THIS node instead of the parent's.
        // Neither clamp is correct past MAX_PLY (the stack cannot represent the
        // true ancestry there), but a stale read beats a self-referential one.
        //
        // Not reachable in 44.4M measured stand-pats (deepest ply 78 of 160,
        // Thor 846ae37), so this is untestable by SPRT — but the clamp's own
        // history records the unclamped version panicking and throwing a won
        // game in live play, so the condition has occurred.
        corrected_eval(info, board, scaled_stand_pat, (ply as usize).min(MAX_PLY - 1))
    } else {
        scaled_stand_pat
    };
    let mut best_score = stand_pat;

    // TT bound refinement of stand-pat (consensus: every top engine does this)
    // Use TT score as a better estimate when the bound direction agrees.
    // Apply the SAME halfmove guard as the direct cutoff path in negamax:
    // without this, an inflated near-50mr TT lower bound replaces
    // stand_pat and triggers the `best_score >= beta` return below —
    // bypassing the gate that exists for exactly this case.
    if tt_has_search_bound(&tt_entry)
        && tt_halfmove_ok(score_from_tt(tt_entry.score, ply, board.halfmove), board.halfmove)
    {
        // 50mr downgrade applies here too. A downgraded mate becomes a
        // TB-band value and is still filtered by !is_decisive below; a
        // downgraded TB score becomes the highest non-decisive value and
        // may refine stand-pat — same as SF, whose eval
        // refinement consumes value_from_tt output.
        let tt_score = score_from_tt(tt_entry.score, ply, board.halfmove);
        if !is_decisive(tt_score)
            && ((tt_entry.flag == TT_FLAG_LOWER && tt_score > best_score)
                || (tt_entry.flag == TT_FLAG_UPPER && tt_score < best_score)
                || tt_entry.flag == TT_FLAG_EXACT)
            {
                best_score = tt_score;
            }
    }

    if best_score >= beta {
        // Cache eval + LOWER bound on the stand-pat fail-high. This is the
        // most common QS exit; returning here without a TT store leaves the
        // raw eval uncached (revisits re-run NNUE) and no bound for a cheap
        // future cutoff. All 6 reference engines store here
        // (SF/Alexandria/Plenty gate on TT-miss).
        // Store on TT miss only, depth -1, LOWER bound, no move, raw eval —
        // stand-pat is a valid lower bound on the QS node value. score_to_tt
        // stores the halfmove-independent value (raw_stand_pat); the score is
        // best_score (== stand_pat on a miss, since TT refinement needs a hit).
        if !tt_hit
            && FEAT_TT_STORE.load(Ordering::Relaxed)
            && !info.stop.load(Ordering::Relaxed)
        {
            info.tt.store(board.hash, -1, score_to_tt(best_score, ply),
                TT_FLAG_LOWER, NO_MOVE, raw_stand_pat, false);
        }
        // QS beta blending, applied regardless of node type — none of the 6
        // reference engines gates this on non-PV.
        if !is_decisive(best_score) {
            return (best_score + beta) / 2;
        }
        return best_score;
    }

    if best_score > alpha {
        alpha = best_score;
    }

    // FEAT_QS_CAPTURES (NO_QS_CAPTURES=1): skip the capture loop entirely, so
    // qsearch returns the raw stand-pat. This ablates QUIESCENCE ITSELF, not
    // "some captures" — the search then evaluates positions in the middle of
    // capture sequences, scores become noise, cutoffs stop working, and the
    // tree GROWS (+27.7% nodes, +17.9% evals at bench 10). Useful only to
    // confirm quiescence is load-bearing; it is NOT a measure of what
    // searching captures costs, and its nodes/evals delta must not be read as
    // a marginal cost. For that, sweep the QS_MAX_CAPTURES tunable instead —
    // which is graded, and is where the 5->3 win came from.
    if !FEAT_QS_CAPTURES.load(Ordering::Relaxed) {
        return best_score;
    }

    let qs_pinned = board.pinned();

    // Use main MovePicker in quiescence mode.
    // This partitions captures into good (SEE>=0) and bad, and uses staged ordering.
    let mut picker = MovePicker::new_quiescence(tt_move, &info.history, &info.cont, qs_checkers, qs_pinned);
    let mut best_move = NO_MOVE;
    let mut qs_move_count = 0i32;
    let qs_max_caps = tp(&QS_MAX_CAPTURES);

    loop {
        let mv = picker.next(board);
        if mv == NO_MOVE { break; }

        // Legality: every other move loop (negamax, QS evasions, probcut)
        // filters illegal moves; this one didn't. A capture by an absolutely
        // pinned piece passes make_move (which only rejects king captures),
        // and the child's refutation — capturing the king — is then blocked
        // by that same guard, so the illegal capture scores as winning.
        // SEE can't catch it (it deliberately ignores pins).
        if !board.is_legal(mv, qs_pinned, qs_checkers) {
            continue;
        }

        // Move-count budget: count only SEARCHED moves. Incrementing before
        // delta/SEE pruning lets pruned moves consume budget, and SPSA then
        // pushes the cap so high the feature is effectively off. Consensus
        // gates: only while best_score isn't a loss (SF's
        // is_loss(futilityBase) / Obsidian's TB_LOSS gate), promotions exempt
        // (SF). `continue`, not `break`, so later promotions still get
        // through — also the SF form.
        if qs_move_count >= qs_max_caps
            && !is_loss(best_score)
            && !is_promotion(mv)
        {
            continue;
        }

        // Delta pruning: skip captures that can't possibly raise alpha
        if !is_promotion(mv) {
            let cap_to = move_to(mv);
            let cap_pt = if move_flags(mv) == FLAG_EN_PASSANT {
                PAWN
            } else {
                board.piece_type_at(cap_to)
            };
            if cap_pt != NO_PIECE_TYPE && (cap_pt as usize) < 6 {
                let delta_val = stand_pat + see_value(cap_pt) * tp(&SEE_MATERIAL_SCALE) / 100 + tp(&QS_DELTA_MARGIN);
                if delta_val <= alpha {
                    // Fail-soft: delta_val is an upper bound on what this
                    // capture could achieve; raise best_score to it so the returned
                    // UPPER bound reflects it (all 5 value-prune references do this).
                    // delta_val <= alpha, so best_score stays <= alpha — no cutoff.
                    best_score = best_score.max(delta_val);
                    continue;
                }
            }
        }

        // Skip bad captures (SEE below threshold)
        // Negative threshold allows slightly losing captures (e.g. BxN);
        // the value is a Coda tunable on our pawn=100 SEE scale.
        if !see_ge(board, mv, tp(&QS_SEE_THRESHOLD)) {
            continue;
        }

        // Build lazy NNUE update
        let qs_moved_pt = board.piece_type_at(move_from(mv));
        let qs_captured_pt = board.captured_piece_type(mv);
        let qs_dirty = if let Some(net) = info.nnue_net.as_deref() {
            build_dirty_piece(mv, board.side_to_move, qs_moved_pt, qs_captured_pt, &board.castle_rooks, net)
        } else { DirtyPiece::recompute() };

        // Record on search stack — same reason as the evasion path above.
        {
            let qs_idx = (ply as usize).min(MAX_PLY - 1);
            let qs_mp = board.piece_at(move_from(mv));
            if qs_mp != NO_PIECE {
                info.moved_piece_stack[qs_idx] = go_piece(qs_mp) as u8;
                info.moved_to_stack[qs_idx] = move_to(mv);
            }
        }

        if let Some(acc) = &mut info.nnue_acc { acc.push(qs_dirty); }
        if info.threat_stack.active { info.threat_stack.push(crate::types::NO_MOVE, crate::types::NO_PIECE_TYPE); }
        if !board.make_move(mv) {
            if let Some(acc) = &mut info.nnue_acc { acc.pop(); }
        if info.threat_stack.active { info.threat_stack.pop(); }
            continue;
        }
        qs_move_count += 1;
        if info.threat_stack.active {
            info.threat_stack.absorb_deltas(board);
        }
        info.tt.prefetch(board.hash);
        let score = -quiescence_with_depth(board, info, -beta, -alpha, ply + 1, qs_depth + 1);
        board.unmake_move();
        if let Some(acc) = &mut info.nnue_acc { acc.pop(); }
        if info.threat_stack.active { info.threat_stack.pop(); }

        if info.stop.load(Ordering::Relaxed) {
            return 0;
        }

        if score > best_score {
            best_score = score;
            best_move = mv;
        }
        if score > alpha {
            alpha = score;
            qs_update_pv(info, qs_pv_node, qs_pv_ply, mv);
            if score >= beta {
                break;
            }
        }
    }

    // Store in TT (skip if stopped — partial QS results corrupt TT).
    // Never EXACT — see the note at the evasion-path store above.
    let store_score = score_to_tt(best_score, ply);
    let flag = if best_score >= beta {
        TT_FLAG_LOWER
    } else {
        TT_FLAG_UPPER
    };
    if FEAT_TT_STORE.load(Ordering::Relaxed) && !info.stop.load(Ordering::Relaxed) {
        // Store the halfmove-INDEPENDENT value so later probes at a
        // different halfmove get a correct scale — see the doc comment
        // in `SearchInfo::eval`.
        info.tt.store(board.hash, -1, store_score, flag, best_move, raw_stand_pat, false);
    }

    // QS beta blending, regardless of node type (see the stand-pat exit).
    if best_score >= beta && !is_decisive(best_score) {
        return (best_score + beta) / 2;
    }

    best_score
}

/// Standard bench position list — 48 positions, imported from Stockfish's
/// `Defaults` array (chess960 + setoption control lines dropped, two endgame
/// FENs padded to 6 fields, SF Pohl knight-saturation test dropped — many
/// nets show wildly elevated tree size on it, which distorts bench aggregates
/// and the OB scale_nps; it lives in BENCH_PATHOLOGY_POSITIONS instead).
/// Used by `coda bench` and `coda eval-bench` so the prune-stats /
/// move-ordering / NPS aggregates have N=48 sample size, matching the field
/// convention (Halogen 49, Stormphrax 50, Alexandria 51, Stockfish 51).
/// The position set is based on Stockfish's benchmark positions (GPLv3, a
/// licence compatible with Coda's), so bench and NPS compare cleanly against
/// Stockfish.
pub const BENCH_POSITIONS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 11",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "rq3rk1/ppp2ppp/1bnpb3/3N2B1/3NP3/7P/PPPQ1PP1/2KR3R w - - 7 14",
    "r1bq1r1k/1pp1n1pp/1p1p4/4p2Q/4Pp2/1BNP4/PPP2PPP/3R1RK1 w - - 2 14",
    "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
    "r1bbk1nr/pp3p1p/2n5/1N4p1/2Np1B2/8/PPP2PPP/2KR1B1R w kq - 0 13",
    "r1bq1rk1/ppp1nppp/4n3/3p3Q/3P4/1BP1B3/PP1N2PP/R4RK1 w - - 1 16",
    "4r1k1/r1q2ppp/ppp2n2/4P3/5Rb1/1N1BQ3/PPP3PP/R5K1 w - - 1 17",
    "2rqkb1r/ppp2p2/2npb1p1/1N1Nn2p/2P1PP2/8/PP2B1PP/R1BQK2R b KQ - 0 11",
    "r1bq1r1k/b1p1npp1/p2p3p/1p6/3PP3/1B2NN2/PP3PPP/R2Q1RK1 w - - 1 16",
    "3r1rk1/p5pp/bpp1pp2/8/q1PP1P2/b3P3/P2NQRPP/1R2B1K1 b - - 6 22",
    "r1q2rk1/2p1bppp/2Pp4/p6b/Q1PNp3/4B3/PP1R1PPP/2K4R w - - 2 18",
    "4k2r/1pb2ppp/1p2p3/1R1p4/3P4/2r1PN2/P4PPP/1R4K1 b - - 3 22",
    "3q2k1/pb3p1p/4pbp1/2r5/PpN2N2/1P2P2P/5PP1/Q2R2K1 b - - 4 26",
    "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/3N4 b - - 0 1",
    "3b4/5kp1/1p1p1p1p/pP1PpP1P/P1P1P3/3KN3/8/8 w - - 0 1",
    "2K5/p7/7P/5pR1/8/5k2/r7/8 w - - 0 1",
    "8/6pk/1p6/8/PP3p1p/5P2/4KP1q/3Q4 w - - 0 1",
    "7k/3p2pp/4q3/8/4Q3/5Kp1/P6b/8 w - - 0 1",
    "8/2p5/8/2kPKp1p/2p4P/2P5/3P4/8 w - - 0 1",
    "8/1p3pp1/7p/5P1P/2k3P1/8/2K2P2/8 w - - 0 1",
    "8/pp2r1k1/2p1p3/3pP2p/1P1P1P1P/P5KR/8/8 w - - 0 1",
    "8/3p4/p1bk3p/Pp6/1Kp1PpPp/2P2P1P/2P5/5B2 b - - 0 1",
    "5k2/7R/4P2p/5K2/p1r2P1p/8/8/8 b - - 0 1",
    "6k1/6p1/P6p/r1N5/5p2/7P/1b3PP1/4R1K1 w - - 0 1",
    "1r3k2/4q3/2Pp3b/3Bp3/2Q2p2/1p1P2P1/1P2KP2/3N4 w - - 0 1",
    "6k1/4pp1p/3p2p1/P1pPb3/R7/1r2P1PP/3B1P2/6K1 w - - 0 1",
    "8/3p3B/5p2/5P2/p7/PP5b/k7/6K1 w - - 0 1",
    "5rk1/q6p/2p3bR/1pPp1rP1/1P1Pp3/P3B1Q1/1K3P2/R7 w - - 93 90",
    "4rrk1/1p1nq3/p7/2p1P1pp/3P2bp/3Q1Bn1/PPPB4/1K2R1NR w - - 40 21",
    "r3k2r/3nnpbp/q2pp1p1/p7/Pp1PPPP1/4BNN1/1P5P/R2Q1RK1 w kq - 0 16",
    "3Qb1k1/1r2ppb1/pN1n2q1/Pp1Pp1Pr/4P2p/4BP2/4B1R1/1R5K b - - 11 40",
    "4k3/3q1r2/1N2r1b1/3ppN2/2nPP3/1B1R2n1/2R1Q3/3K4 w - - 5 1",
    "1r6/1P4bk/3qr1p1/N6p/3pp2P/6R1/3Q1PP1/1R4K1 w - - 1 42",
    "K7/8/8/BNQNQNB1/N5N1/R1Q1q2r/n5n1/bnqnqnbk w - - 0 1",
    "8/8/8/8/5kp1/P7/8/1K1N4 w - - 0 1",
    "8/8/8/5N2/8/p7/8/2NK3k w - - 0 1",
    "8/3k4/8/8/8/4B3/4KB2/2B5 w - - 0 1",
    "8/8/1P6/5pr1/8/4R3/7k/2K5 w - - 0 1",
    "8/2p4P/8/kr6/6R1/8/8/1K6 w - - 0 1",
    "8/8/3P3k/8/1p6/8/1P6/1K3n2 b - - 0 1",
    "8/R7/2q5/8/6k1/8/1P5p/K6R w - - 0 124",
    "6k1/3b3r/1p1p4/p1n2p2/1PPNpP1q/P3Q1p1/1R1RB1P1/5K2 b - - 0 1",
    "r2r1n2/pp2bk2/2p1p2p/3q4/3PN1QP/2P3R1/P4PP1/5RK1 w - - 0 1",
    "8/8/8/8/8/6k1/6p1/6K1 w - - 0 1",
    "7k/7P/6K1/8/3B4/8/8/8 b - - 0 1",
];

/// Pathological positions used to flush out tree-shape blow-ups —
/// positions where a misbehaving net or a broken pruning/extension
/// interaction produces a tree that is orders of magnitude bigger than
/// expected. Run via `coda bench-pathology`. The default node-budget
/// threshold below (5M @ depth 8) flags clear pathology; well-trained
/// prod nets land ~1M.
///
/// Add new positions whenever an investigation surfaces a class of
/// position that drives non-linear search-time blow-up. Prefer
/// well-known stress positions (SF defaults, Pohl, ECM hardest)
/// over engine-specific corner cases.
pub const BENCH_PATHOLOGY_POSITIONS: &[&str] = &[
    // SF Pohl knight-saturation test. 14 minor pieces, 2 kings, no
    // pawns. Eval-driven non-convergence: a large fraction of freshly
    // trained nets show elevated tree size here, some exceeding 100M nodes
    // at depth 8. Not in the main bench list; kept here as a tripwire.
    "k7/2n1n3/1nbNbn2/2NbRBn1/1nbRQR2/2NBRBN1/3N1N2/7K w - - 0 1",
];

/// Run bench: fixed-depth search on standard positions, return total nodes.
pub fn bench(depth: i32, nnue_path: Option<&str>) -> u64 {
    bench_inner(depth, nnue_path, true, None).0
}

/// Bench that also returns the time spent searching, excluding net load and
/// table setup. `coda bench` reports NPS from this, so the figure is search
/// speed and does not move with startup cost (e.g. the SharedWeights publish).
/// With a barrier, every thread loads its net first and they start searching
/// together, so the slowest thread's duration is the aggregate wall-clock.
pub fn bench_timed(depth: i32, nnue_path: Option<&str>, print_stats: bool,
                   start_together: Option<&std::sync::Barrier>) -> (u64, std::time::Duration) {
    bench_inner(depth, nnue_path, print_stats, start_together)
}

/// Run pathology bench: per-position node + wall-clock report. Returns
/// the count of positions exceeding `node_threshold` so callers can
/// fail-fast on regressions.
pub fn bench_pathology(depth: i32, node_threshold: u64, nnue_path: Option<&str>) -> u32 {
    let mut info = SearchInfo::new(16);
    info.silent = true;  // suppress UCI info lines, want only the per-position report
    if let Some(path) = nnue_path {
        if let Err(e) = info.load_nnue(path) {
            // Explicit override failing is fatal — see bench_inner.
            eprintln!("FATAL: failed to load NNUE '{}': {}", path, e);
            std::process::exit(2);
        }
    } else {
        info.auto_discover_nnue();
    }
    let limits = SearchLimits {
        depth,
        fixed_depth: true,
        infinite: true,
        ..SearchLimits::new()
    };
    let mut over = 0u32;
    let mut total_nodes = 0u64;
    let total_start = std::time::Instant::now();
    println!("idx |  nodes        | nps      | time(s) | flag | fen");
    println!("----+---------------+----------+---------+------+----");
    for (i, fen) in BENCH_PATHOLOGY_POSITIONS.iter().enumerate() {
        let mut board = Board::from_fen(fen);
        info.nodes = 0;
        info.last_flushed_nodes.set(0);
        reset_bench_position_state(&mut info);
        let start = std::time::Instant::now();
        let _mv = search(&mut board, &mut info, &limits);
        let elapsed = start.elapsed();
        let nodes = info.nodes;
        let nps = if elapsed.as_secs_f64() > 0.0 {
            (nodes as f64 / elapsed.as_secs_f64()) as u64
        } else { 0 };
        let flag = if nodes > node_threshold { "WARN" } else { "ok  " };
        if nodes > node_threshold { over += 1; }
        total_nodes += nodes;
        println!("{:>3} | {:>13} | {:>8} | {:>7.2} | {} | {}", i, nodes, nps, elapsed.as_secs_f64(), flag, fen);
    }
    println!("\nTotal: {} positions, {} nodes, {:.2}s wall-clock, {} over threshold ({}M nodes @ depth {})",
        BENCH_PATHOLOGY_POSITIONS.len(), total_nodes, total_start.elapsed().as_secs_f64(),
        over, node_threshold / 1_000_000, depth);
    over
}

/// Run bench without printing stats (for multi-threaded bench).
pub fn bench_silent(depth: i32, nnue_path: Option<&str>) -> u64 {
    bench_inner(depth, nnue_path, false, None).0
}

fn bench_inner(depth: i32, nnue_path: Option<&str>, print_stats: bool,
               start_together: Option<&std::sync::Barrier>) -> (u64, std::time::Duration) {
    let positions = BENCH_POSITIONS;

    let mut info = SearchInfo::new(16);
    info.silent = !print_stats;
    if let Some(path) = nnue_path {
        if let Err(e) = info.load_nnue(path) {
            // An EXPLICIT net override that fails must be fatal: silently
            // falling back to the embedded net produces a wrong bench / wrong
            // ordering stats that look plausible. The override is honoured only
            // when it loads; otherwise abort rather than mask the mistake.
            eprintln!("FATAL: failed to load NNUE '{}': {}", path, e);
            std::process::exit(2);
        }
    } else {
        info.auto_discover_nnue();
    }
    let mut total_nodes = 0u64;
    let mut ebf_ln_sum = 0.0f64;
    let mut ebf_count = 0u32;
    let mut total_stats = PruneStats::default();

    let limits = SearchLimits {
        depth,
        fixed_depth: true,
        infinite: true,
        ..SearchLimits::new()
    };

    if let Some(b) = start_together { b.wait(); }
    let search_start = std::time::Instant::now();
    for fen in positions {
        let mut board = Board::from_fen(fen);
        info.nodes = 0;
        info.last_flushed_nodes.set(0);
        info.global_nodes.store(0, Ordering::Relaxed); // P2.8: reset per position — was cumulative, so every info line after #1 printed garbage NPS
        reset_bench_position_state(&mut info);

        let _mv = search(&mut board, &mut info, &limits);
        total_nodes += info.nodes;

        // Accumulate stats across all positions. Generated from the field
        // list of the `prune_stats!` declaration, so a counter added there is
        // aggregated here by construction — the hand-written merge this
        // replaced could silently total a live counter as 0.
        total_stats.merge_from(&info.stats);

        // Accumulate EBF data across all positions
        let max_d = info.completed_depth as usize;
        for d in 5..max_d {
            let prev = info.depth_nodes[d];
            let curr = info.depth_nodes[d + 1];
            if prev > 100 && curr > prev {
                ebf_ln_sum += (curr as f64 / prev as f64).ln();
                ebf_count += 1;
            }
        }
    }

    let search_time = search_start.elapsed();
    if !print_stats { return (total_nodes, search_time); }

    // Print pruning stats (accumulated across all positions)
    let s = &total_stats;
    eprintln!("=== Pruning Stats (cumulative across all bench positions) ===");
    eprintln!("TT probes:      {:>8}  hits: {} ({:.1}%)  cross-gen hits: {} ({:.1}% of hits)",
        s.tt_probes,
        s.tt_hits,
        if s.tt_probes > 0 { s.tt_hits as f64 / s.tt_probes as f64 * 100.0 } else { 0.0 },
        s.tt_cross_gen_hits,
        if s.tt_hits > 0 { s.tt_cross_gen_hits as f64 / s.tt_hits as f64 * 100.0 } else { 0.0 });
    eprintln!("TT cutoffs:     {:>8}  ({:.1}% of nodes)  cross-gen: {} ({:.1}% of cutoffs)",
        s.tt_cutoffs,
        s.tt_cutoffs as f64 / total_nodes as f64 * 100.0,
        s.tt_cross_gen_cutoffs,
        if s.tt_cutoffs > 0 { s.tt_cross_gen_cutoffs as f64 / s.tt_cutoffs as f64 * 100.0 } else { 0.0 });
    eprintln!("TT near-miss:   {:>8}", s.tt_near_miss);
    eprintln!("TT bound decay: {:>8}  ({:.2}% of TT hits)", s.tt_bound_decays,
        if s.tt_hits > 0 { s.tt_bound_decays as f64 / s.tt_hits as f64 * 100.0 } else { 0.0 });
    // Root aspiration failures. These were accumulated but never printed, so
    // nobody had seen that ~75% of windows fail their first search (2026-09-06
    // audit). Games say the narrow window is optimal regardless -- the
    // re-searches are cheap -- but the rate should stay visible.
    eprintln!("Asp fail-low:   {:>8}  fail-high: {}", s.ts_asp_fail_low, s.ts_asp_fail_high);
    eprintln!("LMR fail-high:  {:>8}  ({:.1}% of LMR searches); deepened re-searches: {}",
        s.ts_lmr_failhigh, 100.0 * s.ts_lmr_failhigh as f64 / s.lmr_searches.max(1) as f64, s.ts_lmr_research);
    eprintln!("NMP attempts:   {:>8}  cutoffs: {} ({:.0}%)", s.nmp_attempts, s.nmp_cutoffs,
        if s.nmp_attempts > 0 { s.nmp_cutoffs as f64 / s.nmp_attempts as f64 * 100.0 } else { 0.0 });
    eprintln!("RFP cutoffs:    {:>8}  ({:.1}% of nodes)", s.rfp_cutoffs, s.rfp_cutoffs as f64 / total_nodes as f64 * 100.0);
    eprintln!("Razor attempts: {:>8}  cutoffs: {} ({:.0}%)", s.razor_attempts, s.razor_cutoffs,
              if s.razor_attempts > 0 { s.razor_cutoffs as f64 / s.razor_attempts as f64 * 100.0 } else { 0.0 });
    eprintln!("LMP prunes:     {:>8}", s.lmp_prunes);
    eprintln!("Futility prunes:{:>8}", s.futility_prunes);
    eprintln!("SEE prunes:     {:>8}", s.see_prunes);
    eprintln!("ProbCut cutoffs:{:>8}", s.probcut_cutoffs);
    eprintln!("LMR searches:   {:>8}  ({:.1}% of nodes)", s.lmr_searches, s.lmr_searches as f64 / total_nodes as f64 * 100.0);
    eprintln!("Singular ext:   {:>8}  (single +1 ply)", s.singular_ext);
    eprintln!("Double ext:     {:>8}  (additional +1 on top of singular)", s.double_ext);
    eprintln!("Negative ext:   {:>8}  (-1/-2/-3 fail-high reduce)", s.negative_ext);
    eprintln!("Multi-cut:      {:>8}  (return singular_score; max(singular_beta, beta) if decisive)", s.multicut);
    eprintln!("QS nodes:       {:>8}  ({:.1}% of total)", s.qnodes, s.qnodes as f64 / total_nodes as f64 * 100.0);
    if s.beta_cutoffs > 0 {
        let avg_pos = s.cutoff_movecount_sum as f64 / s.beta_cutoffs as f64;
        let avg_sq = s.cutoff_movecount_sq_sum as f64 / s.beta_cutoffs as f64;
        let first_pct = s.first_move_cutoffs as f64 / s.beta_cutoffs as f64 * 100.0;
        {
            let names = ["tt-move", "noisy", "quiet"];
            for i in 0..3 {
                let c = s.cut_by_source[i].max(1);
                eprintln!("fh1[{}]: {:.1}% of {} cutoffs ({:.1}% of all cuts)",
                    names[i], 100.0 * s.first_cut_by_source[i] as f64 / c as f64,
                    s.cut_by_source[i],
                    100.0 * s.cut_by_source[i] as f64 / s.beta_cutoffs.max(1) as f64);
            }
            if s.cut_by_source[2] > 0 {
                eprintln!("fh1[quiet-RANK]: rank1 {:.1}%, avg quiet-rank {:.2} (of {} quiet cutoffs)",
                    100.0 * s.cut_quiet_rank1 as f64 / s.cut_by_source[2] as f64,
                    s.cut_quiet_rank_sum as f64 / s.cut_by_source[2] as f64,
                    s.cut_by_source[2]);
            }
            for (i, name) in ["no-tt-move", "has-tt-move"].iter().enumerate() {
                let c = s.cut_by_ttpresence[i].max(1);
                eprintln!("fh1[{}]: {:.1}% of {} cutoffs", name,
                    100.0 * s.first_cut_by_ttpresence[i] as f64 / c as f64,
                    s.cut_by_ttpresence[i]);
            }
            let va: u64 = s.rfp_audit_var_attempts.iter().sum();
            if va > 0 {
                let names = ["spread<8cp", "8-24cp", ">=24cp"];
                for i in 0..3 {
                    let a = s.rfp_audit_var_attempts[i].max(1);
                    eprintln!("RFP-FP[{}]: {:.1}% of {} audited",
                        names[i], 100.0 * s.rfp_audit_var_fp[i] as f64 / a as f64,
                        s.rfp_audit_var_attempts[i]);
                }
            }
        }
        eprintln!("Move ordering:  avg cutoff pos {:.2}, avg pos² {:.1}, first-move {:.1}%",
            avg_pos, avg_sq, first_pct);
        {
            let bn: u64 = s.b_probe_nodes.iter().flatten().sum();
            if bn > 0 && s.moves_searched > 0 {
                eprintln!("--- Fail-low nodes by depth/margin/quiets (total moves searched {}) ---", s.moves_searched);
                let dnames = ["d<=4", "d5-8", "d>=9"];
                let mnames = ["m<50", "m50-150", "m150-300", "m>=300"];
                for d in 0..3 {
                    for m in 0..4 {
                        let mut nodes = 0u64; let mut quiets = 0u64; let mut late = 0u64;
                        for q in 0..4 {
                            let i = m * 4 + q;
                            nodes += s.b_probe_nodes[d][i];
                            quiets += s.b_probe_quiets[d][i];
                            late += s.b_probe_late[d][i];
                        }
                        if nodes > 0 {
                            eprintln!("B[{} {}]: {} nodes, {} quiets tried ({:.2}/node), late(>2) {} = {:.2}% of all moves",
                                dnames[d], mnames[m], nodes, quiets,
                                quiets as f64 / nodes as f64, late,
                                100.0 * late as f64 / s.moves_searched as f64);
                        }
                    }
                }
            }
        }
    }
    // Effective branching factor: geometric mean of node ratios between consecutive depths
    // Accumulated across all bench positions for a robust estimate
    if ebf_count > 0 {
        let mean_ebf = (ebf_ln_sum / ebf_count as f64).exp();
        eprintln!("EBF (depth 5+): {:.2} (geometric mean, {} transitions across {} positions)",
            mean_ebf, ebf_count, positions.len());
    }

    // Tree shape fingerprint: per-1K-node rates for easy diffing between branches.
    // A change in any of these rates indicates the tree shape has changed,
    // even if total node count is similar. Prune counts can exceed nodes
    // (multiple prunes per node in the move loop), so per-1K is clearer.
    let kn = total_nodes as f64 / 1000.0;
    eprintln!("--- Tree Shape (per 1K nodes) ---");
    eprintln!("TT probes:      {:>6.1}/Kn  hits: {:.1}/Kn  cross-gen hits: {:.1}/Kn",
        s.tt_probes as f64 / kn,
        s.tt_hits as f64 / kn,
        s.tt_cross_gen_hits as f64 / kn);
    eprintln!("TT cutoffs:     {:>6.1}/Kn  cross-gen: {:.1}/Kn", s.tt_cutoffs as f64 / kn, s.tt_cross_gen_cutoffs as f64 / kn);
    eprintln!("NMP cutoffs:    {:>6.1}/Kn  ({:.0}% of attempts)", s.nmp_cutoffs as f64 / kn,
        if s.nmp_attempts > 0 { s.nmp_cutoffs as f64 / s.nmp_attempts as f64 * 100.0 } else { 0.0 });
    eprintln!("RFP cutoffs:    {:>6.1}/Kn", s.rfp_cutoffs as f64 / kn);
    eprintln!("Razor cutoffs:  {:>6.1}/Kn  ({:.0}% of attempts)", s.razor_cutoffs as f64 / kn,
              if s.razor_attempts > 0 { s.razor_cutoffs as f64 / s.razor_attempts as f64 * 100.0 } else { 0.0 });
    eprintln!("LMP prunes:     {:>6.1}/Kn", s.lmp_prunes as f64 / kn);
    eprintln!("Futility:       {:>6.1}/Kn", s.futility_prunes as f64 / kn);
    eprintln!("SEE prune:      {:>6.1}/Kn", s.see_prunes as f64 / kn);
    eprintln!("LMR searches:   {:>6.1}/Kn", s.lmr_searches as f64 / kn);
    eprintln!("QS nodes:       {:>5.1}%", s.qnodes as f64 / total_nodes as f64 * 100.0);
    eprintln!("First-move cut: {:>5.1}%", if s.beta_cutoffs > 0 { s.first_move_cutoffs as f64 / s.beta_cutoffs as f64 * 100.0 } else { 0.0 });

    eprintln!("Total nodes:    {:>8}", total_nodes);

    // RFP false-positive audit table (only when RFP_AUDIT=1 produced data).
    let audit_total: u64 = s.rfp_audit_attempts.iter().sum();
    if audit_total > 0 {
        let fp_total: u64 = s.rfp_audit_fp.iter().sum();
        eprintln!("--- RFP False-Positive Audit (null-verified, NMP R formula) ---");
        eprintln!("depth | audited  | rejected | FP rate");
        for d in 0..24 {
            let a = s.rfp_audit_attempts[d];
            if a == 0 { continue; }
            let f = s.rfp_audit_fp[d];
            eprintln!("{:>5} | {:>8} | {:>8} | {:>6.2}%", d, a, f, f as f64 * 100.0 / a as f64);
        }
        eprintln!("TOTAL | {:>8} | {:>8} | {:>6.2}%", audit_total, fp_total,
            fp_total as f64 * 100.0 / audit_total as f64);
    }

    // Eval-path decomposition — supports the "evals/node" investigation.
    // Reports how search
    // splits its static-eval calls between full rebuilds, incremental
    // updates, already-computed skips, and TT-cached bypasses.
    if let Some(acc) = info.nnue_acc.as_ref() {
        let full = acc.stats_full_rebuilds;
        let incr = acc.stats_incremental_updates;
        let skip = acc.stats_cached_skips;
        let tt   = info.stats_tt_static_eval_hits;
        let total_evals = full + incr;
        let eval_call_attempts = total_evals + skip + tt;
        eprintln!("--- NNUE Eval Decomposition ---");
        eprintln!("NNUE full rebuilds: {:>10} ({:>5.2}% of evals)", full,
                  if total_evals > 0 { full as f64 * 100.0 / total_evals as f64 } else { 0.0 });
        eprintln!("  by cause:  king-bucket={} ({:>5.2}%)  root={} ({:>5.2}%)  chain-break={} ({:>5.2}%)",
                  acc.stats_rebuild_kind0,
                  if full > 0 { acc.stats_rebuild_kind0 as f64 * 100.0 / full as f64 } else { 0.0 },
                  acc.stats_rebuild_root,
                  if full > 0 { acc.stats_rebuild_root as f64 * 100.0 / full as f64 } else { 0.0 },
                  acc.stats_rebuild_chain,
                  if full > 0 { acc.stats_rebuild_chain as f64 * 100.0 / full as f64 } else { 0.0 });
        eprintln!("NNUE incremental:   {:>10} ({:>5.2}% of evals)", incr,
                  if total_evals > 0 { incr as f64 * 100.0 / total_evals as f64 } else { 0.0 });
        if acc.stats_block_swaps > 0 {
            eprintln!("  of which block swaps: {}", acc.stats_block_swaps);
        }
        eprintln!("TT static-eval hit: {:>10} ({:>5.2}% of call sites)", tt,
                  if eval_call_attempts > 0 { tt as f64 * 100.0 / eval_call_attempts as f64 } else { 0.0 });
        eprintln!("Already-computed:   {:>10}", skip);
        eprintln!("Evals / node:       {:>10.3}", total_evals as f64 / total_nodes as f64);
        eprintln!("Call-sites / node:  {:>10.3}", eval_call_attempts as f64 / total_nodes as f64);
    }

    #[cfg(feature = "profile-materialize")]
    crate::nnue::mat_stats::report();

    #[cfg(feature = "profile-threats")]
    {
        crate::threats::thr_stats::report();
        crate::threats::apply_stats::report();
        crate::threats::refresh_stats::report();
    }

    (total_nodes, search_time)
}

fn reset_bench_position_state(info: &mut SearchInfo) {
    info.clear_persistent_histories();
    info.tt.new_search();
}

/// Test-only NNUE net locator. Since the PeSTO fallback was removed, any test
/// that drives a real `search()` must load a net. Prefers `CODA_TEST_NET`, then
/// the production net named by `net.txt` (what `make net` downloads). Returns
/// `None` when no net is present locally so callers can skip gracefully.
#[cfg(test)]
pub(crate) fn test_net_path() -> Option<String> {
    std::env::var("CODA_TEST_NET").ok()
        .filter(|p| std::path::Path::new(p).exists())
        .or_else(|| {
            let url = std::fs::read_to_string("net.txt").ok()?;
            let name = url.trim().rsplit('/').next()?.trim().to_string();
            (!name.is_empty() && std::path::Path::new(&name).exists()).then_some(name)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `correction_value` blends in i32. That is exact only while the largest
    /// possible weighted sum fits: every entry at CORR_HIST_LIMIT (the cont
    /// source sums two entries) and every weight at the top of its tunable
    /// range, which is the most setoption can store. Also checks the fused
    /// divisor. Fails if a range is widened past what i32 can hold.
    #[test]
    fn corr_blend_fits_i32() {
        let max_of = |name: &str| -> i64 {
            tunable_params().into_iter().find(|t| t.0 == name)
                .unwrap_or_else(|| panic!("tunable {} missing", name)).4 as i64
        };
        let lim = CORR_HIST_LIMIT as i64;
        let worst = lim * max_of("CORR_W_PAWN")
            + 2 * lim * max_of("CORR_W_NP")
            + 2 * lim * max_of("CORR_W_CONT")
            + lim * max_of("CORR_W_TRANS");
        assert!(worst < i32::MAX as i64, "corr blend can overflow i32: {}", worst);
        let div = max_of("CORR_HIST_DIV") * max_of("CORR_HIST_GRAIN_T");
        assert!(div < i32::MAX as i64, "fused corr divisor overflows i32: {}", div);
    }

    // Supply WDL through the real cache, and raw eval through the TT. These
    // tests need neither tablebase files nor an NNUE net. Any unexpected
    // evaluation path still panics rather than silently skipping the test.
    fn tb_bound_test_info(board: &Board, wdl: i32, tt_move: Move) -> SearchInfo {
        let mut info = SearchInfo::new(1);
        info.silent = true;
        info.syzygy = Some(std::sync::Arc::new(
            crate::tb::SyzygyTB::with_test_wdl(board, wdl),
        ));
        info.tt.store(board.hash, 0, -INFINITY, TT_FLAG_UPPER, tt_move, 0, false);
        info
    }

    // Controlled child values isolate the parent's bound/window bookkeeping
    // from move ordering and evaluation. Use full-depth exact TT entries so
    // every searched child answers at once, including checking moves.
    fn seed_tb_test_children(board: &mut Board, info: &SearchInfo, score: i32, ply: i32) {
        for &mv in generate_legal_moves(board).as_slice() {
            assert!(board.make_move(mv));
            info.tt.store(board.hash, ROOT_DEPTH_MAX, score_to_tt(-score, ply + 1),
                          TT_FLAG_EXACT, NO_MOVE, 0, false);
            board.unmake_move();
        }
    }

    #[test]
    fn tb_win_below_alpha_searches_the_faster_mate() {
        crate::init();
        let mut board = Board::from_fen("6kN/8/6QK/8/8/8/8/8 b - - 0 1");
        let capture = make_move(square(6, 7), square(7, 7), FLAG_NONE);
        assert!(board.make_move(capture)); // Kxh8 enters the three-piece table.
        assert_eq!(board.to_fen(), "7k/8/6QK/8/8/8/8/8 w - - 0 2");
        let ply = 1;
        let mate = make_move(square(6, 5), square(6, 6), FLAG_NONE); // Qg7#
        let mut info = tb_bound_test_info(&board, 20000, mate);
        assert_eq!(info.syzygy.as_ref().unwrap().max_pieces(), 3);
        // Midpoint of Coda's TB/mate anchors: the reported review window
        // [28900, 28901], above the TB floor 28799 but below mate 28998.
        let alpha = (TB_WIN + MATE_SCORE) / 2;
        let hash = board.hash;
        let score = negamax(&mut board, &mut info, alpha, alpha + 1, 4, ply, false);
        assert_eq!(info.tb_hits, 1);
        assert!(info.nodes > 1, "a win below alpha is not a fail-low proof");
        assert_eq!(score, MATE_SCORE - ply - 1);
        assert_eq!(board.hash, hash);
        let entry = info.tt.probe(hash);
        assert!(entry.hit);
        assert_eq!(entry.flag, TT_FLAG_LOWER);
        assert_eq!(entry.best_move, mate);
        assert_eq!(score_from_tt(entry.score, ply, board.halfmove), score);
    }

    #[test]
    fn tb_loss_above_beta_searches_the_sooner_mate() {
        crate::init();
        let mut board = Board::from_fen("7k/6Q1/7K/8/8/8/8/8 b - - 0 1");
        let mut info = tb_bound_test_info(&board, -20000, NO_MOVE);
        let ply = 1;
        let beta = -(TB_WIN + MATE_SCORE) / 2;
        let score = negamax(&mut board, &mut info, beta - 1, beta, 4, ply, false);
        assert_eq!(info.tb_hits, 1);
        assert_eq!(score, -MATE_SCORE + ply,
                   "a WDL loss above beta cannot refute being already checkmated");
    }

    #[test]
    fn tb_win_does_not_lower_an_already_stronger_alpha() {
        crate::init();
        let mut board = Board::from_fen("7k/8/8/8/8/8/6QK/8 w - - 0 1");
        let ply = 1;
        let mut info = tb_bound_test_info(&board, 20000, NO_MOVE);
        // All children answer between the TB floor and caller's alpha. They
        // must fail low, not become exact merely because alpha was lowered.
        let child_value = TB_WIN;
        let alpha = child_value + 1;
        seed_tb_test_children(&mut board, &info, child_value, ply);
        let score = negamax(&mut board, &mut info, alpha, alpha + 1, 4, ply, false);
        assert_eq!(info.tb_hits, 1);
        assert_eq!(score, child_value);
        assert_eq!(info.pv_len[ply as usize], 0, "no move beat the incoming alpha");
        let entry = info.tt.probe(board.hash);
        assert!(entry.hit);
        assert_eq!(entry.flag, TT_FLAG_UPPER, "the original window must survive the TB win");
        assert_eq!(score_from_tt(entry.score, ply, board.halfmove), score);
    }

    #[test]
    fn tb_non_cutting_bounds_clamp_the_final_tt_score() {
        crate::init();
        let ply = 1;
        for (stm, wdl, alpha, expected, flag) in [
            ("w", 20000, TB_WIN, TB_WIN - ply, TT_FLAG_UPPER),
            ("b", -20000, -TB_WIN, -TB_WIN + ply, TT_FLAG_LOWER),
        ] {
            let mut board = Board::from_fen(&format!("7k/8/8/8/8/8/6QK/8 {stm} - - 0 1"));
            let mut info = tb_bound_test_info(&board, wdl, NO_MOVE);
            seed_tb_test_children(&mut board, &info, 0, ply);
            let score = negamax(&mut board, &mut info, alpha, alpha + 1, 4, ply, false);
            assert_eq!(info.tb_hits, 1);
            assert!(info.nodes > 1, "the WDL bound alone cannot cut this window");
            assert_eq!(score, expected);
            let entry = info.tt.probe(board.hash);
            assert!(entry.hit);
            assert_eq!(entry.flag, flag);
            assert_eq!(score_from_tt(entry.score, ply, board.halfmove), expected);
        }
    }

    #[test]
    fn tb_decisive_cutoffs_require_the_matching_direction() {
        crate::init();
        let ply = 1;
        for (wdl, alpha, beta, expected) in [
            (20000, TB_WIN - ply - 1, TB_WIN - ply, TB_WIN - ply),
            (-20000, -TB_WIN + ply, -TB_WIN + ply + 1, -TB_WIN + ply),
        ] {
            let mut board = Board::from_fen("7k/8/8/8/8/8/6QK/8 w - - 0 1");
            let mut info = tb_bound_test_info(&board, wdl, NO_MOVE);
            assert_eq!(negamax(&mut board, &mut info, alpha, beta, 4, ply, false), expected);
            assert_eq!(info.tb_hits, 1);
            assert_eq!(info.nodes, 1, "a matching bound should cut immediately");
        }
    }

    #[test]
    fn tb_draw_and_ambiguous_results_remain_exact() {
        crate::init();
        for wdl in [-1, 0, 1] {
            for (alpha, beta) in [(wdl - 2, wdl - 1), (wdl - 1, wdl + 1), (wdl + 1, wdl + 2)] {
                let mut board = Board::from_fen("7k/8/8/8/8/8/6QK/8 w - - 0 1");
                let mut info = tb_bound_test_info(&board, wdl, NO_MOVE);
                assert_eq!(negamax(&mut board, &mut info, alpha, beta, 4, 1, false), wdl);
                assert_eq!(info.tb_hits, 1);
                assert_eq!(info.nodes, 1);
            }
        }
    }

    #[test]
    fn disagreeing_child_does_not_fall_back_to_narrow_cutoff() {
        crate::init();
        let Some(net) = test_net_path() else { return; };
        let mut info = SearchInfo::new(16);
        info.load_nnue(&net).unwrap();
        info.silent = true;
        info.root_depth = 8;
        let mut board = Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let hash = board.hash;
        let mv = make_move(12, 28, FLAG_DOUBLE_PUSH);
        assert!(board.make_move(mv));
        info.tt.store(board.hash, 8, 100, TT_FLAG_EXACT, NO_MOVE, 0, false);
        board.unmake_move();
        info.tt.store(hash, 8, 100, TT_FLAG_LOWER, mv, 0, false);
        assert!(tt_cutoff_child_disagrees(&info, &mut board, mv, 100, 0, 7, 1));
        assert_eq!(board.hash, hash);
        let _ = negamax(&mut board, &mut info, -1, 0, 7, 1, true);
        assert!(info.nodes > 1, "rejected bound must not return via TT narrowing");
        assert_eq!(board.hash, hash);
    }

    /// A `go ponder` search is infinite with no clock, so `soft_limit` stays 0
    /// for its whole duration and the dynamic-TM block — which used to be the
    /// only place the cross-thread best-move-change slots were drained — never
    /// runs. The slots are a ONE-ITERATION window, so the root loop has to
    /// drain them itself; otherwise the first post-ponderhit iteration inherits
    /// every ponder iteration's churn as if it were its own.
    ///
    /// The limits below are that shape (infinite, no clock), and the slots are
    /// pre-loaded as a long ponder would leave them.
    #[test]
    fn root_iterations_drain_the_cross_thread_bmc_window() {
        crate::init();
        let Some(net) = test_net_path() else {
            eprintln!("Skipping root_iterations_drain_the_cross_thread_bmc_window: \
                       no NNUE net found (set CODA_TEST_NET or fetch the net.txt net)");
            return;
        };
        let mut info = SearchInfo::new(16);
        info.load_nnue(&net).unwrap();
        info.silent = true;
        const THREADS: usize = 4;
        const PONDER_ITERS: u32 = 30;
        info.num_threads = THREADS;
        // A 30-iteration ponder on 4 threads with every thread changing its
        // best move every iteration — the worst case a ponder can bank.
        for slot in info.thread_bmc.iter().take(THREADS) {
            slot.store(PONDER_ITERS, Ordering::Relaxed);
        }
        let limits = SearchLimits {
            depth: 6,
            fixed_depth: true,
            infinite: true,
            ..SearchLimits::new()
        };
        assert_eq!(limits.movetime, 0, "the ponder shape has no clock");
        let mut board = Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let _ = search(&mut board, &mut info, &limits);
        assert_eq!(info.soft_limit, 0, "this search must have no soft limit, or it is not the ponder path");
        let left: u32 = info.thread_bmc.iter().take(THREADS)
            .map(|s| s.load(Ordering::Acquire)).sum();
        assert_eq!(left, 0,
                   "root iterations must drain the cross-thread bmc window even with no soft limit; \
                    {} changes were still banked for the first post-ponderhit iteration", left);
    }

    /// The instability factor is normalized by thread count, so "every thread
    /// changed once" is one fixed ceiling at any `Threads` setting — and a
    /// window that banks N iterations of that is N times as far above the idle
    /// rail, with no bound of its own. That is the whole reason the drain has
    /// to happen once per iteration.
    #[test]
    fn bmc_instability_ceiling_is_one_change_per_thread() {
        let idle = bmc_instability_factor(0, 2);
        let ceiling = bmc_instability_factor(2, 2);
        assert!(ceiling > idle, "a churning pool must ask for more time, not less");
        for n in [2usize, 4, 8, 16, 64] {
            assert_eq!(bmc_instability_factor(0, n), idle, "idle rail must not depend on thread count");
            assert!((bmc_instability_factor(n as u32, n) - ceiling).abs() < 1e-9,
                    "one change per thread must be the same ceiling at Threads={}", n);
            // 30 banked iterations of the ceiling window sit 30 increments
            // above the idle rail — unbounded in the window width.
            let banked = bmc_instability_factor(30 * n as u32, n);
            assert!((banked - idle - 30.0 * (ceiling - idle)).abs() < 1e-9,
                    "an undrained window scales linearly past the ceiling at Threads={}", n);
            assert!(banked > 5.0 * ceiling, "30 banked iterations must be far past the per-iteration ceiling");
        }
        // Threads <= 1 has no cross-thread signal: the factor is inert, even
        // though main writes its own slot at every thread count.
        assert_eq!(bmc_instability_factor(30, 1), 1.0);
        assert_eq!(bmc_instability_factor(30, 0), 1.0);
    }

    /// Every `PruneStats` counter must survive the bench merge. The generated
    /// `merge_from` makes omission impossible — a counter exists only by being
    /// in the `prune_stats!` field list, and being in that list is what merges
    /// it — so this guards the per-shape `stat_add` implementations that
    /// generation rests on: fill one set of counters with 1 and another with 2,
    /// merge, and every single counter (not just every field) must read 3.
    #[test]
    fn bench_merge_covers_every_prune_stats_counter() {
        let mut a = PruneStats::filled_for_test(1);
        let b = PruneStats::filled_for_test(2);
        a.merge_from(&b);
        let fields = a.field_sums_for_test();
        assert!(fields.len() > 40, "field list looks truncated: {} fields", fields.len());
        for (name, sum, cells) in fields {
            assert!(cells > 0, "field {} reports no counters", name);
            assert_eq!(sum, 3 * cells as u64,
                       "field {} did not merge every counter ({} over {} counters)", name, sum, cells);
        }
    }

    #[test]
    fn competitive_se_relaxes_only_boundary_fail_highs() {
        assert_eq!(competitive_se_reduction(-3, 20, 20), -2);
        assert_eq!(competitive_se_reduction(-2, 20, 20), -1);
        assert_eq!(competitive_se_reduction(-1, 20, 20), 0);
        assert_eq!(competitive_se_reduction(-3, 21, 20), -3);
    }

    #[test]
    fn root_move_index_distinguishes_promotions() {
        let from = square(0, 6);
        let to = square(0, 7);
        let indices = [
            root_move_index(make_move(from, to, FLAG_PROMOTE_N)),
            root_move_index(make_move(from, to, FLAG_PROMOTE_B)),
            root_move_index(make_move(from, to, FLAG_PROMOTE_R)),
            root_move_index(make_move(from, to, FLAG_PROMOTE_Q)),
            root_move_index(make_move(from, to, FLAG_NONE)),
        ];
        for i in 0..indices.len() {
            for j in i + 1..indices.len() {
                assert_ne!(indices[i], indices[j]);
            }
        }
        assert!(indices.iter().all(|&idx| idx < ROOT_MOVE_TABLE_SIZE));
    }

    #[test]
    fn fixed_depth_smp_selection_keeps_main_candidate() {
        let main_move = make_move(square(4, 1), square(4, 3), FLAG_NONE);
        let helper_move = make_move(square(3, 1), square(3, 3), FLAG_NONE);
        let cands = [
            SmpCandidate {
                mv: main_move,
                score: 0,
                depth: 12,
                sel_depth: 18,
                ponder: NO_MOVE,
                is_main: true,
            },
            SmpCandidate {
                mv: helper_move,
                score: 100,
                depth: 8,
                sel_depth: 14,
                ponder: NO_MOVE,
                is_main: false,
            },
            SmpCandidate {
                mv: helper_move,
                score: 100,
                depth: 8,
                sel_depth: 14,
                ponder: NO_MOVE,
                is_main: false,
            },
        ];

        assert_eq!(select_smp_candidate(&cands, false), Some(0));
        assert_ne!(select_smp_candidate(&cands, true), Some(0));
    }

    /// When every thread is getting mated, pick the line that resists longest.
    #[test]
    fn smp_selection_prefers_longest_mated_line() {
        let c = |mv: Move, score: i32, is_main: bool| SmpCandidate {
            mv, score, depth: 10, sel_depth: 12, ponder: NO_MOVE, is_main,
        };
        let cands = [
            c(make_move(4, 12, FLAG_NONE), -MATE_SCORE + 3, true),
            c(make_move(4, 5, FLAG_NONE), -MATE_SCORE + 9, false),
            c(make_move(4, 3, FLAG_NONE), -MATE_SCORE + 7, false),
        ];
        assert_eq!(select_smp_candidate(&cands, true), Some(1));
    }

    #[test]
    fn helper_refresh_updates_syzygy_probe_depth() {
        let mut main = SearchInfo::new(1);
        let mut helper = create_helper_info(&main);
        main.tb_probe_depth = 19;

        refresh_helper_per_go(&mut helper, &main);

        assert_eq!(helper.tb_probe_depth, 19);
    }

    #[test]
    fn persistent_history_reset_clears_all_history_tables() {
        let mut info = SearchInfo::new(1);
        info.dirty_persistent_histories_for_test();

        info.clear_persistent_histories();

        info.assert_persistent_histories_clear_for_test();
    }

    #[test]
    fn bench_position_reset_starts_each_fen_with_clean_histories() {
        let mut info = SearchInfo::new(1);
        info.dirty_persistent_histories_for_test();
        let gen_before = info.tt.current_generation();

        reset_bench_position_state(&mut info);

        info.assert_persistent_histories_clear_for_test();
        assert_eq!(
            info.tt.current_generation(),
            gen_before.wrapping_add(1),
            "bench reset must start a fresh TT generation per FEN"
        );
    }

    /// 50-move eval scaling helper. Locks in both the formula (linear decay
    /// via `(200 - hm)/200`, so the eval is HALVED — not zeroed — at the
    /// 50-move claim cliff, matching engine consensus) and the sentinel
    /// preservation that downstream search relies on when comparing against
    /// `-INFINITY` and mate scores.
    #[test]
    fn test_apply_halfmove_scale() {
        // Linear decay from full at hm=0 to half at the draw horizon.
        assert_eq!(apply_halfmove_scale(100, 0), 100);
        assert_eq!(apply_halfmove_scale(100, 25), 87);
        assert_eq!(apply_halfmove_scale(100, 50), 75);
        assert_eq!(apply_halfmove_scale(100, 75), 62);
        assert_eq!(apply_halfmove_scale(100, 99), 50);
        assert_eq!(apply_halfmove_scale(100, 100), 50);
        // Sign preserved.
        assert_eq!(apply_halfmove_scale(-400, 50), -300);
        // Saturation past 100 (hm > 100 is normally intercepted as a draw,
        // but `hm` is clamped to 100 so it settles at the half-eval floor
        // and never flips sign).
        assert_eq!(apply_halfmove_scale(100, 150), 50);
        // Zero in → zero out at any hm.
        assert_eq!(apply_halfmove_scale(0, 50), 0);
        // Sentinel scores are not scaled — comparisons against -INFINITY /
        // mate-adjusted scores in the search body rely on this.
        assert_eq!(apply_halfmove_scale(-INFINITY, 50), -INFINITY);
        assert_eq!(apply_halfmove_scale(MATE_SCORE - 5, 99), MATE_SCORE - 5);
        assert_eq!(apply_halfmove_scale(-(MATE_SCORE - 5), 99), -(MATE_SCORE - 5));
    }

    #[test]
    fn rule50_draw_does_not_override_checkmate() {
        crate::init();

        let mut mate = Board::from_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 100 1");
        assert_ne!(mate.checkers(), 0);
        assert_eq!(generate_legal_moves(&mate).len, 0);
        assert!(!is_rule50_draw(&mate));
        let mut info = SearchInfo::new(1);
        assert_eq!(
            quiescence(&mut mate, &mut info, -INFINITY, INFINITY, 1),
            -MATE_SCORE + 1
        );

        let mut checked_with_escape =
            Board::from_fen("7k/6Q1/8/8/8/8/8/K7 b - - 100 1");
        assert_ne!(checked_with_escape.checkers(), 0);
        assert_ne!(generate_legal_moves(&checked_with_escape).len, 0);
        assert!(is_rule50_draw(&checked_with_escape));
        assert_eq!(
            quiescence(&mut checked_with_escape, &mut info, -INFINITY, INFINITY, 1),
            0
        );

        let ordinary = Board::from_fen("7k/8/8/8/8/8/8/K7 w - - 100 1");
        assert_eq!(ordinary.checkers(), 0);
        assert!(is_rule50_draw(&ordinary));
    }

    /// Regression guard against corrhist fortress drift.
    /// Correction history can self-reinforce into a phantom ±0.45 in
    /// low-material locked/fortress positions (opposite-coloured bishops,
    /// blocked pawns) that Stockfish/Obsidian all read as 0 — the
    /// raw NNUE is fine (~0); it is corrhist railing in the low-signal
    /// regime. Training the update against the CORRECTED eval (the residual)
    /// rather than the raw one is what keeps it convergent. These four
    /// positions must stay near 0; a regression blows them back out to ±0.45.
    ///
    /// Needs an NNUE net (the drift is a corrhist-on-NNUE effect), so it skips
    /// gracefully when no net is present — honours `CODA_TEST_NET`, else
    /// `net.nnue`, else a `net-v*.nnue`.
    #[test]
    fn test_corrhist_fortress_no_drift() {

        use crate::board::Board;
        crate::init();

        // Hermetic net selection: use the PRODUCTION net defined by net.txt
        // (the basename of its URL — what `make net` downloads and what the
        // build embeds), or a CODA_TEST_NET override. No random/first-match
        // `.nnue` fallback: prod nets are hash-named (`net-<HASH>.nnue`, no
        // generation prefix), so any filename heuristic would silently pick a
        // stale net and make this a false guard. Skip if the prod net isn't
        // present locally (run `make net`).
        let net_path = match super::test_net_path() {
            Some(p) => p,
            None => { eprintln!("Skipping fortress-drift test: no NNUE net found"); return; }
        };

        let mut info = SearchInfo::new(16);
        info.silent = true;
        if let Err(e) = info.load_nnue(&net_path) {
            eprintln!("Skipping fortress-drift test: net load failed: {}", e);
            return;
        }

        // (FEN, label) — all are dead draws; truth is ~0.
        let fortresses = [
            ("8/b7/7p/1k6/8/1B3K1P/8/8 w - - 2 54",    "blocked h3/h6 OCB (game aIosNgFS mv54)"),
            ("8/8/7p/2b5/6B1/7P/5k2/2K5 w - - 18 62",  "blocked OCB (game aIosNgFS mv62)"),
            ("8/k7/P2K4/8/5p2/P7/1b2B3/8 b - - 26 67", "7-man OCB down a pawn (game PYiXcgdg mv67)"),
            ("8/k2K4/P7/P7/8/8/8/2b2B2 b - - 0 94",    "K+B+2P vs K+B fortress (game PYiXcgdg mv94)"),
        ];
        let limits = SearchLimits {
            depth: 16,
            fixed_depth: true,
            infinite: true,
            ..SearchLimits::new()
        };
        for (fen, label) in fortresses {
            let mut board = Board::from_fen(fen);
            info.clear_correction_history();   // fresh corrhist per position
            info.history.clear();
            info.tt.new_search();
            info.nodes = 0;
            info.last_flushed_nodes.set(0);
            info.global_nodes.store(0, Ordering::Relaxed);
            let _ = search(&mut board, &mut info, &limits);
            let s = info.last_score;
            assert!(s.abs() <= 25,
                "corrhist fortress-drift regression: {} scored {} cp (want ~0, |s|<=25). \
                 Correction history is re-inflating a dead-drawn/locked position — \
                 see docs/corrhist_fortress_drift_2026-07-06.md",
                label, s);
        }
    }

    /// Singular extensions set `info.excluded_move[ply]` during verification
    /// search and MUST clear it after. A leak would silently corrupt the
    /// next search iteration (subsequent SE would skip, or move loops would
    /// skip a random move).
    ///
    /// There must be no early-return path between the set and the clear.
    #[test]
    fn test_excluded_move_cleared_after_search() {

        use crate::board::Board;

        crate::init();
        let net_path = match super::test_net_path() {
            Some(p) => p,
            None => { eprintln!("Skipping excluded-move test: no NNUE net found"); return; }
        };
        let mut info = SearchInfo::new(16);
        info.silent = true;
        if let Err(e) = info.load_nnue(&net_path) {
            eprintln!("Skipping excluded-move test: net load failed: {}", e);
            return;
        }

        let mut board = Board::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");

        let limits = SearchLimits {
            depth: 8, // enough to hit SE at SE_DEPTH threshold
            fixed_depth: true,
            movetime: 0,
            wtime: 0, btime: 0, winc: 0, binc: 0,
            movestogo: 0, nodes: 0, infinite: false,
            movetime_floor: 0,
            min_think_ms: 0,
            abs_clock: 0,
            tm_credit_ms: 0,
        };

        search(&mut board, &mut info, &limits);

        for (i, &mv) in info.excluded_move.iter().enumerate() {
            assert_eq!(
                mv, NO_MOVE,
                "excluded_move[{}] = {} after search — SE verification leaked",
                i, crate::types::move_to_uci(mv)
            );
        }
    }

    /// The ponderhit instant-reply gate consumes `ponder_depth` and
    /// `ponder_stability` as a PAIR: depth feeds the minimum-depth floor and
    /// stability indexes `INSTANT_STAB_PCT`. Both must therefore describe the
    /// SAME completed iteration.
    ///
    /// They used not to: the pair was published before the iteration's
    /// best-move stability was recomputed, so the stability shipped alongside
    /// depth D was the one settled at D-1. The dangerous half is the root
    /// best-move CHANGE: the counter resets to 0 only after the high pre-reset
    /// value has already been published, so a ponderhit arriving right then was
    /// scored against the settled 0.75x threshold instead of the unstable
    /// 1.71x one, and could instant-emit a move that had survived exactly one
    /// iteration.
    #[test]
    fn test_ponder_pair_published_from_same_iteration() {
        use crate::board::Board;

        crate::init();
        let net_path = match super::test_net_path() {
            Some(p) => p,
            None => { eprintln!("Skipping ponder-pair test: no NNUE net found"); return; }
        };
        let mut info = SearchInfo::new(16);
        info.silent = true;
        if let Err(e) = info.load_nnue(&net_path) {
            eprintln!("Skipping ponder-pair test: net load failed: {}", e);
            return;
        }

        // Italian/Two Knights tabiya: the root best move genuinely changes
        // across iterations here, which is the only case the lag can be
        // observed in (a root that never changes keeps the counter monotone).
        let mut board = Board::from_fen(
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4");

        let limits = SearchLimits {
            depth: 10, // >= MIN_PONDER_DEPTH_FOR_INSTANT, so the gate is live
            fixed_depth: true,
            movetime: 0,
            wtime: 0, btime: 0, winc: 0, binc: 0,
            movestogo: 0, nodes: 0, infinite: false,
            movetime_floor: 0,
            min_think_ms: 0,
            abs_clock: 0,
            tm_credit_ms: 0,
        };

        search(&mut board, &mut info, &limits);

        let published_depth = info.ponder_depth.load(Ordering::Acquire) as i32;
        let published_stab = info.ponder_stability.load(Ordering::Relaxed) as i32;

        assert_eq!(
            published_depth, info.completed_depth,
            "ponder_depth = {} but the last completed iteration was depth {} — \
             the instant-reply gate would apply its minimum-depth floor to a \
             depth the search never finished",
            published_depth, info.completed_depth
        );
        assert_eq!(
            published_stab, info.tm_best_stable.max(0),
            "ponder_depth = {} was published with stability {}, but the \
             stability settled at that depth is {} — the pair is consumed \
             together, so a ponderhit here would index INSTANT_STAB_PCT with a \
             previous iteration's stability and could instant-emit a root move \
             that has survived only one iteration",
            published_depth, published_stab, info.tm_best_stable.max(0)
        );
    }

    /// Bound for the two mate-in-one break probes below. Any value comfortably
    /// past the depth at which a mate in one is proved works; it only exists so
    /// the negative control terminates.
    const MATE_PROBE_MAX_DEPTH: i32 = 12;

    /// Shared driver for the mate-in-one early-break tests.
    ///
    /// Both probes run the PONDER shape — `go ponder` sets `limits.infinite`
    /// and nothing ever clears it, before or after the hit — and differ only in
    /// whether a ponderhit has been published. `ponderhit_ms` is the hard
    /// deadline to publish (0 = no hit at all, i.e. plain analysis). It is
    /// stored with Release exactly as the UCI ponderhit handler stores it,
    /// since it is the deadline trio's publish flag.
    ///
    /// Returns the deepest completed iteration, which is the observable: the
    /// break leaves the loop at the mate-proving iteration, so `completed_depth`
    /// distinguishes "fired" from "did not fire" without reference to any
    /// wall clock.
    fn mate_in_one_break_probe(net_path: &str, ponderhit_ms: u64) -> (i32, i32) {
        use crate::board::Board;
        let mut info = SearchInfo::new(16);
        info.silent = true;
        info.load_nnue(net_path).expect("net load");
        // White to move; Ra1-a8 is mate in one. The black king's only flight
        // squares are covered by its own pawns and by the rank the rook seizes.
        let mut board = Board::from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1");
        // A deadline far past anything this probe can take keeps the loop's own
        // ponderhit deadline checks inert, so the ONLY thing that can end the
        // search before MATE_PROBE_MAX_DEPTH is the break under test. Publishing
        // only `hard` (soft/floor stay 0) is the `go ponder movetime` hit shape,
        // which additionally keeps `soft_limit` at 0 — that in turn keeps the
        // older stability-gated mate early-emit out of the picture, so a firing
        // break can only be this one.
        info.ponderhit_time.store(ponderhit_ms, std::sync::atomic::Ordering::Release);
        let limits = SearchLimits {
            depth: MATE_PROBE_MAX_DEPTH,
            infinite: true,
            ..SearchLimits::new()
        };
        let _ = search(&mut board, &mut info, &limits);
        (info.completed_depth, info.last_score)
    }

    /// POSITIVE: the mate-in-one early break must FIRE after a ponderhit.
    ///
    /// The ponder path is the one this break exists for — the observed failure
    /// was the engine spending its whole post-hit budget re-proving a mate in
    /// one it already held. On that path `limits.infinite` stays true and
    /// `info.time_limit` stays zero for the search's whole lifetime, so a gate
    /// phrased around either of them is unreachable precisely where it is
    /// needed. Assert the loop RETURNS at the mate-proving iteration.
    ///
    /// Note for anyone tempted to check this with bench instead: bench builds
    /// `infinite: true` with no ponderhit, so it cannot observe this break in
    /// either direction. An unchanged bench says nothing here.
    #[test]
    fn mate_in_one_break_fires_after_ponderhit() {
        crate::init();
        let net_path = match super::test_net_path() {
            Some(p) => p,
            None => {
                eprintln!("Skipping mate-in-one ponderhit break test: no NNUE net found");
                return;
            }
        };
        // 10 minutes in the search's own start_time frame: unreachable here.
        let (depth, score) = mate_in_one_break_probe(&net_path, 600_000);
        assert!(
            score.abs() >= MATE_IN_MAX_PLY && MATE_SCORE - score.abs() <= 2,
            "probe position must settle on a mate in one, got score {}", score);
        assert!(
            depth < MATE_PROBE_MAX_DEPTH,
            "mate-in-one break did not fire after a ponderhit: ran to depth {} \
             (the loop bound) instead of stopping at the mate-proving iteration. \
             The post-ponderhit arming never sets info.time_limit and `go ponder` \
             leaves limits.infinite set, so the gate must key off a published \
             ponderhit deadline as well.",
            depth);
    }

    /// NEGATIVE CONTROL: no clock, no ponderhit — the break must NOT fire.
    ///
    /// Same position, same loop bound, same `infinite` shape; the only
    /// difference is that no ponderhit deadline was published. Genuine analysis
    /// must keep deepening and reporting past a proved mate, so the search has
    /// to complete every iteration it was asked for.
    #[test]
    fn mate_in_one_break_does_not_fire_without_a_clock() {
        crate::init();
        let net_path = match super::test_net_path() {
            Some(p) => p,
            None => {
                eprintln!("Skipping mate-in-one analysis control: no NNUE net found");
                return;
            }
        };
        let (depth, score) = mate_in_one_break_probe(&net_path, 0);
        assert!(
            score.abs() >= MATE_IN_MAX_PLY && MATE_SCORE - score.abs() <= 2,
            "probe position must settle on a mate in one, got score {}", score);
        assert_eq!(
            depth, MATE_PROBE_MAX_DEPTH,
            "mate-in-one break fired under analysis (no time_limit, no ponderhit): \
             stopped at depth {} instead of completing all {} iterations",
            depth, MATE_PROBE_MAX_DEPTH);
    }

    /// Correction-history update primitive (`update_corr_entry`) must:
    /// (a) move the entry in the direction of `scaled_err`,
    /// (b) respect the bound ±CORR_HIST_LIMIT,
    /// (c) apply proportional gravity (saturates at the bound),
    /// (d) be symmetric for positive vs negative errors (equal magnitude
    ///     updates produce equal magnitude changes from 0).
    /// Test shim: the tables are atomic; the unit tests reason about plain values.
    fn upd_test(e: &mut i32, scaled_err: i32, cap_div_10x: i32) {
        let a = std::sync::atomic::AtomicI16::new(*e as i16);
        update_corr_entry(&a, scaled_err, cap_div_10x);
        *e = a.load(Ordering::Relaxed) as i32;
    }

    #[test]
    fn corr_entry_update_basics() {
        // (d) Symmetry from zero.
        let mut pos = 0i32;
        let mut neg = 0i32;
        upd_test(&mut pos, 20, 4);   // scaled_err=+20 (err 4 × w 5)
        upd_test(&mut neg, -20, 4);  // scaled_err=-20
        assert_eq!(pos, -neg, "symmetric updates from zero: pos={}, neg={}", pos, neg);
        assert!(pos > 0, "positive err must raise entry: got {}", pos);

        // (a) Directional.
        let mut e = 0i32;
        upd_test(&mut e, 6, 4);
        assert!(e > 0, "err > 0, weight > 0 → entry must rise, got {}", e);

        // (b) Bounded at ±CORR_HIST_LIMIT.
        let mut e = 0i32;
        for _ in 0..10000 {
            upd_test(&mut e, 1_000_000, 1); // saturate hard
        }
        assert!(e <= CORR_HIST_LIMIT, "entry must stay ≤ LIMIT, got {}", e);
        assert!(e >= -CORR_HIST_LIMIT, "entry must stay ≥ -LIMIT, got {}", e);

        // (c) Proportional gravity: repeated same-sign updates saturate,
        //     don't grow without bound.
        let mut e = CORR_HIST_LIMIT / 2;
        let before = e;
        upd_test(&mut e, 1, 4);
        let delta = e - before;
        // Small update near saturation should be small.
        assert!(delta.abs() < 4, "near-saturation delta should be tiny, got {}", delta);
    }

    /// Zero err must leave entry unchanged (neither grows nor decays).
    /// If this fails, we're either applying decay-in-error-free case
    /// (bad) or have a sign bug.
    #[test]
    fn corr_entry_zero_err_noop() {
        let mut e = 500i32;
        upd_test(&mut e, 0, 4);
        assert_eq!(e, 500, "zero err must not change entry");

        let mut e = -500i32;
        upd_test(&mut e, 0, 4);
        assert_eq!(e, -500, "zero err must not change negative entry either");
    }

    /// Read/write index symmetry: for every correction-history table,
    /// corrected_eval reads the slot that update_correction_history
    /// writes for the same position.
    ///
    /// Tested two ways:
    /// 1. Direct entry check — after one update, the per-table slots
    ///    indexed by the test position must be non-zero, while a
    ///    reference position's slots remain zero. Independent of
    ///    `CORR_HIST_ERR_MAX_10X` / `CORR_HIST_GRAIN_T` defaults.
    /// 2. corrected_eval drift — after enough updates to escape
    ///    integer-division flooring, corrected_eval(test_pos) must
    ///    rise above raw, while corrected_eval(reference_pos) must
    ///    stay near raw.
    ///
    /// Using a position with distinctive piece layout so hash
    /// collisions with the all-zero-state are unlikely.
    #[test]
    fn corr_read_write_index_symmetry() {
        use crate::board::Board;
        crate::init();

        let mut info = SearchInfo::new(16);
        info.silent = true;

        // Distinctive position vs fresh startpos — different
        // pawn_hash, non_pawn_key.
        let board = Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        let other = Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");

        let raw = 100;
        // Before any update: corrected == raw (all tables zero).
        assert_eq!(corrected_eval(&info, &board, raw, 0), raw,
            "zero tables must give corrected == raw");

        // === Part 1: direct entry check after one update ===
        // NOTE: passing `raw` as the corrected baseline is legitimate HERE only
        // because the tables start zeroed, so corrected == raw at this point.
        // In the search the caller passes the CORRECTED eval — see the doc
        // comment on update_correction_history. Do not copy this call shape as
        // evidence that a raw eval is what the function expects.
        update_correction_history(&mut info, &board, raw + 400, raw, 20, 0);

        let stm = board.side_to_move as usize;
        let pawn_idx = (board.pawn_hash as usize) & (CORR_HIST_SIZE - 1);
        let white_np_idx = (board.non_pawn_key[WHITE as usize] as usize) & (CORR_HIST_SIZE - 1);
        let black_np_idx = (board.non_pawn_key[BLACK as usize] as usize) & (CORR_HIST_SIZE - 1);

        // The slot indexed by the test position's hash must be non-zero
        // in every per-position table. cont_corr is excluded — needs a
        // last-move undo entry, which the test position doesn't have.
        assert!(info.corr.pawn[stm][pawn_idx].load(Ordering::Relaxed) != 0,
            "pawn_corr slot must be written");
        assert!(info.corr.np[stm][WHITE as usize][white_np_idx].load(Ordering::Relaxed) != 0,
            "white np_corr slot must be written");
        assert!(info.corr.np[stm][BLACK as usize][black_np_idx].load(Ordering::Relaxed) != 0,
            "black np_corr slot must be written");

        // Apply repeatedly to escape integer-division flooring at
        // current default grain (CORR_HIST_GRAIN_T=11). Each call
        // bumps each slot by the gravity-clamped bonus; ~30 iterations
        // is enough to push entries near steady-state given the small
        // err clamp (CORR_HIST_ERR_MAX_10X=10, effective 1).
        for _ in 0..50 {
            // `raw` as baseline is valid here only while the tables are zeroed;
            // see the note at the first call site in this module's tests.
            update_correction_history(&mut info, &board, raw + 400, raw, 20, 0);
        }

        // === Part 2: corrected_eval drift ===
        let corrected_after = corrected_eval(&info, &board, raw, 0);
        assert!(
            corrected_after > raw,
            "after sustained positive-err updates, corrected eval must rise: \
             raw={} corrected={}",
            raw, corrected_after
        );

        // Reference position: pawn_hash / non_pawn_key / minor / major
        // are entirely different from the test fen, so any match would
        // be a 1/16384 random collision — extremely unlikely.
        let other_corrected = corrected_eval(&info, &other, raw, 0);
        let drift = (other_corrected - raw).abs();
        assert!(drift < 100,
            "unrelated position should see near-zero drift, got {} (raw {})",
            other_corrected, raw);
    }

    /// Instant-reply gate — DOUBLE-PONDERHIT CASCADE GUARD. If the opponent
    /// instant-replied out of their own ponderhit, our go-ponder→ponderhit
    /// window can be ~1ms. A ponderhit arriving <10ms after `go ponder`
    /// must NEVER instant-emit, REGARDLESS of what the depth / fail-low
    /// flags claim (they could be stale in a degenerate interleaving).
    #[test]
    fn ponder_instant_reply_double_ponderhit_guard() {
        // The structural elapsed floor: no flag combination may pass below
        // MIN_PONDER_ELAPSED_FOR_INSTANT_MS, even with an absurd tiny soft
        // and a maximal (stale) depth claim.
        for elapsed in 0..MIN_PONDER_ELAPSED_FOR_INSTANT_MS {
            assert!(
                !should_instant_reply(elapsed, 0, 100, false, 4),
                "elapsed={}ms < {}ms must never instant-emit (soft=0, depth=100)",
                elapsed, MIN_PONDER_ELAPSED_FOR_INSTANT_MS
            );
            assert!(!should_instant_reply(elapsed, 1, i32::MAX, false, 4));
        }

        // Big-increment scenario: at 60s+10s the intended soft is multiple
        // seconds — a 1ms ponder must lead to a full normal think via the
        // elapsed >= soft condition alone.
        let (soft, _hard, _max, _floor) =
            compute_tm_budgets(60_000, 10_000, 0, 100, 20, true, 0);
        assert!(soft >= 1000,
            "test premise: big-inc soft should be seconds, got {}ms", soft);
        assert!(!should_instant_reply(1, soft, 64, false, 4),
            "1ms ponder with multi-second soft must not instant-emit");

        // Depth floor backstops degenerate tiny-soft cases even past the
        // structural elapsed floor.
        assert!(!should_instant_reply(50, 20, MIN_PONDER_DEPTH_FOR_INSTANT - 1, false, 4),
            "depth below MIN_PONDER_DEPTH_FOR_INSTANT must block instant reply");
        // Fresh-search reset state (depth=0) always blocks.
        assert!(!should_instant_reply(5000, 20, 0, false, 4));
    }

    /// P1 instant-reply gate — fires when the pondered time covers the soft
    /// budget, the ponder search is deep enough, and the root is settled;
    /// a root fail-low revokes it (SF pattern).
    #[test]
    fn ponder_instant_reply_fires_when_budget_covered() {
        // elapsed >= soft, depth >= floor, not failing low → instant.
        assert!(should_instant_reply(5000, 3000, 15, false, 4));
        assert!(should_instant_reply(3000, 3000, MIN_PONDER_DEPTH_FOR_INSTANT, false, 4));
        // Root failing low revokes the instant reply.
        assert!(!should_instant_reply(5000, 3000, 15, true, 4));
        // Budget not yet covered → keep thinking.
        assert!(!should_instant_reply(2249, 3000, 15, false, 4));
    }

    #[test]
    fn test_instant_reply_stability_gate() {
        // Unstable ponder (stab 0) needs 1.71x soft; settled (4+) needs 0.75x.
        // elapsed exactly = soft qualifies only from stability >= 2 (0.90x).
        assert!(!should_instant_reply(3000, 3000, 15, false, 0));
        assert!(!should_instant_reply(3000, 3000, 15, false, 1));
        assert!(should_instant_reply(3000, 3000, 15, false, 2));
        assert!(should_instant_reply(3000, 3000, 15, false, 4));
        // Unstable qualifies once elapsed covers the inflated threshold.
        assert!(should_instant_reply(5130, 3000, 15, false, 0));
        assert!(!should_instant_reply(5129, 3000, 15, false, 0));
        // Stability index clamps at 4.
        assert!(should_instant_reply(2250, 3000, 15, false, 9));
        // Depth floor.
        assert!(!should_instant_reply(5000, 3000, MIN_PONDER_DEPTH_FOR_INSTANT - 1, false, 4));
    }

    /// Behind-on-clock damp: neutral when level, ahead, inside the one-share
    /// dead zone, or with no opponent clock; monotone in the deficit; floored;
    /// and it touches opt only.
    #[test]
    fn behind_on_clock_damp_shape() {
        assert_eq!(behind_on_clock_factor(60_000, 0), 1.0);
        assert_eq!(behind_on_clock_factor(60_000, 60_000), 1.0);
        assert_eq!(behind_on_clock_factor(60_000, 50_000), 1.0);
        // 2% behind is inside the 1/TM_DEFAULT_MTG dead zone.
        assert_eq!(behind_on_clock_factor(58_800, 60_000), 1.0);
        let mild = behind_on_clock_factor(50_000, 60_000);
        let deep = behind_on_clock_factor(40_000, 60_000);
        assert!(mild < 1.0 && deep < mild, "mild={} deep={}", mild, deep);
        let floor = tp(&TM_BEHIND_FLOOR_PCT) as f64 / 100.0;
        assert_eq!(behind_on_clock_factor(1_000, 60_000), floor);

        let (opt_lvl, hard_lvl, max_lvl, _) =
            compute_tm_budgets(30_000, 300, 0, 100, 30, false, 30_000);
        let (opt_bh, hard_bh, max_bh, _) =
            compute_tm_budgets(30_000, 300, 0, 100, 30, false, 60_000);
        assert_eq!(hard_lvl, hard_bh);
        assert_eq!(max_lvl, max_bh);
        assert!(opt_bh < opt_lvl && opt_bh >= (opt_lvl as f64 * floor) as u64 - 1,
            "opt level={} behind={}", opt_lvl, opt_bh);
    }

    /// P3 — the Ponder-on +25% optimum bump: applied to opt only (hard/max/
    /// floor identical), clamped to hard, and OFF by default (no-ponder
    /// behavior bit-identical).
    #[test]
    fn ponder_opt_bump_only_when_ponder_on() {
        for (t, inc, mtg, fm) in [
            (60_000u64, 600u64, 0u32, 20u16),
            (10_000, 100, 0, 8),
            (300_000, 0, 0, 30),   // no-inc sudden death
            (120_000, 2000, 0, 1),
            (60_000, 0, 40, 15),   // movestogo
        ] {
            let (opt_np, hard_np, max_np, floor_np) =
                compute_tm_budgets(t, inc, mtg, 100, fm, false, 0);
            let (opt_p, hard_p, max_p, floor_p) =
                compute_tm_budgets(t, inc, mtg, 100, fm, true, 0);
            assert_eq!(hard_np, hard_p, "hard must be ponder-independent");
            assert_eq!(max_np, max_p, "max must be ponder-independent");
            assert_eq!(floor_np, floor_p, "floor must be ponder-independent");
            // Bump is +25% pre-clamp; opt_np is the same pre-clamp value
            // un-bumped, so the relation holds whether or not hard clamps.
            let expected = (opt_np + opt_np * 25 / 100).min(hard_np).max(1);
            assert_eq!(opt_p, expected,
                "ponder-on opt at t={} inc={} mtg={} fm={}: got {}, want {}",
                t, inc, mtg, fm, opt_p, expected);
            assert!(opt_p >= opt_np);
        }
    }

    /// Play a game where every move spends exactly its opt budget (factor
    /// product 1.0, no ponder, a fixed per-move latency). Returns our clock in
    /// ms after each move.
    fn simulate_clock(base_ms: u64, inc_ms: u64, moves: u16, latency_ms: u64) -> Vec<u64> {
        let mut clock = base_ms;
        let mut out = Vec::new();
        for fm in 1..=moves {
            let (opt, _, _, _) = compute_tm_budgets(clock, inc_ms, 0, 100, fm, false, 0);
            clock = clock.saturating_sub(opt + latency_ms) + inc_ms;
            out.push(clock);
        }
        out
    }

    /// Without increment, a 200-move 1+0 game (the longest in Coda's lichess
    /// history) with 15 ms of latency on every move must not flag.
    #[test]
    fn no_increment_long_game_never_flags() {
        let clk = simulate_clock(60_000, 0, 200, 15);
        assert!(clk.iter().all(|&c| c > 0), "1+0 clock ran out: last {:?}", &clk[200..]);
    }


    /// A quiet, clearly-not-forced middlegame with many legal moves and no
    /// mate in sight — the ponder-arming tests need the ordinary ID-loop
    /// path, not the single-legal-move shortcut (which zeroes the budget) or
    /// the mate early-emit (which zeroes the floor).
    const PONDER_ARMING_FEN: &str =
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 1";

    /// DEFECT B regression — the post-ponderhit path must classify the clock
    /// from the clocks the GUI actually supplied.
    ///
    /// `go ponder` carries the real wtime/btime/winc/binc; uci.rs only forces
    /// `infinite` on the copy it hands the search. The infinite branch used to
    /// write none of the classification trio, so at a genuinely no-increment
    /// TC `tm_no_inc` stayed false for the whole post-ponderhit search. That
    /// sent the post-hit multiplier ceiling down the inc-cover branch with an
    /// increment of zero — the discriminator for SMALL increments applied to
    /// the absence of one — and it disarmed the no-inc skip on the
    /// forced-move detector, which is the gate the interlock relies on now
    /// that the arming floor no longer suppresses that detector by accident.
    ///
    /// No NNUE net is required (PeSTO fallback), so this test cannot skip.
    #[test]
    fn ponder_search_classifies_the_supplied_clock() {
        use crate::board::Board;
        crate::init();

        let net_path = match super::test_net_path() {
            Some(p) => p,
            None => { eprintln!("Skipping ponder no-inc classification test: no NNUE net found"); return; }
        };
        let run = |wtime: u64, winc: u64, movestogo: u32| -> SearchInfo {
            let mut info = SearchInfo::new(16);
            info.silent = true;
            info.load_nnue(&net_path).expect("net load must succeed");
            // Dirty the trio the way a previous real `go` at an increment TC
            // would leave it — the defect was invisible without this, because
            // "never written" and "written false" look identical on a fresh
            // SearchInfo.
            info.tm_no_inc = false;
            info.tm_our_inc = 12_345;
            info.tm_time_left = 67_890;
            let limits = SearchLimits {
                depth: 4,
                fixed_depth: true,
                infinite: true, // uci.rs forces this for `go ponder`
                wtime,
                btime: wtime,
                winc,
                binc: winc,
                movestogo,
                ..SearchLimits::new()
            };
            let mut board = Board::from_fen(PONDER_ARMING_FEN);
            let _ = search(&mut board, &mut info, &limits);
            info
        };

        // 180+0 sudden death: the configuration the forced-move detector's
        // no-inc skip exists for.
        let no_inc = run(180_000, 0, 0);
        assert!(no_inc.tm_no_inc,
            "`go ponder` at a no-increment TC must classify as no-inc; \
             tm_no_inc=false here leaves the post-hit multiplier on the \
             inc-cover branch and disarms the forced-move detector's no-inc skip");
        assert_eq!(no_inc.tm_our_inc, 0,
            "stale increment from a previous search must not survive `go ponder`");
        assert_eq!(no_inc.tm_time_left,
                   180_000u64.saturating_sub(no_inc.move_overhead).max(1),
            "time_left must come from the supplied clock, not the previous search");

        // 60+1: an increment TC must NOT be classified no-inc.
        let with_inc = run(60_000, 1_000, 0);
        assert!(!with_inc.tm_no_inc, "an increment TC must not classify as no-inc");
        assert_eq!(with_inc.tm_our_inc, 1_000);

        // movestogo pacing is its own regime — the `our_time > 0` branch
        // excludes it from no-inc, and this branch must agree.
        let mtg = run(60_000, 0, 40);
        assert!(!mtg.tm_no_inc,
            "movestogo must not classify as no-inc — the two branches share the predicate");

        // `go infinite` analysis supplies no clock: nothing to classify, and
        // nothing may be invented.
        let analysis = run(0, 0, 0);
        assert!(!analysis.tm_no_inc);
        assert_eq!(analysis.tm_our_inc, 0);
        assert_eq!(analysis.tm_time_left, 0);
    }

    /// Surprise check: predicted reply -> no surprise; a different reply from
    /// the predicted-from position -> surprise; an unrelated root -> never.
    /// A played search publishes its pv[1] as the next prediction.
    #[test]
    fn reply_surprise_detection() {
        use crate::board::Board;
        use crate::uci::parse_uci_move;
        crate::init();
        let mut info = SearchInfo::new(1);
        let mut root = Board::startpos();
        let ours = parse_uci_move(&root, "e2e4").unwrap();
        let mut after = root.clone();
        assert!(after.make_move(ours));
        let predicted = parse_uci_move(&after, "e7e5").unwrap();
        info.pv_table[0][0] = ours;
        info.pv_table[0][1] = predicted;
        info.pv_len[0] = 2;
        publish_reply_prediction(&root, &mut info, ours);
        assert_eq!(info.tm_predicted_from, after.hash);
        assert_eq!(info.tm_predicted_reply, predicted);

        let mut hit = after.clone();
        assert!(hit.make_move(predicted));
        assert!(!reply_was_surprise(&hit, &info));
        let mut miss = after.clone();
        assert!(miss.make_move(parse_uci_move(&after, "c7c5").unwrap()));
        assert!(reply_was_surprise(&miss, &info));
        // Unrelated root (one ply, different position) never matches.
        assert!(root.make_move(parse_uci_move(&root, "d2d4").unwrap()));
        assert!(!reply_was_surprise(&root, &info));
        assert!(!reply_was_surprise(&Board::startpos(), &info));

        // A played move without pv[1] clears any older prediction.
        info.pv_len[0] = 1;
        publish_reply_prediction(&Board::startpos(), &mut info, ours);
        assert_eq!(info.tm_predicted_reply, NO_MOVE);
        assert!(!reply_was_surprise(&miss, &info));
    }

    /// DEFECT A regression — on the armed post-ponderhit path `soft_floor`
    /// must be the small anti-stockpile floor, NOT the whole post-hit slice.
    ///
    /// The ponderhit handler publishes the soft deadline as
    /// `elapsed + slice`, so arming `soft_floor` from the same field made
    /// `soft_floor == soft_limit` for every ponder length. Any ID-loop break
    /// below 1.0x soft (a settled position: the stability factor is below 1
    /// from two stable iterations on) then landed in the end-of-search
    /// stockpile sleep instead of another iteration — identical clock spent,
    /// strictly less search.
    ///
    /// No NNUE net is required (PeSTO fallback), so this test cannot skip.
    #[test]
    fn ponderhit_arming_floor_is_the_stockpile_floor_not_the_slice() {
        use crate::board::Board;
        crate::init();

        // Reconstruct the handler's own arithmetic. 60+1 keeps this test off
        // the no-inc leg, so a failure here is unambiguously the floor.
        let our_time = 60_000u64;
        let our_inc = 1_000u64;
        let overhead = 100u64;
        let (soft, hard, _max, stockpile) =
            compute_tm_budgets(our_time, our_inc, 0, overhead, 20, true, 0);
        // A short ponder, charged in full: the slice is nearly the whole soft.
        let elapsed = 200u64;
        let slice = soft.saturating_sub(elapsed)
            .max(MIN_POST_PONDERHIT_MS)
            .min(hard.max(10));
        assert!(slice > stockpile * 3,
            "test premise: the post-hit slice ({}ms) must dominate the \
             anti-stockpile floor ({}ms), else the defect is unobservable",
            slice, stockpile);

        let net_path = match super::test_net_path() {
            Some(p) => p,
            None => { eprintln!("Skipping ponderhit arming-floor test: no NNUE net found"); return; }
        };
        let mut info = SearchInfo::new(16);
        info.silent = true;
        info.load_nnue(&net_path).expect("net load must succeed");
        info.move_overhead = overhead;
        // Publish the deadline group exactly as the UCI thread does: every
        // Relaxed store first, the hard deadline (the publish flag) Release
        // last.
        info.ponderhit_floor.store(slice, Ordering::Relaxed);
        info.ponderhit_stockpile.store(stockpile, Ordering::Relaxed);
        info.ponderhit_soft.store(elapsed + slice, Ordering::Relaxed);
        info.ponderhit_isoft.store(soft, Ordering::Relaxed);
        info.ponderhit_abs.store(elapsed + our_time, Ordering::Relaxed);
        info.ponderhit_time.store(elapsed + hard, Ordering::Release);

        let limits = SearchLimits {
            depth: 6,
            fixed_depth: true,
            infinite: true, // uci.rs forces this for `go ponder`
            wtime: our_time,
            btime: our_time,
            winc: our_inc,
            binc: our_inc,
            ..SearchLimits::new()
        };
        let mut board = Board::from_fen(PONDER_ARMING_FEN);
        let _ = search(&mut board, &mut info, &limits);

        assert!(info.soft_limit > 0,
            "test premise: the post-ponderhit arming block must have run");
        // The load-bearing relation. `floor_dominates` is
        // `soft_floor * 3 >= soft_limit`; publishing the slice as the floor
        // made it unconditionally true post-ponderhit, because the soft
        // deadline IS elapsed + slice. (This test's `elapsed` is simulated, so
        // the two land a few ms apart rather than exactly equal — the
        // domination test is the faithful one, and `assert_ne!` below pins the
        // literal identity the live path produces.)
        assert!(info.soft_floor * 3 < info.soft_limit,
            "soft_floor must not dominate the post-hit budget — that is the \
             two-meanings defect (floor {}ms, limit {}ms)",
            info.soft_floor, info.soft_limit);
        assert_ne!(info.soft_floor, info.soft_limit,
            "soft_floor must not BE the post-hit budget (floor {}ms, limit {}ms)",
            info.soft_floor, info.soft_limit);
        assert_eq!(info.soft_floor, stockpile,
            "the armed floor must be compute_tm_budgets' anti-stockpile floor \
             ({}ms), got {}ms", stockpile, info.soft_floor);
        // The post-hit slice meaning must be preserved for should_stop.
        assert_eq!(info.ponderhit_floor.load(Ordering::Relaxed), slice,
            "ponderhit_floor must keep carrying the post-hit slice length");
    }

    /// Regression guard for the PV-print legality check. The pv_table can carry
    /// a STALE sibling-line move — e.g. a king move from a square the king
    /// occupied in a different branch. Printing it verbatim emits an "Illegal
    /// PV move" warning from the match runner, which is a latent forfeit class.
    /// The guard stops the printed PV at the first move that fails
    /// is_pseudo_legal + is_legal
    /// on the running pv_board. This test asserts that exact predicate: a move
    /// legal in a sibling position is rejected against the current one.
    #[test]
    fn pv_print_rejects_stale_sibling_move() {
        use crate::board::Board;
        crate::init();

        // Two positions reachable in the same search tree. In `sib` the white
        // king is on g2 and Kf3 (g2f3) is legal. In `cur` the king has moved
        // to h2 — g2f3 is now illegal (no piece on g2). A stale pv_table entry
        // from the `sib` branch would be `g2f3`.
        let sib = Board::from_fen("1R6/8/8/6pN/6P1/2k4p/3b2K1/5b2 w - - 0 1");
        let cur = Board::from_fen("1R6/8/8/6pN/6P1/2k4p/3b3K/5b2 w - - 0 1");

        // The stale move, encoded raw from/to (g2 -> f3), as it would sit in
        // pv_table after the sibling line wrote it.
        // g2 = file 6, rank 1; f3 = file 5, rank 2 (0-indexed).
        let g2 = crate::types::square(6, 1);
        let f3 = crate::types::square(5, 2);
        let stale = crate::types::make_move(g2, f3, 0);

        // In the sibling position it IS legal (sanity: the scenario is real).
        assert!(
            crate::movepicker::is_pseudo_legal(&sib, stale)
                && sib.is_legal(stale, sib.pinned(), sib.checkers()),
            "Kg2-f3 must be legal in the sibling position (king on g2)"
        );

        // In the current position the guard MUST reject it — this is exactly
        // the predicate the PV-print loop uses before make_move/print.
        let guard_passes = crate::movepicker::is_pseudo_legal(&cur, stale)
            && cur.is_legal(stale, cur.pinned(), cur.checkers());
        assert!(
            !guard_passes,
            "stale g2f3 must be rejected when the king is on h2 (no piece on g2)"
        );
    }

    /// Build a post-ponderhit frame (deadline group published, in the
    /// start_time frame) for the FL-EXT v3 suspension tests below.
    /// `soft`/`hard`/`abs` are absolute ms since start_time; the post-hit
    /// slice is `ponderhit_floor` floored at MIN_POST_PONDERHIT_MS.
    fn post_ponderhit_info(soft: u64, hard: u64, abs: u64, isoft: u64) -> SearchInfo {
        let mut info = SearchInfo::new(1);
        // The FL-EXT bookkeeping is main-thread-only (helpers are silent),
        // so the test has to present itself as the main thread.
        info.silent = false;
        info.ponderhit_soft.store(soft, Ordering::Relaxed);
        info.ponderhit_isoft.store(isoft, Ordering::Relaxed);
        info.ponderhit_floor.store(MIN_POST_PONDERHIT_MS, Ordering::Relaxed);
        info.ponderhit_abs.store(abs, Ordering::Relaxed);
        // A1 publish order: hard (the publish flag) last, with Release.
        info.ponderhit_time.store(hard, Ordering::Release);
        info
    }

    /// Virtual clock: rewind start_time so `should_stop` sees exactly
    /// `elapsed_ms`. `nodes` is 0, which satisfies its 4096-node gate.
    fn set_virtual_elapsed(info: &mut SearchInfo, elapsed_ms: u64) {
        info.start_time = Instant::now() - std::time::Duration::from_millis(elapsed_ms);
    }

    /// FL-EXT v3 decoupling regression.
    ///
    /// `ph_fl_active` is a SAFETY flag — while a root fail-low is unresolved
    /// it suspends the mid-iteration soft band in `should_stop` so the shared
    /// soft stopper cannot cut the root re-search while the root conclusion is
    /// collapsing (hard and absolute deadlines still bind).
    /// `ph_fl_extensions` is a BUDGET, capped at PH_FL_MAX_EXTENSIONS, for
    /// deadline INFLATION.
    ///
    /// They used to share one gate, so a spent budget silently revoked the
    /// safety for the rest of the search — while `root_fail_low`, the UCI-side
    /// half of the same veto, stayed set unconditionally. The two vetoes then
    /// disagreed: the soft stopper cut the re-search and the engine emitted the
    /// pre-collapse move with hard and absolute budget unspent.
    #[test]
    fn ph_fl_suspension_survives_exhausted_extension_budget() {
        let (soft, hard, abs) = (200u64, 800u64, 5_000u64);
        let slice = MIN_POST_PONDERHIT_MS;
        // isoft large enough that the extension WOULD raise soft if the
        // budget allowed it — so this test fails for the right reason.
        let mut info = post_ponderhit_info(soft, hard, abs, 1_000);
        info.root_depth = PH_FL_MIN_DEPTH;
        info.ph_fl_extensions = PH_FL_MAX_EXTENSIONS; // budget exhausted
        assert!(!info.ph_fl_active.load(Ordering::Relaxed));

        info.ph_fl_on_root_fail_low();

        // SAFETY: armed, independent of the spent budget.
        assert!(
            info.ph_fl_active.load(Ordering::Relaxed),
            "a deep post-hit root fail-low must suspend the soft band even \
             with the extension budget exhausted"
        );
        // BUDGET: still capped — no deadline moved.
        assert_eq!(info.ph_fl_extensions, PH_FL_MAX_EXTENSIONS,
            "the extension counter must stay at its cap");
        assert_eq!(info.ponderhit_soft.load(Ordering::Relaxed), soft,
            "an exhausted budget must not inflate the soft deadline");
        assert_eq!(info.ponderhit_time.load(Ordering::Relaxed), hard,
            "an exhausted budget must not inflate the hard deadline");

        // The suspension must actually reach should_stop: past soft + slice,
        // the mid-iteration band does not fire while the fail-low is live.
        set_virtual_elapsed(&mut info, soft + slice + 10);
        assert!(!info.should_stop(),
            "soft band must stay suspended while the root fail-low is unresolved");

        // ... but the hard deadline still binds (grace is 0 past hard).
        set_virtual_elapsed(&mut info, hard + 10);
        assert!(info.should_stop(), "hard deadline must still bind under suspension");
    }

    /// Premise guard for the test above: with the suspension NOT armed, the
    /// soft band is exactly what cuts the re-search at `soft + slice`. That
    /// is the consequence the fix prevents, and it pins that the suspension
    /// is the only thing standing between the two outcomes.
    #[test]
    fn ph_fl_soft_band_cuts_the_research_without_the_suspension() {
        let (soft, hard, abs) = (200u64, 800u64, 5_000u64);
        let slice = MIN_POST_PONDERHIT_MS;
        let mut info = post_ponderhit_info(soft, hard, abs, 1_000);
        // Suspension deliberately NOT armed.
        set_virtual_elapsed(&mut info, soft + slice + 10);
        assert!(info.should_stop(),
            "test premise: past soft + slice the band cuts when unsuspended");
    }

    /// The depth floor is an EXTENSION-budget rule (shallow aspiration misses
    /// are routine noise and must not burn the inflation budget); it is not a
    /// safety rule. A shallow post-hit fail-low gets the suspension but no
    /// deadline inflation — matching `root_fail_low`, which is ungated by
    /// depth, so the UCI-side and search-side vetoes agree at every depth.
    #[test]
    fn ph_fl_shallow_fail_low_suspends_but_does_not_extend() {
        let (soft, hard, abs) = (200u64, 800u64, 5_000u64);
        let mut info = post_ponderhit_info(soft, hard, abs, 1_000);
        info.root_depth = PH_FL_MIN_DEPTH - 1; // below the extension floor
        assert_eq!(info.ph_fl_extensions, 0, "budget is untouched");

        info.ph_fl_on_root_fail_low();

        assert!(info.ph_fl_active.load(Ordering::Relaxed),
            "a shallow post-hit root fail-low must still suspend the soft band");
        assert_eq!(info.ph_fl_extensions, 0,
            "a shallow fail-low must not consume the extension budget");
        assert_eq!(info.ponderhit_soft.load(Ordering::Relaxed), soft,
            "a shallow fail-low must not inflate the soft deadline");
        assert_eq!(info.ponderhit_time.load(Ordering::Relaxed), hard,
            "a shallow fail-low must not inflate the hard deadline");
    }

    /// The extension itself is unchanged by the decoupling: a deep fail-low
    /// with budget left still inflates soft to intended_soft x (1 + 0.34 n),
    /// raises hard to soft + slice, and spends one unit of budget; and the
    /// absolute forfeit wall clamps both.
    #[test]
    fn ph_fl_extension_still_inflates_and_still_caps() {
        let (soft, hard, isoft) = (200u64, 300u64, 1_000u64);
        let slice = MIN_POST_PONDERHIT_MS;
        let mut info = post_ponderhit_info(soft, hard, 0, isoft);
        info.root_depth = PH_FL_MIN_DEPTH;

        info.ph_fl_on_root_fail_low();
        assert_eq!(info.ph_fl_extensions, 1);
        let want1 = isoft * (100 + PH_FL_HARD_EXT_PCT) / 100;
        assert_eq!(info.ponderhit_soft.load(Ordering::Relaxed), want1);
        assert_eq!(info.ponderhit_time.load(Ordering::Relaxed), want1 + slice);

        // Second event: n = 2.
        info.ph_fl_on_root_fail_low();
        assert_eq!(info.ph_fl_extensions, PH_FL_MAX_EXTENSIONS);
        let want2 = isoft * (100 + PH_FL_HARD_EXT_PCT * 2) / 100;
        assert_eq!(info.ponderhit_soft.load(Ordering::Relaxed), want2);

        // Third and later events: budget spent, deadlines frozen.
        for _ in 0..3 {
            info.ph_fl_on_root_fail_low();
        }
        assert_eq!(info.ph_fl_extensions, PH_FL_MAX_EXTENSIONS,
            "a storm of fail-lows must not compound the deadline");
        assert_eq!(info.ponderhit_soft.load(Ordering::Relaxed), want2);

        // The absolute forfeit wall clamps the inflation.
        let abs = want1 - 1;
        let mut capped = post_ponderhit_info(soft, hard, abs, isoft);
        capped.root_depth = PH_FL_MIN_DEPTH;
        capped.ph_fl_on_root_fail_low();
        assert_eq!(capped.ponderhit_soft.load(Ordering::Relaxed), abs);
        assert_eq!(capped.ponderhit_time.load(Ordering::Relaxed), abs);
    }

    #[test]
    fn tt_has_search_bound_rejects_eval_only_stubs() {
        let tt = TT::new(1);
        let h = 0x1234_5678_9ABC_DEF0u64;
        // Eval-only stub (depth -2, sentinel score -INFINITY, UPPER)
        tt.store(h, -2, -INFINITY, TT_FLAG_UPPER, NO_MOVE, 42, false);
        let stub = tt.probe(h);
        assert!(stub.hit);
        assert_eq!(stub.depth, -2);
        assert!(!tt_has_search_bound(&stub), "eval-only stub must not count as a search bound");

        // QS bound (depth -1) and main bound (depth 1) must be accepted.
        let h_qs = h ^ 1;
        tt.store(h_qs, -1, 50, TT_FLAG_LOWER, NO_MOVE, 42, false);
        assert!(tt_has_search_bound(&tt.probe(h_qs)));

        let h_main = h ^ 2;
        tt.store(h_main, 1, 50, TT_FLAG_EXACT, NO_MOVE, 42, true);
        assert!(tt_has_search_bound(&tt.probe(h_main)));

        // Miss is rejected.
        assert!(!tt_has_search_bound(&TTEntry::miss()));
    }
}
