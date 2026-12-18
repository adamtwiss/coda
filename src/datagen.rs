//! Data generation for NNUE training.
//!
//! Modes:
//!   selfplay  — play games against itself, record positions + search scores
//!   material  — remove pieces from positions, deep-search each variant
//!
//! Output: Stockfish BINP binpack format via sfbinpack crate.
//! Multi-threaded: each worker plays games independently, sends entries
//! to writer thread via channel.

use crate::board::Board;
use crate::search::{self, SearchInfo, SearchLimits};
use crate::types::*;
use crate::movegen::generate_legal_moves;

use sfbinpack::chess::position::Position as SfPosition;
use sfbinpack::chess::r#move::{Move as SfMove, MoveType as SfMoveType};
use sfbinpack::chess::coords::Square as SfSquare;
use sfbinpack::chess::piece::Piece as SfPiece;
use sfbinpack::chess::color::Color as SfColor;
use sfbinpack::chess::piecetype::PieceType as SfPieceType;
use sfbinpack::TrainingDataEntry;
use sfbinpack::CompressedTrainingDataEntryWriter;

use std::io::BufWriter;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub struct DatagenConfig {
    pub nnue_path: String,
    pub output_path: String,
    pub mode: DatagenMode,
    pub depth: i32,
    pub num_games: usize,
    pub threads: usize,
    pub hash_mb: usize,
}

pub enum DatagenMode {
    SelfPlay { blunder_rate: f64, force_capture_rate: f64 },
    Material { source_epd: String },
}

/// Convert Coda board + move + score to sfbinpack entry (standalone, no chaining).
/// Used by material_worker where positions aren't sequential.
fn to_sf_entry(board: &Board, mv: Move, score: i16, result: i16, ply: u16) -> Option<TrainingDataEntry> {
    let pos = SfPosition::from_fen(&board.to_fen()).ok()?;
    let sf_move = make_sf_move(&pos, mv, board)?;
    Some(TrainingDataEntry { pos, mv: sf_move, score, ply, result })
}

/// Import a TSV of (fen, score) rows into an sfbinpack binpack for fine-tuning.
/// `score` is STM-POV cp (the SF deep eval = the corrective target). The WDL
/// `result` is DERIVED FROM THE SCORE (STM-POV: win if >200, loss if <-200,
/// else draw) because harvested-loss corpora have a uniform/dead `res` column.
/// Positions with |score| > `max_abs` are dropped (mate-ish — not the subtle
/// over-valuation signal). `repeat` upsamples each kept position (for a small
/// targeted fine-tune set). Standalone entries (no chaining).
pub fn import_tsv(tsv_path: &str, out_path: &str, fen_col: usize, score_col: usize,
                  max_abs: i32, repeat: usize) {
    use std::io::{BufRead, BufReader, BufWriter};
    let f = std::fs::File::open(tsv_path)
        .unwrap_or_else(|e| panic!("open {}: {}", tsv_path, e));
    let outf = std::fs::File::create(out_path)
        .unwrap_or_else(|e| panic!("create {}: {}", out_path, e));
    let buf = BufWriter::with_capacity(1 << 20, outf);
    let mut writer = CompressedTrainingDataEntryWriter::new(buf)
        .expect("Failed to create binpack writer");
    let (mut written, mut unique, mut skipped) = (0u64, 0u64, 0u64);
    let mut lines = BufReader::new(f).lines();
    lines.next(); // skip header
    let need = fen_col.max(score_col);
    for line in lines {
        let line = match line { Ok(l) => l, Err(_) => { skipped += 1; continue } };
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() <= need { skipped += 1; continue; }
        let fen = cols[fen_col].trim();
        let score: i32 = match cols[score_col].trim().parse() {
            Ok(s) => s, Err(_) => { skipped += 1; continue }
        };
        if score.abs() > max_abs { skipped += 1; continue; }
        let board = Board::from_fen(fen);
        let legal = generate_legal_moves(&board);
        if legal.len == 0 { skipped += 1; continue; }
        let mv = legal.get(0);
        let result: i16 = if score > 200 { 1 } else if score < -200 { -1 } else { 0 };
        match to_sf_entry(&board, mv, score.clamp(-32000, 32000) as i16, result, 0) {
            Some(entry) => {
                unique += 1;
                for _ in 0..repeat.max(1) {
                    writer.write_entry(&entry).expect("Failed to write entry");
                    written += 1;
                }
            }
            None => { skipped += 1; }
        }
    }
    drop(writer); // flush
    println!("import-tsv: {} entries written ({} unique x{} repeat), {} skipped \
              (mate-ish/parse/illegal)", written, unique, repeat.max(1), skipped);
}

/// Build and write one binpack entry from string-form fields
/// (fen, uci, STM-POV cp score, STM-POV WDL result, ply). Returns the
/// written entry (so the caller can chain `entry.pos.after_move(entry.mv)`
/// into the next call) on success, None if skipped (illegal/unmatched move
/// or unconstructable entry). Shared by `import_game_tsv` (python-PGN path)
/// and `import_pgn` (native path) so both produce byte-identical binpack
/// entries.
///
/// `chained_pos`, when Some, is used directly as the entry's starting
/// position instead of re-parsing from `fen` — REQUIRED for binpack chain
/// compression to actually fire. sfbinpack's `is_continuation()` compares
/// full `Position` equality including the `enpassant` field; Coda's
/// `Board::to_fen()` always emits the EP square after a double pawn push
/// regardless of whether a capture is actually legal there, while
/// sfbinpack's own `after_move()` only sets `enpassant` when a capture is
/// actually available. Re-parsing every position fresh from FEN (the old
/// behavior) made these two routinely disagree on `enpassant` even for the
/// SAME logical board state, breaking the chain on most double-pawn-push
/// positions and bloating output (32+ byte stems instead of 2-3 byte
/// continuations). Pass the previous call's `entry.pos.after_move(entry.mv)`
/// when this entry is known to be the immediate next ply of the same game;
/// pass None to start a fresh chain (new game, or after a gap/skip).
fn write_game_entry<W: std::io::Write>(
    writer: &mut CompressedTrainingDataEntryWriter<W>,
    chained_pos: Option<SfPosition>,
    fen: &str, uci: &str, score: i32, result: i16, ply: u16,
) -> Option<TrainingDataEntry> {
    let board = Board::from_fen(fen);
    let mv = find_move_by_uci(&board, uci)?;
    // Use the chained position only if it IS this row's position. The caller
    // chains on ply alone, so a new game whose first row happens to carry the
    // ply after the previous game's last row would otherwise be written as a
    // continuation of the old game, and so would every later row of it.
    // Placement, side to move and castling must agree; the EP field is left
    // out because the two FEN writers differ on when they print it.
    let same_position = |p: &SfPosition| {
        p.fen().ok().is_some_and(|pf| {
            pf.split_whitespace().take(3).eq(fen.split_whitespace().take(3))
        })
    };
    let pos = match chained_pos {
        Some(p) if same_position(&p) => p,
        _ => SfPosition::from_fen(fen).ok()?,
    };
    let sf_move = make_sf_move(&pos, mv, &board)?;
    let entry = TrainingDataEntry {
        pos, mv: sf_move, score: score.clamp(-32000, 32000) as i16, ply, result,
    };
    writer.write_entry(&entry).expect("Failed to write entry");
    Some(entry)
}

/// Find the legal move matching a UCI string (e.g. "g1f3", "e7e8q") by formatting
/// each legal move and comparing — robust to flag/encoding details (EP, castle,
/// promotion) since it uses the same `move_to_uci` the engine emits.
fn find_move_by_uci(board: &Board, uci: &str) -> Option<Move> {
    let legal = generate_legal_moves(board);
    for i in 0..legal.len {
        let m = legal.get(i);
        if crate::types::move_to_uci(m) == uci {
            return Some(m);
        }
    }
    None
}

/// Import a per-position game TSV into an sfbinpack binpack, writing EVERY
/// position in game order with its ACTUAL move played (so consecutive same-game
/// positions chain -> the binpack delta-compresses them), the ACTUAL game WDL
/// result, and the ACTUAL ply. NO filtering: the trainer's loader does that, and
/// keeping all positions in order is what preserves chain compression. This is
/// the full-game complement to `import_tsv` (which writes isolated positions).
///
/// Columns (TAB-separated, NO header — feed `pgn_to_game_tsv.py` output, file or
/// "-" for stdin): 0 fen | 1 uci_move | 2 score(STM-POV cp) | 3 result(+1/0/-1
/// STM-POV) | 4 ply.
pub fn import_game_tsv(tsv_path: &str, out_path: &str) {
    use std::io::{BufRead, BufReader, BufWriter, Read};
    let reader: Box<dyn Read> = if tsv_path == "-" {
        Box::new(std::io::stdin())
    } else {
        Box::new(std::fs::File::open(tsv_path).unwrap_or_else(|e| panic!("open {}: {}", tsv_path, e)))
    };
    let outf = std::fs::File::create(out_path)
        .unwrap_or_else(|e| panic!("create {}: {}", out_path, e));
    let buf = BufWriter::with_capacity(1 << 20, outf);
    let mut writer = CompressedTrainingDataEntryWriter::new(buf)
        .expect("Failed to create binpack writer");
    let (mut written, mut skipped) = (0u64, 0u64);
    // (chained position, the ply it represents — i.e. the ply of the NEXT
    // row IF that row is the immediate continuation of this game). Reset to
    // None whenever continuity breaks (ply doesn't match, or the previous
    // row was skipped) so the next row falls back to a fresh from_fen parse.
    let mut running: Option<(SfPosition, u16)> = None;
    for line in BufReader::new(reader).lines() {
        let line = match line { Ok(l) => l, Err(_) => { skipped += 1; running = None; continue } };
        if line.is_empty() { continue; }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 5 { skipped += 1; running = None; continue; }
        let score: i32 = cols[2].trim().parse().unwrap_or(0);
        let result: i16 = cols[3].trim().parse().unwrap_or(0);
        let ply: u16 = cols[4].trim().parse().unwrap_or(0);
        let chained = match running {
            Some((pos, expect_ply)) if expect_ply == ply => Some(pos),
            _ => None,
        };
        match write_game_entry(&mut writer, chained, cols[0].trim(), cols[1].trim(), score, result, ply) {
            Some(entry) => {
                written += 1;
                running = Some((entry.pos.after_move(entry.mv), ply + 1));
            }
            None => {
                skipped += 1;
                running = None;
            }
        }
        if written != 0 && written % 5_000_000 == 0 {
            eprintln!("  ...{} positions written", written);
        }
    }
    drop(writer); // flush
    println!("import-game-tsv: {} positions written, {} skipped (parse/illegal-move)",
             written, skipped);
}

/// Parse the in-game eval out of a PGN move comment, e.g. `+0.43/17 0.60s`
/// (-> 43cp) or `+M3/30` (-> +30000). Faithful to the python regex
/// `([+-]?)(M)?(\d+(?:\.\d+)?)/`: the leftmost run of optional sign, optional
/// capital-`M` (mate), a decimal number, immediately followed by `/` (the
/// `eval/depth` separator fastchess writes). Returns STM-POV centipawns; mate
/// capped at ±30000. Returns None when the comment has no eval token (a
/// position python's loop skips).
fn parse_eval_comment(c: &str) -> Option<i32> {
    let b = c.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    while i < n {
        let mut j = i;
        let mut sign = 1i32;
        if b[j] == b'+' || b[j] == b'-' {
            if b[j] == b'-' { sign = -1; }
            j += 1;
        }
        let is_mate = j < n && b[j] == b'M';
        if is_mate { j += 1; }
        let dig_start = j;
        while j < n && b[j].is_ascii_digit() { j += 1; }
        if j > dig_start {
            // optional fractional part — `\.\d+` requires >=1 digit after '.'
            if j < n && b[j] == b'.' {
                let mut k = j + 1;
                while k < n && b[k].is_ascii_digit() { k += 1; }
                if k > j + 1 { j = k; }
            }
            if j < n && b[j] == b'/' {
                if is_mate { return Some(sign * 30000); }
                let val: f64 = std::str::from_utf8(&b[dig_start..j]).ok()?.parse().ok()?;
                return Some((sign as f64 * val * 100.0).round() as i32);
            }
        }
        i += 1;
    }
    None
}

/// pgn-reader Visitor that streams Coda-vs-SF datagen games straight into a
/// binpack. pgn-reader tracks board state with shakmaty 0.28, so this bridges
/// to Coda's binpack writer via version-agnostic FEN/UCI strings (same as the
/// TSV path). Emits EVERY position that carries an eval comment, in game order
/// with its actual move (so the binpack chain-compresses consecutive plies),
/// with the game WDL from the side-to-move POV and the absolute ply — NO
/// filtering (the trainer's loader does that). Mirrors `pgn_to_game_tsv.py`.
struct PgnHarvest {
    writer: CompressedTrainingDataEntryWriter<std::io::BufWriter<std::fs::File>>,
    pos: shakmaty028::Chess,
    /// Game result from white's POV (+1/0/-1); None until the Result tag is seen.
    white_res: Option<i16>,
    /// The move awaiting its trailing eval comment: (fen, uci, ply, stm_white).
    pending: Option<(String, String, u16, bool)>,
    /// Set when a SAN fails to parse — suppresses the rest of a corrupt game.
    corrupt: bool,
    /// (chained position after the last WRITTEN entry's move, the ply it
    /// represents). See write_game_entry's doc comment for why this is
    /// needed for chain compression. Reset on every game boundary and
    /// whenever a move has no eval comment (a ply gap breaks the chain,
    /// since `self.pos` still advances on every move regardless of whether
    /// it gets written).
    running: Option<(SfPosition, u16)>,
    written: u64,
    skipped: u64,
    games: u64,
}

impl pgn_reader::Visitor for PgnHarvest {
    type Result = ();

    fn begin_game(&mut self) {
        self.pos = shakmaty028::Chess::default();
        self.white_res = None;
        self.pending = None;
        self.running = None;
        self.corrupt = false;
    }

    fn tag(&mut self, name: &[u8], value: pgn_reader::RawTag<'_>) {
        if name == b"FEN" {
            // datagen games start from a genfens FEN — honour it (else the
            // board, hence every FEN/ply we emit, would be wrong).
            use shakmaty028::fen::Fen;
            use shakmaty028::CastlingMode;
            if let Ok(f) = Fen::from_ascii(value.as_bytes()) {
                if let Ok(p) = f.into_position::<shakmaty028::Chess>(CastlingMode::Standard) {
                    self.pos = p;
                }
            }
        } else if name == b"Result" {
            self.white_res = match value.as_bytes() {
                b"1-0" => Some(1),
                b"0-1" => Some(-1),
                b"1/2-1/2" => Some(0),
                _ => None,
            };
        }
    }

    fn end_tags(&mut self) -> pgn_reader::Skip {
        // Skip games with an unknown/unfinished result (python `continue`).
        pgn_reader::Skip(self.white_res.is_none())
    }

    fn san(&mut self, san_plus: pgn_reader::SanPlus) {
        use shakmaty028::{Position, CastlingMode, Color, EnPassantMode};
        use shakmaty028::fen::Fen;
        use shakmaty028::uci::UciMove;
        if self.corrupt { return; }
        // Drop any pending move that never received an eval comment (skipped,
        // matching python's `cp is None`). self.pos still advanced past it,
        // so the next written entry can't chain from our last write — there's
        // a ply gap.
        if self.pending.take().is_some() {
            self.running = None;
        }
        let m = match san_plus.san.to_move(&self.pos) {
            Ok(m) => m,
            Err(_) => { self.corrupt = true; self.skipped += 1; return; }
        };
        let stm_white = self.pos.turn() == Color::White;
        let fm = self.pos.fullmoves().get();
        let ply = (2 * (fm - 1) + if stm_white { 0 } else { 1 }) as u16;
        let fen = Fen::from_position(&self.pos, EnPassantMode::Legal).to_string();
        let uci = UciMove::from_move(m, CastlingMode::Standard).to_string();
        self.pos.play_unchecked(m);
        self.pending = Some((fen, uci, ply, stm_white));
    }

    fn comment(&mut self, comment: pgn_reader::RawComment<'_>) {
        if self.corrupt { return; }
        if let Some((fen, uci, ply, stm_white)) = self.pending.take() {
            let s = match std::str::from_utf8(comment.as_bytes()) {
                Ok(s) => s,
                Err(_) => { self.running = None; return; }
            };
            if let Some(cp) = parse_eval_comment(s) {
                let wr = self.white_res.unwrap_or(0);
                let result = if stm_white { wr } else { -wr };
                let chained = match self.running {
                    Some((pos, expect_ply)) if expect_ply == ply => Some(pos),
                    _ => None,
                };
                match write_game_entry(&mut self.writer, chained, &fen, &uci, cp, result, ply) {
                    Some(entry) => {
                        self.written += 1;
                        self.running = Some((entry.pos.after_move(entry.mv), ply + 1));
                        if self.written % 5_000_000 == 0 {
                            eprintln!("  ...{} positions written", self.written);
                        }
                    }
                    None => {
                        self.skipped += 1;
                        self.running = None;
                    }
                }
            } else {
                self.running = None;
            }
        }
    }

    fn begin_variation(&mut self) -> pgn_reader::Skip {
        pgn_reader::Skip(true) // datagen PGNs have no variations
    }

    fn end_game(&mut self) -> Self::Result {
        self.games += 1;
        if self.games % 5000 == 0 {
            eprintln!("  ...{} games, {} positions", self.games, self.written);
        }
    }
}

/// Open the PGN input as a byte stream. WITH the `bz2` feature: decodes a
/// `.bz2` file inline and auto-detects a bz2-on-stdin via the `BZh` magic
/// (MultiBzDecoder handles concatenated streams — a whole datagen batch via
/// `cat *.pgn.bz2 | coda import-pgn -i -`).
#[cfg(feature = "bz2")]
fn open_pgn_reader(pgn_path: &str) -> Box<dyn std::io::Read> {
    use std::io::BufRead;
    use bzip2::read::MultiBzDecoder;
    if pgn_path == "-" {
        // Peek the first 3 bytes for the bz2 magic so a piped `*.pgn.bz2`
        // still decodes without the caller knowing to add `bzcat`.
        let mut stdin = std::io::BufReader::new(std::io::stdin());
        let is_bz2 = matches!(stdin.fill_buf(), Ok(buf) if buf.starts_with(b"BZh"));
        if is_bz2 { Box::new(MultiBzDecoder::new(stdin)) } else { Box::new(stdin) }
    } else {
        let file = std::fs::File::open(pgn_path)
            .unwrap_or_else(|e| panic!("open {}: {}", pgn_path, e));
        if pgn_path.ends_with(".bz2") { Box::new(MultiBzDecoder::new(file)) } else { Box::new(file) }
    }
}

/// Open the PGN input as a byte stream. WITHOUT the `bz2` feature (the default,
/// incl. OB/`make`): plain file or stdin only. An explicit `.bz2` path fails
/// loudly with the external workaround; stdin is assumed already-decompressed
/// (so `bzcat file.pgn.bz2 | coda import-pgn -i -` still works).
#[cfg(not(feature = "bz2"))]
fn open_pgn_reader(pgn_path: &str) -> Box<dyn std::io::Read> {
    if pgn_path == "-" {
        Box::new(std::io::stdin())
    } else {
        if pgn_path.ends_with(".bz2") {
            panic!("{p} is bz2 but this build has no bz2 support — pipe it: \
                    `bzcat {p} | coda import-pgn -i -`, or rebuild with \
                    `cargo build --release --features bz2`", p = pgn_path);
        }
        Box::new(std::fs::File::open(pgn_path)
            .unwrap_or_else(|e| panic!("open {}: {}", pgn_path, e)))
    }
}

/// Native PGN -> binpack importer: replaces the `pgn_to_game_tsv.py | coda
/// import-game-tsv` pipeline with a single in-process pass (the python PGN
/// parse was the throughput bottleneck). Reads PGN from `pgn_path` — a plain
/// `.pgn`, "-" for stdin, or (with `--features bz2`) a `.bz2` directly — and
/// writes an sfbinpack binpack to `out_path`. Output is byte-equivalent to the
/// TSV path (shared `write_game_entry`).
pub fn import_pgn(pgn_path: &str, out_path: &str) {
    use std::io::BufWriter;
    let reader = open_pgn_reader(pgn_path);
    let outf = std::fs::File::create(out_path)
        .unwrap_or_else(|e| panic!("create {}: {}", out_path, e));
    let buf = BufWriter::with_capacity(1 << 20, outf);
    let writer = CompressedTrainingDataEntryWriter::new(buf)
        .expect("Failed to create binpack writer");
    let mut harvest = PgnHarvest {
        writer,
        pos: shakmaty028::Chess::default(),
        white_res: None,
        pending: None,
        corrupt: false,
        running: None,
        written: 0,
        skipped: 0,
        games: 0,
    };
    let mut br = pgn_reader::BufferedReader::new(reader);
    br.read_all(&mut harvest).expect("pgn read error");
    let (games, written, skipped) = (harvest.games, harvest.written, harvest.skipped);
    drop(harvest); // flush + finalize the binpack writer
    println!("import-pgn: {} games -> {} positions written, {} skipped \
              (no-eval/illegal-move)", games, written, skipped);
}

/// Convert a Coda move to sfbinpack Move format.
fn make_sf_move(_pos: &SfPosition, mv: Move, board: &Board) -> Option<SfMove> {
    let from = SfSquare::new(move_from(mv) as u32);
    let to = SfSquare::new(move_to(mv) as u32);
    let flags = move_flags(mv);

    let sf_move = if flags == FLAG_EN_PASSANT {
        SfMove::new(from, to, SfMoveType::EnPassant, SfPiece::none())
    } else if flags == FLAG_CASTLE {
        // sfbinpack expects king→rook (not king→destination)
        let (rook_from, _) = board.castle_rook_squares(board.side_to_move, move_to(mv));
        SfMove::new(from, SfSquare::new(rook_from as u32), SfMoveType::Castle, SfPiece::none())
    } else if is_promotion(mv) {
        let sf_color = if board.side_to_move == WHITE { SfColor::White } else { SfColor::Black };
        let promo_piece = match promotion_piece_type(mv) {
            KNIGHT => SfPiece::new(SfPieceType::Knight, sf_color),
            BISHOP => SfPiece::new(SfPieceType::Bishop, sf_color),
            ROOK => SfPiece::new(SfPieceType::Rook, sf_color),
            _ => SfPiece::new(SfPieceType::Queen, sf_color),
        };
        SfMove::new(from, to, SfMoveType::Promotion, promo_piece)
    } else {
        SfMove::new(from, to, SfMoveType::Normal, SfPiece::none())
    };
    Some(sf_move)
}

/// Run data generation.
pub fn run_datagen(config: &DatagenConfig) {
    let start = Instant::now();
    let threads = config.threads.max(1);

    // Verify NNUE loading on thread 0 before spawning workers
    {
        let mut test_info = SearchInfo::new(1);
        test_info.silent = true;
        let loaded = if !config.nnue_path.is_empty() {
            test_info.load_nnue(&config.nnue_path).is_ok()
        } else {
            test_info.auto_discover_nnue()
        };
        if !loaded {
            eprintln!("Error: No NNUE net found. Use --nnue or build with 'make' for embedded net.");
            return;
        }
        eprintln!("Datagen using NNUE: {} threads, depth {}, {} games",
            threads, config.depth, config.num_games);
    }

    let games_done = Arc::new(AtomicU64::new(0));
    let positions_done = Arc::new(AtomicU64::new(0));

    let (tx, rx) = std::sync::mpsc::channel::<Vec<TrainingDataEntry>>();

    // Writer thread
    let output_path = config.output_path.clone();
    let positions_done_w = positions_done.clone();
    let writer_handle = std::thread::spawn(move || {
        let file = std::fs::OpenOptions::new()
            .create(true).append(true).open(&output_path)
            .unwrap_or_else(|_| panic!("Failed to open output file: {}", output_path));
        let buf = BufWriter::with_capacity(1 << 20, file);
        let mut writer = CompressedTrainingDataEntryWriter::new(buf)
            .expect("Failed to create binpack writer");
        let mut total = 0u64;

        for entries in rx {
            for entry in &entries {
                writer.write_entry(entry).expect("Failed to write entry");
                total += 1;
            }
            positions_done_w.fetch_add(entries.len() as u64, Ordering::Relaxed);
        }
        // writer drops here, flushing automatically
        total
    });

    match &config.mode {
        DatagenMode::SelfPlay { blunder_rate, force_capture_rate } => {
            let blunder_rate = *blunder_rate;
            let force_capture_rate = *force_capture_rate;
            let games_per_thread = config.num_games / threads;
            let remainder = config.num_games % threads;

            let mut handles = Vec::new();
            for thread_id in 0..threads {
                let tx = tx.clone();
                let games_done = games_done.clone();
                let nnue_path = config.nnue_path.clone();
                let depth = config.depth;
                let hash_mb = config.hash_mb;
                let my_games = games_per_thread + if thread_id < remainder { 1 } else { 0 };

                handles.push(std::thread::Builder::new()
                    .stack_size(16 * 1024 * 1024)
                    .spawn(move || {
                    selfplay_worker(thread_id, my_games, &nnue_path, depth, hash_mb,
                        blunder_rate, force_capture_rate, &tx, &games_done);
                }).expect("Failed to spawn worker thread"));
            }
            drop(tx);

            // Progress reporting
            let total = config.num_games as u64;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(5));
                let g = games_done.load(Ordering::Relaxed);
                let p = positions_done.load(Ordering::Relaxed);
                let elapsed = start.elapsed().as_secs_f64();
                if elapsed > 0.0 {
                    println!("Progress: {}/{} games, {} positions ({:.0} pos/s)",
                        g, total, p, p as f64 / elapsed);
                }
                // Also stop once every worker has exited: one that failed to
                // load its net or panicked never reaches its game count, and
                // waiting on `total` alone then spun here forever.
                if g >= total || handles.iter().all(|h| h.is_finished()) { break; }
            }
            for h in handles { h.join().expect("Worker panicked"); }
        }
        DatagenMode::Material { source_epd } => {
            let contents = std::fs::read_to_string(source_epd)
                .unwrap_or_else(|_| panic!("Failed to read EPD: {}", source_epd));
            let lines: Vec<String> = contents.lines()
                .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
                .map(|l| l.split(';').next().unwrap_or(l).trim().to_string())
                .collect();
            let lines = Arc::new(lines);
            let line_idx = Arc::new(AtomicU64::new(0));

            let mut handles = Vec::new();
            for thread_id in 0..threads {
                let tx = tx.clone();
                let lines = lines.clone();
                let line_idx = line_idx.clone();
                let nnue_path = config.nnue_path.clone();
                let depth = config.depth;
                let hash_mb = config.hash_mb;

                handles.push(std::thread::Builder::new()
                    .stack_size(16 * 1024 * 1024)
                    .spawn(move || {
                    material_worker(thread_id, &lines, &line_idx, &nnue_path, depth, hash_mb, &tx);
                }).expect("Failed to spawn worker thread"));
            }
            drop(tx);
            for h in handles { h.join().expect("Worker panicked"); }
        }
    }

    let total = writer_handle.join().expect("Writer panicked");
    let elapsed = start.elapsed().as_secs_f64();
    println!("Datagen complete: {} positions in {:.1}s ({:.0} pos/s) [{} threads]",
        total, elapsed, total as f64 / elapsed, threads);
}

fn selfplay_worker(
    thread_id: usize, my_games: usize, nnue_path: &str,
    depth: i32, hash_mb: usize, blunder_rate: f64, force_capture_rate: f64,
    tx: &std::sync::mpsc::Sender<Vec<TrainingDataEntry>>,
    games_done: &AtomicU64,
) {
    let mut rng = SimpleRng::new(0xDEADBEEF ^ (thread_id as u64 * 0x9E3779B97F4A7C15));
    let mut info = SearchInfo::new(hash_mb);
    info.silent = true;
    if !nnue_path.is_empty() {
        if let Err(e) = info.load_nnue(nnue_path) {
            eprintln!("Thread {}: Failed to load NNUE: {}", thread_id, e);
            return;
        }
    } else if !info.auto_discover_nnue() {
        eprintln!("Thread {}: No NNUE net found", thread_id);
        return;
    }

    for _ in 0..my_games {
        reset_selfplay_game_state(&mut info);
        let entries = play_one_game(&mut info, &mut rng, depth, blunder_rate, force_capture_rate);
        if !entries.is_empty()
            && tx.send(entries).is_err() { break; }
        games_done.fetch_add(1, Ordering::Relaxed);
    }
}

fn play_one_game(info: &mut SearchInfo, rng: &mut SimpleRng, depth: i32, blunder_rate: f64, force_capture_rate: f64)
    -> Vec<TrainingDataEntry>
{
    let mut board = Board::startpos();
    let mut entries: Vec<(Board, Move, i16, u16)> = Vec::with_capacity(200);
    let mut ply = 0u16;
    let mut result: Option<i16> = None;

    // Random opening for diversity
    let random_plies = 4 + (rng.next_u64() % 6) as u16;
    for _ in 0..random_plies {
        let legal = generate_legal_moves(&board);
        if legal.len == 0 { return Vec::new(); }
        let idx = rng.next_u64() as usize % legal.len;
        board.make_move(legal.get(idx));
        ply += 1;
    }

    loop {
        let legal = generate_legal_moves(&board);
        if legal.len == 0 {
            result = Some(if board.in_check() {
                if board.side_to_move == WHITE { -1 } else { 1 }
            } else { 0 });
            break;
        }
        if board.halfmove >= 100 { result = Some(0); break; }
        if is_repetition(&board) { result = Some(0); break; }
        if ply > 500 { result = Some(0); break; }

        let limits = SearchLimits { depth, fixed_depth: true, ..SearchLimits::default() };
        info.tt.new_search();
        let best_move = search::search(&mut board, info, &limits);
        let score = info.last_score;

        if score.abs() > 3000 && ply > 10 {
            result = Some(if score > 0 {
                if board.side_to_move == WHITE { 1 } else { -1 }
            } else {
                if board.side_to_move == WHITE { -1 } else { 1 }
            });
            break;
        }

        let mv = if force_capture_rate > 0.0 && rng.next_f64() < force_capture_rate && ply >= 4 {
            // Force a random capture if any are available
            let captures: Vec<Move> = (0..legal.len)
                .map(|i| legal.get(i))
                .filter(|&m| {
                    board.piece_type_at(move_to(m)) != NO_PIECE_TYPE
                    || move_flags(m) == FLAG_EN_PASSANT
                })
                .collect();
            if captures.is_empty() {
                best_move // no captures available, play normally
            } else {
                captures[rng.next_u64() as usize % captures.len()]
            }
        } else if blunder_rate > 0.0 && rng.next_f64() < blunder_rate && ply >= 4 {
            let idx = rng.next_u64() as usize % legal.len;
            legal.get(idx)
        } else {
            best_move
        };

        // Write ALL positions for chain continuity (matches T80 format).
        // Store the ACTUALLY PLAYED move (not best_move) so pos.after_move(mv)
        // matches the next entry's position — required for binpack chain compression.
        // Score is still from search (best_move's score). Filtering done at training time.
        // Check before recording: a NO_MOVE entry has no move to encode and
        // would break the chain the writer builds from after_move.
        if mv == NO_MOVE { break; }
        entries.push((board.clone(), mv, score.clamp(-32000, 32000) as i16, ply));
        board.make_move(mv);
        ply += 1;
    }

    let game_result = result.unwrap_or(0);
    let mut sf_entries = Vec::with_capacity(entries.len());

    // Build chained SfPositions: first from FEN, then via after_move().
    // This guarantees is_continuation() passes for the compressed writer,
    // avoiding 32-byte packed entries where 2-3 byte continuations should be.
    let mut running_pos: Option<SfPosition> = None;
    for (board, mv, score, ply) in &entries {
        let r = if board.side_to_move == WHITE { game_result } else { -game_result };

        let pos = if let Some(ref prev_pos) = running_pos {
            // Use chained position from previous after_move
            *prev_pos
        } else {
            // First entry: create from FEN
            match SfPosition::from_fen(&board.to_fen()) {
                Ok(p) => p,
                Err(_) => continue,
            }
        };

        // Convert our move to sfbinpack move
        let sf_mv = match make_sf_move(&pos, *mv, board) {
            Some(m) => m,
            None => {
                running_pos = None; // break chain on conversion failure
                continue;
            }
        };

        sf_entries.push(TrainingDataEntry {
            pos,
            mv: sf_mv,
            score: *score,
            ply: *ply,
            result: r,
        });

        // Advance running position for next entry's chain
        running_pos = Some(sf_entries.last().unwrap().pos.after_move(sf_mv));
    }
    sf_entries
}

fn material_worker(
    thread_id: usize, lines: &[String], line_idx: &AtomicU64,
    nnue_path: &str, depth: i32, hash_mb: usize,
    tx: &std::sync::mpsc::Sender<Vec<TrainingDataEntry>>,
) {
    let mut info = SearchInfo::new(hash_mb);
    info.silent = true;
    if !nnue_path.is_empty() {
        if let Err(e) = info.load_nnue(nnue_path) {
            eprintln!("Thread {}: Failed to load NNUE: {}", thread_id, e);
            return;
        }
    } else if !info.auto_discover_nnue() {
        eprintln!("Thread {}: No NNUE net found", thread_id);
        return;
    }

    loop {
        let idx = line_idx.fetch_add(1, Ordering::Relaxed) as usize;
        if idx >= lines.len() { break; }

        let base_board = Board::from_fen(&lines[idx]);
        let mut batch = Vec::new();

        for sq in 0..64u8 {
            let pt = base_board.piece_type_at(sq);
            if pt == NO_PIECE_TYPE || pt == KING { continue; }

            let mut modified = base_board.clone();
            let color = if modified.colors[WHITE as usize] & (1u64 << sq) != 0 { WHITE } else { BLACK };
            modified.remove_piece(color, pt, sq);

            // `remove_piece` doesn't touch castling or
            // ep_square. Removing a corner rook (A1/H1/A8/H8) leaves the
            // castling bit set with no rook; removing a pawn that had just
            // double-pushed leaves the EP square valid but pointing at
            // empty. Clean these up so the produced position is legal.
            // Removing a castling rook (A1/H1/A8/H8 in standard chess):
            // clear that castling right.
            if pt == ROOK {
                for i in 0..4 {
                    if modified.castle_rooks[i] == sq && (i / 2) as u8 == color {
                        modified.castling &= !(1u8 << i);
                    }
                }
            }
            // Removing a pawn invalidates any EP square that's the
            // double-push destination of that pawn. Safest to clear on
            // any pawn removal.
            if pt == PAWN {
                modified.ep_square = crate::types::NO_SQUARE;
            }

            if !is_valid_position(&modified) { continue; }
            // remove_piece and the castling/EP edits above do not maintain the
            // Zobrist and pawn hashes; rebuild the board from its FEN so the
            // search (TT, repetition, corrhist) sees consistent keys.
            let mut modified = Board::from_fen(&modified.to_fen());

            let limits = SearchLimits { depth, fixed_depth: true, ..SearchLimits::default() };
            reset_material_position_state(&mut info);
            let best_move = search::search(&mut modified, &mut info, &limits);
            let score = info.last_score;

            if best_move != NO_MOVE && score.abs() < 10000 {
                if let Some(entry) = to_sf_entry(&modified, best_move,
                    score.clamp(-32000, 32000) as i16, 0, 0)
                {
                    batch.push(entry);
                }
            }
        }

        if !batch.is_empty()
            && tx.send(batch).is_err() { return; }
    }
}

fn reset_selfplay_game_state(info: &mut SearchInfo) {
    info.clear_persistent_histories();
    info.tt.clear();
}

fn reset_material_position_state(info: &mut SearchInfo) {
    info.clear_persistent_histories();
    info.tt.new_search();
}

fn is_repetition(board: &Board) -> bool {
    let stack_len = board.undo_stack.len();
    let limit = (board.halfmove as usize).min(stack_len);
    let mut i = 2;
    let mut count = 0;
    while i <= limit {
        if board.undo_stack[stack_len - i].hash == board.hash {
            count += 1;
            if count >= 2 { return true; }
        }
        i += 2;
    }
    false
}

fn is_valid_position(board: &Board) -> bool {
    let wk = board.pieces[KING as usize] & board.colors[WHITE as usize];
    let bk = board.pieces[KING as usize] & board.colors[BLACK as usize];
    if !(wk != 0 && bk != 0 && wk.count_ones() == 1 && bk.count_ones() == 1) {
        return false;
    }
    // Removing a piece can uncover an attack on the king of the side NOT to
    // move, which no legal game reaches (the side to move could capture it).
    let them = board.side_to_move ^ 1;
    let their_king = if them == WHITE { wk } else { bk };
    let occ = board.colors[WHITE as usize] | board.colors[BLACK as usize];
    board.attackers_to(their_king.trailing_zeros(), occ) & board.colors[board.side_to_move as usize] == 0
}

struct SimpleRng { state: u64 }
impl SimpleRng {
    fn new(seed: u64) -> Self { SimpleRng { state: seed.max(1) } }
    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }
    fn next_f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 }
}

/// genfens — OpenBench datagen opening-book generation.
///
/// OB invokes the *dev* engine as `./coda "genfens N seed S book B" quit`, i.e.
/// argv[1] is the entire genfens command string (with spaces). For each of N
/// openings we play a short run of random legal moves from the start position
/// and print the resulting FEN as `info string genfens <FEN>`, which OB's
/// `genfens.py` collects into the datagen opening book. Pure movegen — never
/// touches search or eval, so it cannot affect playing strength. The `book`
/// token (e.g. "None") is accepted and ignored; we always start from the
/// initial position. `seed` makes the output reproducible (OB runs several
/// processes, each with a distinct seed, for parallelism + diversity).
pub fn run_genfens(arg: &str) {
    let toks: Vec<&str> = arg.split_whitespace().collect();
    let mut n: usize = 0;
    let mut seed: u64 = 1;
    let mut i = 0;
    while i < toks.len() {
        match toks[i] {
            "genfens" => { if i + 1 < toks.len() { n = toks[i + 1].parse().unwrap_or(0); i += 1; } }
            "seed"    => { if i + 1 < toks.len() { seed = toks[i + 1].parse().unwrap_or(1); i += 1; } }
            _ => {} // "book <name>" and any extra tokens are ignored
        }
        i += 1;
    }
    genfens(n, seed);
}

fn genfens(n: usize, seed: u64) {
    use std::io::Write;
    let mut rng = SimpleRng::new(seed);
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut generated = 0usize;
    let mut attempts = 0usize;
    // Safety cap so a pathological seed can never spin forever (random 6–9 ply
    // walks dead-end into mate/stalemate only very rarely, so this is slack).
    let attempt_cap = n.saturating_mul(1000).saturating_add(1000);
    while generated < n {
        attempts += 1;
        if attempts > attempt_cap { break; }
        let mut board = Board::startpos();
        let plies = 6 + (rng.next_u64() % 4); // 6–9 random plies (PlentyChess pattern)
        let mut dead = false;
        for _ in 0..plies {
            let legal = generate_legal_moves(&board);
            if legal.len == 0 { dead = true; break; } // mate/stalemate mid-walk → retry
            let idx = rng.next_u64() as usize % legal.len;
            board.make_move(legal.get(idx));
        }
        if dead { continue; }
        // The opening must itself be playable (the last random move could have
        // delivered mate/stalemate) — otherwise OB can't start a game from it.
        if generate_legal_moves(&board).len == 0 { continue; }
        let _ = writeln!(out, "info string genfens {}", board.to_fen());
        let _ = out.flush();
        generated += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selfplay_game_reset_clears_persistent_histories_and_tt() {
        let mut info = SearchInfo::new(1);
        info.dirty_persistent_histories_for_test();

        let hash = 0xfedc_ba98_7654_3210;
        info.tt.store(hash, 1, 23, crate::tt::TT_FLAG_EXACT, NO_MOVE, 10, false);
        assert!(info.tt.probe(hash).hit, "test setup must seed TT entry");

        reset_selfplay_game_state(&mut info);

        info.assert_persistent_histories_clear_for_test();
        assert!(!info.tt.probe(hash).hit, "selfplay game reset must clear TT between games");
    }

    #[test]
    fn material_position_reset_clears_persistent_histories_and_starts_new_tt_generation() {
        let mut info = SearchInfo::new(1);
        info.dirty_persistent_histories_for_test();
        let gen_before = info.tt.current_generation();

        reset_material_position_state(&mut info);

        info.assert_persistent_histories_clear_for_test();
        assert_eq!(
            info.tt.current_generation(),
            gen_before.wrapping_add(1),
            "material position reset must start a fresh TT generation per independent position"
        );
    }
}
