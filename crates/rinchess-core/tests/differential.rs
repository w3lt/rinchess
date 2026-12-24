//! Differential tests against `shakmaty`, an independent implementation.
//!
//! All randomness derives from fixed seeds. A discrepancy is reported with the
//! original FEN, the moves played, the seed, and both results, which is enough
//! to reproduce it.

mod common;

use common::{Rng, SEEDS};
use rinchess_core::{DrawClaim, Game, Move, Position, Termination};
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, EnPassantMode, Position as _};
use std::collections::{HashMap, HashSet};
use std::fmt::Debug;

/// Where a comparison takes place.
struct Context<'a> {
    fen: &'a str,
    moves: &'a [String],
    seed: u64,
}

impl Context<'_> {
    fn check<T: PartialEq + Debug>(&self, what: &str, expected: T, actual: T) {
        assert!(
            expected == actual,
            "discrepancy in {what}\n  original FEN: {}\n  moves: {}\n  seed: {}\n  \
             expected (shakmaty): {expected:?}\n  actual (rinchess): {actual:?}",
            self.fen,
            self.moves.join(" "),
            self.seed,
        );
    }
}

/// Builds the reference position, or returns `None` if it is invalid.
fn reference(fen: &str) -> Option<Chess> {
    let fen: Fen = fen.parse().expect("the reference parses the FEN");
    let error = match fen.into_position::<Chess>(CastlingMode::Standard) {
        Ok(position) => return Some(position),
        Err(error) => error,
    };
    // Both kinds concern reachability, which RinChess does not validate.
    match error.ignore_impossible_check() {
        Ok(position) => Some(position),
        Err(error) => error.ignore_too_much_material().ok(),
    }
}

fn sorted(moves: impl Iterator<Item = String>) -> Vec<String> {
    let mut moves: Vec<_> = moves.collect();
    moves.sort();
    moves
}

fn reference_uci(mv: shakmaty::Move) -> String {
    mv.to_uci(CastlingMode::Standard).to_string()
}

/// Compares everything that depends on the position alone.
fn compare_positions(context: &Context, theirs: &Chess, ours: &Position) {
    let their_moves = theirs.legal_moves();
    let our_moves = ours.legal_moves();
    context.check(
        "legal moves",
        sorted(their_moves.iter().map(|&mv| reference_uci(mv))),
        sorted(our_moves.iter().map(Move::to_string)),
    );
    context.check(
        "captures",
        sorted(
            their_moves
                .iter()
                .filter(|mv| mv.is_capture())
                .map(|&mv| reference_uci(mv)),
        ),
        sorted(ours.legal_captures().iter().map(Move::to_string)),
    );
    context.check(
        "checkers",
        u64::from(theirs.checkers()),
        ours.checkers().bits(),
    );
    context.check("check", theirs.is_check(), ours.is_check());
    context.check("checkmate", theirs.is_checkmate(), ours.is_checkmate());
    context.check("stalemate", theirs.is_stalemate(), ours.is_stalemate());
    context.check(
        "dead material",
        theirs.is_insufficient_material(),
        ours.has_dead_material(),
    );
    context.check(
        "FEN with raw en passant target",
        Fen::from_position(theirs, EnPassantMode::Always).to_string(),
        ours.to_fen(),
    );
    context.check(
        "legal en passant target",
        theirs
            .ep_square(EnPassantMode::Legal)
            .map(|square| square.to_string()),
        ours.legal_en_passant_target()
            .map(|square| square.to_string()),
    );
}

/// Compares the position after every legal move.
fn compare_successors(context: &Context, theirs: &Chess, ours: &Position) {
    let mut position = ours.clone();
    for mv in theirs.legal_moves() {
        let mut next = theirs.clone();
        next.play_unchecked(mv);
        let ours = position.parse_uci(&reference_uci(mv)).unwrap();
        let undo = position.make_legal_move(ours);
        context.check(
            "FEN after a move",
            Fen::from_position(&next, EnPassantMode::Always).to_string(),
            position.to_fen(),
        );
        position.unmake_move(ours, undo);
    }
}

#[derive(Default, Debug)]
struct Coverage {
    positions: HashSet<String>,
    checks: usize,
    en_passant: usize,
    castling: usize,
    promotions: usize,
    threefold_claims: usize,
    fifty_move_claims: usize,
    terminations: HashMap<&'static str, usize>,
}

fn termination_name(termination: Termination) -> &'static str {
    match termination {
        Termination::Checkmate { .. } => "checkmate",
        Termination::Stalemate => "stalemate",
        Termination::DeadPosition => "dead position",
        Termination::FivefoldRepetition => "fivefold repetition",
        Termination::SeventyFiveMoveRule => "seventy-five-move rule",
        Termination::ThreefoldRepetition | Termination::FiftyMoveRule => "claim",
    }
}

/// Derives the expected termination from the reference and a separately kept
/// occurrence count.
fn expected_termination(theirs: &Chess, occurrences: usize) -> Option<&'static str> {
    if theirs.is_checkmate() {
        Some("checkmate")
    } else if theirs.is_stalemate() {
        Some("stalemate")
    } else if theirs.is_insufficient_material() {
        Some("dead position")
    } else if occurrences >= 5 {
        Some("fivefold repetition")
    } else if theirs.halfmoves() >= 150 {
        Some("seventy-five-move rule")
    } else {
        None
    }
}

/// Plays one random game to its automatic end or a ply limit.
fn compare_game(seed: u64, coverage: &mut Coverage) {
    let mut rng = Rng::new(seed);
    let fen = SEEDS[rng.below(SEEDS.len())];
    // Some games prefer moving back and forth, which makes repetitions and
    // long runs without captures or pawn moves likely.
    let shuffle_percent = [0, 0, 50, 90][rng.below(4)];
    let mut theirs = reference(fen).unwrap();
    let mut game = Game::from_position(common::position(fen));
    let mut played: Vec<String> = Vec::new();
    // Keyed by the reference's own identity: placement, side to move, castling
    // rights, and legal en passant target.
    let mut occurrences: HashMap<String, usize> = HashMap::new();

    for _ in 0..400 {
        let context = Context {
            fen,
            moves: &played,
            seed,
        };
        compare_positions(&context, &theirs, game.position());
        compare_successors(&context, &theirs, game.position());

        let text = Fen::from_position(&theirs, EnPassantMode::Legal).to_string();
        let identity = text.rsplitn(3, ' ').last().unwrap().to_owned();
        let count = occurrences.entry(identity).or_default();
        *count += 1;
        context.check("repetition count", *count, game.repetition_count());
        let expected = expected_termination(&theirs, *count);
        context.check(
            "termination",
            expected,
            game.termination().map(termination_name),
        );
        let claims = expected.is_none();
        let threefold = claims && *count >= 3;
        let fifty = claims && theirs.halfmoves() >= 100;
        context.check(
            "threefold claim",
            threefold,
            game.can_claim_draw(DrawClaim::ThreefoldRepetition),
        );
        context.check(
            "fifty-move claim",
            fifty,
            game.can_claim_draw(DrawClaim::FiftyMoveRule),
        );

        coverage.positions.insert(game.position().to_fen());
        coverage.checks += usize::from(theirs.is_check());
        coverage.threefold_claims += usize::from(threefold);
        coverage.fifty_move_claims += usize::from(fifty);
        if let Some(name) = expected {
            *coverage.terminations.entry(name).or_default() += 1;
            return;
        }

        let moves = theirs.legal_moves();
        let back = played.len().checked_sub(2).and_then(|index| {
            let last = &played[index];
            let reversed = format!("{}{}", &last[2..4], &last[..2]);
            moves
                .iter()
                .copied()
                .find(|&mv| reference_uci(mv) == reversed)
        });
        // Uniform play almost never captures en passant or castles.
        let special = moves
            .iter()
            .copied()
            .find(|mv| mv.is_en_passant() || mv.is_castle());
        let mv = match (special, back) {
            (Some(mv), _) if rng.below(2) == 0 => mv,
            (_, Some(mv)) if rng.below(100) < shuffle_percent => mv,
            _ => moves[rng.below(moves.len())],
        };
        coverage.en_passant += usize::from(mv.is_en_passant());
        coverage.castling += usize::from(mv.is_castle());
        coverage.promotions += usize::from(mv.is_promotion());
        let uci = reference_uci(mv);
        game.play_uci(&uci).unwrap();
        theirs.play_unchecked(mv);
        played.push(uci);
    }
}

/// Plays games with consecutive seeds until enough distinct positions were
/// compared, then checks that the sample was not vacuous.
fn compare_games(first_seed: u64, positions: usize) {
    let mut coverage = Coverage::default();
    let mut seed = first_seed;
    while coverage.positions.len() < positions {
        compare_game(seed, &mut coverage);
        seed += 1;
    }
    let compared = coverage.positions.len();
    coverage.positions.clear();
    println!("seeds {first_seed}..{seed}: {compared} distinct positions, {coverage:?}");
    for (what, count) in [
        ("checks", coverage.checks),
        ("en passant captures", coverage.en_passant),
        ("castling moves", coverage.castling),
        ("promotions", coverage.promotions),
        ("threefold claims", coverage.threefold_claims),
        ("fifty-move claims", coverage.fifty_move_claims),
    ] {
        assert!(count > 0, "no {what} were covered");
    }
    for name in ["checkmate", "dead position", "fivefold repetition"] {
        assert!(
            coverage.terminations.contains_key(name),
            "no {name} was covered"
        );
    }
}

/// Builds a FEN by placing random pieces. Most such positions are unreachable
/// and many are invalid.
fn random_fen(rng: &mut Rng) -> String {
    let mut board = [None; 64];
    let mut put = |rng: &mut Rng, piece: char| {
        let square = rng.below(64);
        if board[square].is_none() {
            board[square] = Some(piece);
        }
    };
    // Kings at home make castling likely.
    if rng.below(2) == 0 {
        for (square, piece) in [
            (4, 'K'),
            (60, 'k'),
            (0, 'R'),
            (7, 'R'),
            (56, 'r'),
            (63, 'r'),
        ] {
            if piece.eq_ignore_ascii_case(&'k') || rng.below(3) > 0 {
                board[square] = Some(piece);
            }
        }
    } else {
        put(rng, 'K');
        put(rng, 'k');
    }
    let mut put = |rng: &mut Rng, piece: char| {
        let square = rng.below(64);
        let edge = matches!(square / 8, 0 | 7);
        // Pawns on the edge ranks are invalid; keep only a few such cases.
        if board[square].is_none()
            && (!piece.eq_ignore_ascii_case(&'p') || !edge || rng.below(50) == 0)
        {
            board[square] = Some(piece);
        }
    };
    for _ in 0..rng.below(24) {
        let piece = b"PPPPNBRQppppnbrq"[rng.below(16)] as char;
        put(rng, piece);
    }
    let white = rng.below(2) == 0;
    // Prefer targets behind an enemy pawn so that many are valid.
    let (target_rank, pawn_rank, pawn) = if white { (5, 4, 'p') } else { (2, 3, 'P') };
    let files: Vec<_> = (0..8)
        .filter(|file| board[pawn_rank * 8 + file] == Some(pawn))
        .collect();
    let target = if !files.is_empty() && rng.below(3) > 0 {
        let file = files[rng.below(files.len())];
        // Offer a capturing pawn next to it.
        let neighbor = if rng.below(2) == 0 {
            file + 1
        } else {
            file.wrapping_sub(1)
        };
        if neighbor < 8 && board[pawn_rank * 8 + neighbor].is_none() {
            board[pawn_rank * 8 + neighbor] = Some(if white { 'P' } else { 'p' });
        }
        format!("{}{}", (b'a' + file as u8) as char, target_rank + 1)
    } else if rng.below(20) == 0 {
        format!(
            "{}{}",
            (b'a' + rng.below(8) as u8) as char,
            1 + rng.below(8)
        )
    } else {
        "-".to_owned()
    };
    let ranks: Vec<String> = board
        .chunks(8)
        .rev()
        .map(|rank| {
            let mut text = String::new();
            let mut empty = 0;
            for piece in rank.iter().chain([&Some('$')]) {
                match piece {
                    None => empty += 1,
                    Some(piece) => {
                        if empty > 0 {
                            text += &empty.to_string();
                            empty = 0;
                        }
                        text.push(*piece);
                    }
                }
            }
            text.trim_end_matches('$').to_owned()
        })
        .collect();
    let mut rights: String = "KQkq"
        .chars()
        .zip([(4, 7), (4, 0), (60, 63), (60, 56)])
        .filter(|(letter, (king, rook))| {
            let (k, r) = if letter.is_ascii_uppercase() {
                ('K', 'R')
            } else {
                ('k', 'r')
            };
            let valid = board[*king] == Some(k) && board[*rook] == Some(r);
            if valid {
                rng.below(4) > 0
            } else {
                rng.below(60) == 0
            }
        })
        .map(|(letter, _)| letter)
        .collect();
    if rights.is_empty() {
        rights.push('-');
    }
    let side = if white { 'w' } else { 'b' };
    format!(
        "{} {side} {rights} {target} {} {}",
        ranks.join("/"),
        rng.below(151),
        1 + rng.below(300)
    )
}

/// Compares acceptance of random positions, and behavior on accepted ones.
fn compare_random_positions(first_seed: u64, positions: usize) {
    let (mut compared, mut rejected, mut en_passant) = (0, 0, 0);
    let mut seed = first_seed;
    while compared < positions {
        let fen = random_fen(&mut Rng::new(seed));
        let context = Context {
            fen: &fen,
            moves: &[],
            seed,
        };
        seed += 1;
        let ours = Position::from_fen(&fen);
        if let Err(rinchess_core::FenError::InvalidPosition(
            rinchess_core::PositionError::ImpossibleMaterial(_),
        )) = ours
        {
            // Stricter than the reference as configured here, by design.
            continue;
        }
        let theirs = reference(&fen);
        context.check("validity", theirs.is_some(), ours.is_ok());
        let (Some(theirs), Ok(ours)) = (theirs, ours) else {
            rejected += 1;
            continue;
        };
        compare_positions(&context, &theirs, &ours);
        compare_successors(&context, &theirs, &ours);
        en_passant += usize::from(ours.legal_en_passant_target().is_some());
        compared += 1;
    }
    println!(
        "seeds {first_seed}..{seed}: {compared} accepted, {rejected} rejected, \
         {en_passant} with legal en passant"
    );
    assert!(rejected > 0 && en_passant > 0);
}

/// Every position within two plies of each curated edge case.
#[test]
fn curated_positions_match_to_depth_two() {
    fn walk(context: &Context, theirs: &Chess, ours: &mut Position, depth: u32) {
        compare_positions(context, theirs, ours);
        if depth == 0 {
            return;
        }
        for mv in theirs.legal_moves() {
            let mut next = theirs.clone();
            next.play_unchecked(mv);
            let uci = reference_uci(mv);
            let ours_mv = ours.parse_uci(&uci).unwrap();
            let undo = ours.make_legal_move(ours_mv);
            let moves = [context.moves, &[uci]].concat();
            walk(
                &Context {
                    moves: &moves,
                    ..*context
                },
                &next,
                ours,
                depth - 1,
            );
            ours.unmake_move(ours_mv, undo);
        }
    }
    for fen in SEEDS {
        let context = Context {
            fen,
            moves: &[],
            seed: 0,
        };
        walk(
            &context,
            &reference(fen).unwrap(),
            &mut common::position(fen),
            2,
        );
    }
}

/// Splits the work into independent tests, which run in parallel.
macro_rules! shards {
    ($($name:ident: $first_seed:expr;)*) => {$(
        mod $name {
            #[test]
            fn random_games() {
                super::compare_games($first_seed, 10_000);
            }

            #[test]
            fn random_positions() {
                super::compare_random_positions($first_seed, 10_000);
            }

            #[test]
            #[ignore = "extended: run in release mode"]
            fn extended_random_games() {
                super::compare_games($first_seed + 500_000_000, 250_000);
            }

            #[test]
            #[ignore = "extended: run in release mode"]
            fn extended_random_positions() {
                super::compare_random_positions($first_seed + 500_000_000, 500_000);
            }
        }
    )*};
}

shards! {
    shard_0: 0;
    shard_1: 1_000_000_000;
    shard_2: 2_000_000_000;
    shard_3: 3_000_000_000;
}
