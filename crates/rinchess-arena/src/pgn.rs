//! Export of games in Portable Game Notation.

use crate::config::{ExperimentConfig, LimitConfig};
use crate::openings::INITIAL_FEN;
use crate::record::{EndClass, EndReason, GameRecord};
use rinchess_core::{Color, Game, Move, PieceType, Position, Square};
use std::fmt::Write as _;

/// Lines of the movetext are kept shorter than this, as the export format of
/// the standard demands.
const MAX_LINE_LENGTH: usize = 80;

/// Returns a legal move in Standard Algebraic Notation.
///
/// Which moves are legal, and thus which need to be told apart, comes from the
/// move generator of the core.
pub fn san(position: &Position, mv: Move) -> String {
    let mut text = String::new();
    let piece = position.piece_at(mv.from()).map(|piece| piece.piece_type);
    if mv.is_castling() {
        text += if mv.to().file() > mv.from().file() {
            "O-O"
        } else {
            "O-O-O"
        };
    } else {
        match piece {
            Some(PieceType::Pawn) | None => {
                if mv.is_capture() {
                    let _ = write!(text, "{}", mv.from().file());
                }
            }
            Some(piece) => {
                text.push(piece.to_char().to_ascii_uppercase());
                text += &disambiguation(position, mv, piece);
            }
        }
        if mv.is_capture() {
            text.push('x');
        }
        let _ = write!(text, "{}", mv.to());
        if let Some(promotion) = mv.promotion() {
            text.push('=');
            text.push(promotion.piece_type().to_char().to_ascii_uppercase());
        }
    }
    let mut next = position.clone();
    let _ = next.make_legal_move(mv);
    if next.is_checkmate() {
        text.push('#');
    } else if next.is_check() {
        text.push('+');
    }
    text
}

/// Returns the file, the rank, or both of the origin, whichever is needed first
/// to exclude all other pieces of the same kind.
fn disambiguation(position: &Position, mv: Move, piece: PieceType) -> String {
    let moves = position.legal_moves();
    let others: Vec<Square> = moves
        .iter()
        .filter(|other| other.to() == mv.to() && other.from() != mv.from())
        .map(|other| other.from())
        .filter(|&from| {
            position
                .piece_at(from)
                .is_some_and(|other| other.piece_type == piece)
        })
        .collect();
    let from = mv.from();
    if others.is_empty() {
        String::new()
    } else if others.iter().all(|other| other.file() != from.file()) {
        from.file().to_string()
    } else if others.iter().all(|other| other.rank() != from.rank()) {
        from.rank().to_string()
    } else {
        from.to_string()
    }
}

/// Returns a game in PGN, followed by an empty line.
///
/// # Errors
///
/// Fails if the record cannot be replayed.
pub fn export(record: &GameRecord, config: &ExperimentConfig) -> Result<String, String> {
    let game = record.replay()?;
    let opening = record.opening();
    let mut start = opening;
    start.moves.clear();
    let start = start.game()?.position().clone();

    let mut text = String::new();
    let mut tag = |name: &str, value: &str| {
        let value = value.replace('\\', "\\\\").replace('"', "\\\"");
        let _ = writeln!(text, "[{name} \"{value}\"]");
    };
    let (date, time) = record
        .started_at
        .split_once('T')
        .unwrap_or(("????-??-??", ""));
    let date = date.replace('-', ".");
    let limits = |color| {
        let name = &record.side(color).engine;
        let engine = config.engines.iter().find(|engine| engine.name() == name);
        engine.map_or(config.limits, |engine| config.limits_of(engine))
    };
    let (white, black) = (limits(Color::White), limits(Color::Black));
    tag("Event", &record.experiment_id);
    tag("Site", "?");
    tag("Date", &date);
    tag("Round", &record.round.to_string());
    tag("White", &record.white.engine);
    tag("Black", &record.black.engine);
    tag("Result", record.result.as_str());
    tag("UTCDate", &date);
    tag("UTCTime", time.trim_end_matches('Z'));
    tag("WhiteType", "program");
    tag("BlackType", "program");
    if record.initial_fen != INITIAL_FEN {
        tag("SetUp", "1");
        tag("FEN", &record.initial_fen);
    }
    tag(
        "TimeControl",
        &if white == black {
            time_control(white)
        } else {
            "?".to_owned()
        },
    );
    tag("Termination", termination(record.reason));
    tag("PlyCount", &game.moves().len().to_string());
    // Not part of the standard, which permits further tags.
    tag("TerminationReason", record.reason.as_str());
    tag("WhiteBudget", &white.to_string());
    tag("BlackBudget", &black.to_string());
    tag("GameId", &record.game_id);
    if let Some(pair) = &record.pair_id {
        tag("PairId", pair);
    }
    tag("OpeningId", &record.opening_id);
    text.push('\n');

    let mut line = 0;
    for token in movetext(start, &game)
        .iter()
        .map(String::as_str)
        .chain([record.result.as_str()])
    {
        if line > 0 {
            if line + 1 + token.len() >= MAX_LINE_LENGTH {
                text.push('\n');
                line = 0;
            } else {
                text.push(' ');
                line += 1;
            }
        }
        text += token;
        line += token.len();
    }
    text += "\n\n";
    Ok(text)
}

/// Returns move numbers and moves as separate tokens.
fn movetext(mut position: Position, game: &Game) -> Vec<String> {
    let mut tokens = Vec::new();
    for (index, mv) in game.moves().enumerate() {
        let number = position.fullmove_number();
        match position.side_to_move() {
            Color::White => tokens.push(format!("{number}.")),
            Color::Black if index == 0 => tokens.push(format!("{number}...")),
            Color::Black => {}
        }
        tokens.push(san(&position, mv));
        let _ = position.make_legal_move(mv);
    }
    tokens
}

/// Returns the time control in seconds, or `-` if there is none.
fn time_control(limits: LimitConfig) -> String {
    let seconds = |millis: u64| (millis as f64 / 1_000.0).to_string();
    match limits {
        LimitConfig::Depth { .. } | LimitConfig::Nodes { .. } => "-".to_owned(),
        LimitConfig::Movetime { movetime_ms } => format!("1/{}", seconds(movetime_ms)),
        LimitConfig::Clock {
            initial_time_ms,
            increment_ms: 0,
        } => seconds(initial_time_ms),
        LimitConfig::Clock {
            initial_time_ms,
            increment_ms,
        } => {
            format!("{}+{}", seconds(initial_time_ms), seconds(increment_ms))
        }
    }
}

/// Returns one of the values that the standard defines.
const fn termination(reason: EndReason) -> &'static str {
    match (reason, reason.class()) {
        (EndReason::TimeForfeit, _) => "time forfeit",
        (EndReason::IllegalMove, _) => "rules infraction",
        (_, EndClass::EngineFailure) => "abandoned",
        (_, EndClass::CutOff) => "unterminated",
        _ => "normal",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn notation(fen: &str, uci: &str) -> String {
        let position = Position::from_fen(fen).unwrap();
        san(&position, position.parse_uci(uci).unwrap())
    }

    #[test]
    fn moves_are_written_correctly() {
        for (fen, uci, expected) in [
            (INITIAL_FEN, "e2e4", "e4"),
            (INITIAL_FEN, "g1f3", "Nf3"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", "O-O"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1", "O-O-O"),
            ("5k2/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", "O-O+"),
            (
                "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                "e5f6",
                "exf6",
            ),
            ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q", "axb8=Q+"),
            ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n", "a8=N"),
            ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8", "Ra8#"),
            // Two knights on different files, on one file, and three of them.
            ("4k3/8/8/8/8/8/8/1N1K1N2 w - - 0 1", "b1d2", "Nbd2"),
            ("4k3/8/8/1N6/8/8/8/1N1K4 w - - 0 1", "b1a3", "N1a3"),
            ("4k3/8/8/8/1N3N2/8/8/1N1K4 w - - 0 1", "b4d3", "Nbd3"),
            ("6k1/8/8/8/Q6Q/8/8/K6Q w - - 0 1", "h4e4", "Qh4e4"),
            // The other knight is pinned and cannot go there.
            ("4k3/8/8/8/1b6/2N5/8/4K1N1 w - - 0 1", "g1e2", "Ne2"),
        ] {
            assert_eq!(notation(fen, uci), expected, "{fen} {uci}");
        }
    }

    #[test]
    fn time_controls_are_in_seconds() {
        let clock = |initial_time_ms, increment_ms| LimitConfig::Clock {
            initial_time_ms,
            increment_ms,
        };
        assert_eq!(time_control(clock(10_000, 100)), "10+0.1");
        assert_eq!(time_control(clock(60_000, 0)), "60");
        assert_eq!(
            time_control(LimitConfig::Movetime { movetime_ms: 50 }),
            "1/0.05"
        );
        assert_eq!(time_control(LimitConfig::Depth { depth: 3 }), "-");
    }
}
