//! Export of games in Portable Game Notation.

use crate::config::{ExperimentConfig, LimitConfig};
use crate::openings::INITIAL_FEN;
use crate::record::{EndClass, EndReason, GameRecord};
use rinchess_core::{Color, Game, Position};
use std::fmt::Write as _;

pub use rinchess_core::san;

/// Lines of the movetext are kept shorter than this, as the export format of
/// the standard demands.
const MAX_LINE_LENGTH: usize = 80;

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
