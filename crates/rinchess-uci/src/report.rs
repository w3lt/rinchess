//! Formatting of search results as UCI messages.

use rinchess_core::DrawClaim;
use rinchess_search::{Decision, Iteration, Score, ScoreValue};

/// Formats a score. The protocol counts mates in moves of the mating side, not
/// in plies, with a negative number if the engine is mated.
pub(crate) fn score(score: Score) -> String {
    match score.value() {
        ScoreValue::Centipawns(value) => format!("cp {value}"),
        ScoreValue::MateIn(plies) => format!("mate {}", plies.div_ceil(2)),
        ScoreValue::MatedIn(0) => "mate 0".to_owned(),
        ScoreValue::MatedIn(plies) => format!("mate -{}", plies.div_ceil(2)),
    }
}

/// Formats the progress report for a completed iteration.
pub(crate) fn iteration(iteration: &Iteration) -> String {
    let mut line = format!(
        "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} time {}",
        iteration.depth,
        iteration.stats.selective_depth,
        score(iteration.score),
        iteration.stats.total_nodes(),
        iteration.nodes_per_second(),
        iteration.hash_permille,
        iteration.elapsed.as_millis(),
    );
    if !iteration.principal_variation.is_empty() {
        line += &format!(" pv {}", iteration.principal_variation);
    }
    line
}

/// Tells the user about a draw claim, which the protocol cannot express.
pub(crate) fn claim(decision: Decision) -> Option<String> {
    let name = |claim| match claim {
        DrawClaim::ThreefoldRepetition => "threefold repetition",
        DrawClaim::FiftyMoveRule => "the fifty-move rule",
    };
    match decision {
        Decision::Play(_) => None,
        Decision::ClaimDraw(claim) => Some(format!(
            "info string a draw can be claimed by {}",
            name(claim)
        )),
        Decision::ClaimDrawWith(claim, mv) => Some(format!(
            "info string a draw can be claimed with {mv} by {}",
            name(claim)
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mates_are_counted_in_moves() {
        for (value, text) in [
            (Score::mate_in(1), "mate 1"),
            (Score::mate_in(3), "mate 2"),
            (Score::mate_in(5), "mate 3"),
            (Score::mated_in(0), "mate 0"),
            (Score::mated_in(2), "mate -1"),
            (Score::mated_in(4), "mate -2"),
            (Score::centipawns(-31), "cp -31"),
        ] {
            assert_eq!(score(value), text);
        }
    }
}
