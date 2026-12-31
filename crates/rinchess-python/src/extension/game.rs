//! Single games with the rules of the core.

use super::errors::value_error;
use pyo3::prelude::*;
use rinchess_core::{DrawClaim, Position};

/// One game with the rules of the core, for tests and comparisons.
#[pyclass(module = "rinchess_rl._native")]
pub(super) struct Game(rinchess_core::Game);

#[pymethods]
impl Game {
    #[new]
    #[pyo3(signature = (fen=None))]
    fn new(fen: Option<&str>) -> PyResult<Self> {
        Ok(Self(match fen {
            Some(fen) => {
                let position = Position::from_fen(fen).map_err(value_error)?;
                rinchess_core::Game::from_position(position)
            }
            None => rinchess_core::Game::new(),
        }))
    }

    fn play(&mut self, uci: &str) -> PyResult<()> {
        self.0.play_uci(uci).map(|_| ()).map_err(value_error)
    }

    fn legal_moves(&self) -> Vec<String> {
        let moves = self.0.position().legal_moves();
        moves.iter().map(ToString::to_string).collect()
    }

    fn fen(&self) -> String {
        self.0.position().to_fen()
    }

    fn repetition_count(&self) -> usize {
        self.0.repetition_count()
    }

    /// Whether a draw can be claimed, now or by declaring a move.
    #[pyo3(signature = (rule, uci=None))]
    fn can_claim(&self, rule: &str, uci: Option<&str>) -> PyResult<bool> {
        let claim = match rule {
            "threefold-repetition" => DrawClaim::ThreefoldRepetition,
            "fifty-move-rule" => DrawClaim::FiftyMoveRule,
            _ => return Err(value_error(format!("unknown rule {rule:?}"))),
        };
        Ok(match uci {
            Some(uci) => {
                let mv = self.0.position().parse_uci(uci).map_err(value_error)?;
                self.0.can_claim_draw_with(claim, mv)
            }
            None => self.0.can_claim_draw(claim),
        })
    }

    /// Whether the game is over without a claim.
    fn is_over(&self) -> bool {
        self.0.termination().is_some()
    }

    fn is_checkmate(&self) -> bool {
        self.0.position().is_checkmate()
    }
}

/// The notation of a move, whether it captures and gives check, and whether any
/// legal move of its position would have.
pub(super) type DescribedMove = (String, bool, bool, bool, bool);

/// Plays moves in UCI notation from the initial position, and describes each of
/// them. Also returns the FEN of the last position.
#[pyfunction]
pub(super) fn describe_moves(
    py: Python<'_>,
    moves: Vec<String>,
) -> PyResult<(Vec<DescribedMove>, String)> {
    let gives_check = |position: &Position, mv| {
        let mut next = position.clone();
        let _ = next.make_legal_move(mv);
        next.is_check()
    };
    py.detach(|| {
        let mut game = rinchess_core::Game::new();
        let mut found = Vec::with_capacity(moves.len());
        for (ply, text) in moves.iter().enumerate() {
            let position = game.position().clone();
            let mv = game
                .play_uci(text)
                .map_err(|error| value_error(format!("ply {ply}, {text:?}: {error}")))?;
            let legal = position.legal_moves();
            found.push((
                rinchess_core::san(&position, mv),
                mv.is_capture(),
                game.position().is_check(),
                legal.iter().any(|other| other.is_capture()),
                legal.iter().any(|&other| gives_check(&position, other)),
            ));
        }
        Ok((found, game.position().to_fen()))
    })
}
