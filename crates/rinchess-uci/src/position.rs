//! The meaning of `position`.

use rinchess_core::{Game, PlayError, Position};

/// Sets up a game from the arguments of `position`. Without a FEN it is the
/// starting position. The game keeps the history of the moves.
///
/// # Errors
///
/// Fails as a whole if the position or any move is illegal.
pub fn set_up(fen: Option<&str>, moves: &[String]) -> Result<Game, String> {
    let mut game = match fen {
        None => Game::new(),
        Some(fen) => Game::from_position(Position::from_fen(fen).map_err(|e| e.to_string())?),
    };
    for text in moves {
        match game.play_uci(text) {
            Ok(_) => {}
            // GUIs need not know every rule that ends a game. If one continues
            // after an automatic draw, follow it from the current position.
            Err(PlayError::GameOver(reason)) => {
                eprintln!("{reason}, but the game continues");
                let mut position = game.position().clone();
                let mv = position
                    .parse_uci(text)
                    .map_err(|error| format!("{text}: {error}"))?;
                let _ = position.make_legal_move(mv);
                game = Game::from_position(position);
            }
            Err(error) => return Err(format!("{text}: {error}")),
        }
    }
    Ok(game)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moves(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn games_keep_their_history() {
        let game = set_up(None, &moves("g1f3 g8f6 f3g1 f6g8")).unwrap();
        assert_eq!(game.repetition_count(), 2);
    }

    #[test]
    fn bad_positions_are_rejected() {
        assert!(set_up(None, &moves("e2e5")).is_err());
        assert!(set_up(Some("nonsense"), &[]).is_err());
        assert!(set_up(Some("8/8/8/8/8/8/8/8 w - - 0 1"), &[]).is_err());
    }

    #[test]
    fn play_can_continue_after_an_automatic_draw() {
        let dead = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";
        let game = set_up(Some(dead), &moves("e1e2 e8e7")).unwrap();
        assert_eq!(game.position().to_fen(), "8/4k3/8/8/8/8/4K3/8 w - - 2 2");
        assert!(set_up(Some(dead), &moves("e1e3")).is_err());
    }
}
