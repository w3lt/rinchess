//! The collection of benchmark positions.

use rinchess_core::{Game, Position};
use std::path::Path;

/// A benchmark position with a permanent identifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BenchmarkPosition {
    pub(crate) id: String,
    pub(crate) category: String,
    pub(crate) fen: String,
    pub(crate) provenance: String,
}

impl BenchmarkPosition {
    pub(crate) fn game(&self) -> Game {
        Game::from_position(Position::from_fen(&self.fen).expect("checked when loading"))
    }
}

/// Reads and checks a collection.
pub(crate) fn load(path: &Path) -> Result<Vec<BenchmarkPosition>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    parse(&text)
}

/// Parses `id; category; FEN; provenance` lines. Empty lines and lines starting
/// with `#` are ignored.
fn parse(text: &str) -> Result<Vec<BenchmarkPosition>, String> {
    let mut positions: Vec<BenchmarkPosition> = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let fail = |message: String| format!("line {}: {message}", index + 1);
        let fields: Vec<_> = line.splitn(4, ';').map(str::trim).collect();
        let [id, category, fen, provenance] = fields[..] else {
            return Err(fail(
                "expected four fields separated by semicolons".to_owned(),
            ));
        };
        let position = Position::from_fen(fen).map_err(|error| fail(error.to_string()))?;
        if Game::from_position(position).termination().is_some() {
            return Err(fail(format!("the game is over in {id}")));
        }
        if positions.iter().any(|position| position.id == id) {
            return Err(fail(format!("duplicate identifier {id}")));
        }
        positions.push(BenchmarkPosition {
            id: id.to_owned(),
            category: category.to_owned(),
            fen: fen.to_owned(),
            provenance: provenance.to_owned(),
        });
    }
    Ok(positions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn research() -> Vec<BenchmarkPosition> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../benchmarks/positions/research.txt"
        );
        load(Path::new(path)).unwrap()
    }

    #[test]
    fn the_collection_covers_all_categories() {
        let positions = research();
        assert!(positions.len() >= 30);
        let categories: BTreeSet<_> = positions.iter().map(|p| p.category.as_str()).collect();
        let expected = [
            "closed-middlegame",
            "high-branching",
            "king-attack",
            "limited-moves",
            "open-middlegame",
            "pawn-endgame",
            "promotion",
            "queen-endgame",
            "quiet",
            "rook-endgame",
            "start",
            "tactical",
            "zugzwang",
        ];
        assert_eq!(categories, BTreeSet::from(expected));
    }

    #[test]
    fn positions_match_their_provenance_and_category() {
        for position in research() {
            let game = position.game();
            assert_eq!(game.position().to_fen(), position.fen, "{}", position.id);
            if let Some(moves) = position.provenance.strip_prefix("moves:") {
                let mut replay = Game::new();
                for mv in moves.split_whitespace() {
                    replay.play_uci(mv).unwrap();
                }
                assert_eq!(replay.position().to_fen(), position.fen, "{}", position.id);
            }
            let count = game.position().legal_move_count();
            match position.category.as_str() {
                "limited-moves" => assert!(count <= 3, "{}", position.id),
                "high-branching" => assert!(count >= 43, "{}", position.id),
                _ => {}
            }
        }
    }

    #[test]
    fn malformed_collections_are_rejected() {
        let good = "a; start; 4k3/8/8/8/8/8/4P3/4K3 w - - 0 1; composed";
        assert_eq!(parse(good).unwrap().len(), 1);
        assert!(
            parse(&format!("{good}\n{good}"))
                .unwrap_err()
                .contains("duplicate")
        );
        assert!(parse("a; start").is_err());
        assert!(parse("a; start; nonsense; composed").is_err());
        assert!(parse("a; start; 4k3/8/8/8/8/8/8/4K3 w - - 0 1; dead").is_err());
    }
}
