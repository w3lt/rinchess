//! Exported games read by an independent PGN parser with its own rules.

mod common;

use common::{DEFAULT_SUITE, TempDir, experiment, play};
use pgn_reader::{RawTag, Reader, SanPlus, Skip, Visitor};
use rinchess_arena::openings::OpeningSuite;
use rinchess_arena::pgn::san;
use rinchess_arena::report::{self, ExportFormat};
use rinchess_arena::rng::Rng;
use rinchess_core::Position;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, EnPassantMode, Position as _};
use std::collections::{BTreeMap, HashSet};
use std::ops::ControlFlow;
use std::path::Path;

/// Replays a game with `shakmaty` and compares every move's notation.
struct Replay;

struct Replayed {
    tags: BTreeMap<String, String>,
    position: Chess,
    moves: Vec<String>,
    outcome: Option<String>,
}

impl Visitor for Replay {
    type Tags = BTreeMap<String, String>;
    type Movetext = Replayed;
    type Output = Replayed;

    fn begin_tags(&mut self) -> ControlFlow<Self::Output, Self::Tags> {
        ControlFlow::Continue(BTreeMap::new())
    }

    fn tag(
        &mut self,
        tags: &mut Self::Tags,
        name: &[u8],
        value: RawTag<'_>,
    ) -> ControlFlow<Self::Output> {
        let name = String::from_utf8(name.to_vec()).unwrap();
        tags.insert(name, value.decode_utf8().unwrap().into_owned());
        ControlFlow::Continue(())
    }

    fn begin_movetext(&mut self, tags: Self::Tags) -> ControlFlow<Self::Output, Self::Movetext> {
        let position = match tags.get("FEN") {
            Some(fen) => {
                assert_eq!(tags["SetUp"], "1");
                let fen: Fen = fen.parse().unwrap();
                fen.into_position(CastlingMode::Standard).unwrap()
            }
            None => Chess::default(),
        };
        ControlFlow::Continue(Replayed {
            tags,
            position,
            moves: Vec::new(),
            outcome: None,
        })
    }

    fn san(&mut self, game: &mut Self::Movetext, written: SanPlus) -> ControlFlow<Self::Output> {
        let mv = written.san.to_move(&game.position).unwrap();
        // Exactly as this library would write it, suffix included.
        let expected = SanPlus::from_move(game.position.clone(), mv);
        assert_eq!(written.to_string(), expected.to_string());
        game.moves.push(UciMove::from_standard(mv).to_string());
        game.position.play_unchecked(mv);
        ControlFlow::Continue(())
    }

    fn begin_variation(&mut self, _: &mut Self::Movetext) -> ControlFlow<Self::Output, Skip> {
        panic!("no variations are exported")
    }

    fn outcome(
        &mut self,
        game: &mut Self::Movetext,
        outcome: pgn_reader::Outcome,
    ) -> ControlFlow<Self::Output> {
        game.outcome = Some(outcome.to_string());
        ControlFlow::Continue(())
    }

    fn end_game(&mut self, game: Self::Movetext) -> Self::Output {
        game
    }
}

#[test]
fn exported_games_are_replayed_by_an_independent_implementation() {
    let directory = TempDir::new();
    let suite = directory.path("suite.toml");
    std::fs::write(
        &suite,
        "schema_version = 1\nname = \"t\"\n\
         [[opening]]\nid = \"moves\"\nname = \"Moves\"\nmoves = \"e2e4 e7e5\"\n\
         [[opening]]\nid = \"white\"\nname = \"White\"\n\
         fen = \"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 3 17\"\n\
         [[opening]]\nid = \"black\"\nname = \"Black\"\n\
         fen = \"n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 30\"\n\
         [[opening]]\nid = \"both\"\nname = \"Both\"\n\
         fen = \"n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1\"\nmoves = \"g2h1q b7c8q\"\n",
    )
    .unwrap();
    let experiment = experiment(
        &format!(
            "[tournament]\nformat = \"self-play\"\ngames = 200\nmax_plies = 150\nconcurrency = 2\n\
         [openings]\npath = \"{}\"\nselection = \"random\"\nreplacement = true\n\
         [limits]\ntype = \"depth\"\ndepth = 1\n\
         [[engines]]\nname = \"Random \"\ntype = \"random\"\n",
            suite.display()
        )
        .replace("Random ", "Random"),
    );
    let outcome = play(&experiment, &directory.path("r"), 2).unwrap();
    let mut text = Vec::new();
    report::export(&outcome.store, ExportFormat::Pgn, &mut text).unwrap();
    assert!(
        String::from_utf8_lossy(&text)
            .lines()
            .all(|line| line.len() < 80 || line.starts_with('['))
    );

    let games: Vec<Replayed> = Reader::new(&text[..])
        .read_games(&mut Replay)
        .map(Result::unwrap)
        .collect();
    let records = outcome.records();
    assert_eq!(games.len(), records.len());
    let mut notations = HashSet::new();
    for (game, record) in games.iter().zip(&records) {
        for tag in ["Event", "Site", "Date", "Round", "White", "Black", "Result"] {
            assert!(game.tags.contains_key(tag), "{tag}");
        }
        assert_eq!(game.tags["GameId"], record.game_id);
        assert_eq!(game.outcome.as_deref(), Some(record.result.as_str()));
        assert_eq!(game.tags["Result"], record.result.as_str());
        let moves = format!("{} {}", record.opening_moves, record.moves);
        assert_eq!(game.moves, moves.split_whitespace().collect::<Vec<_>>());
        assert_eq!(game.tags["PlyCount"], game.moves.len().to_string());
        let fen = Fen::from_position(&game.position, EnPassantMode::Always).to_string();
        assert_eq!(fen, record.replay().unwrap().position().to_fen());
        notations.insert(record.opening_id.clone());
    }
    assert_eq!(notations.len(), 4, "every kind of opening was used");
}

#[test]
fn notation_agrees_in_many_positions() {
    // Random games from positions with castling, promotions, and many pieces of
    // the same kind.
    let starts = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1",
        "8/p1p1p1p1/8/1P1P1P1P/1p1p1p1p/8/P1P1P1P1/K6k w - - 0 1",
        "k7/8/2N1N3/1N3N2/8/1N3N2/2N1N3/K7 w - - 0 1",
    ];
    let mut rng = Rng::new(12);
    let mut compared = 0;
    for start in starts.iter().cycle().take(120) {
        let mut position = Position::from_fen(start).unwrap();
        for _ in 0..80 {
            let moves = position.legal_moves();
            if moves.is_empty() {
                break;
            }
            let fen: Fen = position.to_fen().parse().unwrap();
            let other: Chess = fen.into_position(CastlingMode::Standard).unwrap();
            for &mv in &moves {
                let uci: UciMove = mv.to_string().parse().unwrap();
                let expected = SanPlus::from_move(other.clone(), uci.to_move(&other).unwrap());
                assert_eq!(
                    san(&position, mv),
                    expected.to_string(),
                    "{}",
                    position.to_fen()
                );
                compared += 1;
            }
            let mv = moves[rng.below(moves.len())];
            let _ = position.make_move(mv).unwrap();
        }
    }
    assert!(compared > 100_000, "{compared}");
}

#[test]
fn the_default_suite_is_valid_for_an_independent_implementation() {
    let suite = OpeningSuite::load(Path::new(DEFAULT_SUITE)).unwrap();
    assert!(suite.openings.len() >= 30);
    assert_eq!(
        suite.warnings,
        Vec::<String>::new(),
        "all positions are distinct"
    );
    let mut categories: BTreeMap<&str, u32> = BTreeMap::new();
    for opening in &suite.openings {
        *categories
            .entry(opening.category.as_deref().unwrap())
            .or_default() += 1;
        let mut position = Chess::default();
        for mv in opening.moves.split_whitespace() {
            let mv = mv.parse::<UciMove>().unwrap().to_move(&position).unwrap();
            position.play_unchecked(mv);
        }
        assert!(!position.is_game_over());
        let fen = Fen::from_position(&position, EnPassantMode::Always).to_string();
        assert_eq!(fen, opening.game().unwrap().position().to_fen());
    }
    let expected = [
        "closed",
        "flank",
        "gambit",
        "indian",
        "open",
        "quiet",
        "semi-open",
        "tactical",
    ];
    assert!(categories.keys().eq(&expected));
    assert!(
        categories.values().all(|&count| count >= 5),
        "{categories:?}"
    );
}
