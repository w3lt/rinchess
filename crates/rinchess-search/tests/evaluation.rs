//! Static evaluation.

mod common;

use common::*;
use rinchess_core::{Color, Position};
use rinchess_search::{
    ClassicalEvaluator, Evaluator, MaterialEvaluator, Score, StandardEvaluator, Tapered, Term,
};

/// Swaps the colors and turns the board around, which describes the same
/// position from the other side.
fn swap_colors(fen: &str) -> String {
    let fields: Vec<_> = fen.split(' ').collect();
    let swap_case = |text: &str| -> String {
        text.chars()
            .map(|c| {
                if c.is_ascii_lowercase() {
                    c.to_ascii_uppercase()
                } else {
                    c.to_ascii_lowercase()
                }
            })
            .collect()
    };
    let board: Vec<_> = fields[0].split('/').rev().map(swap_case).collect();
    let side = if fields[1] == "w" { "b" } else { "w" };
    let mut castling: Vec<char> = swap_case(fields[2]).chars().collect();
    castling.sort_unstable();
    let castling: String = castling.into_iter().collect();
    let en_passant = fields[3]
        .replace('3', "x")
        .replace('6', "3")
        .replace('x', "6");
    format!(
        "{} {side} {castling} {en_passant} {} {}",
        board.join("/"),
        fields[4],
        fields[5]
    )
}

/// Mirrors the board left to right. Castling rights have no mirror image.
fn mirror_files(fen: &str) -> String {
    let fields: Vec<_> = fen.split(' ').collect();
    let board: Vec<String> = fields[0]
        .split('/')
        .map(|rank| rank.chars().rev().collect())
        .collect();
    format!("{} {} - - 0 1", board.join("/"), fields[1])
}

fn sample() -> Vec<Position> {
    let mut rng = Rng(5);
    let starts = MIDDLEGAMES.iter().chain(ENDGAMES);
    starts
        .flat_map(|fen| {
            (0..60)
                .map(|_| {
                    let plies = rng.below(80);
                    random_game(fen, plies, &mut rng).position().clone()
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn evaluation_is_symmetric() {
    let classical = ClassicalEvaluator::default();
    let material = MaterialEvaluator::default();
    for original in sample() {
        let fen = original.to_fen();
        for image in [swap_colors(&fen), mirror_files(&fen)] {
            let image = position(&image);
            assert_eq!(
                classical.evaluate(&original),
                classical.evaluate(&image),
                "{fen}"
            );
            assert_eq!(
                material.evaluate(&original),
                material.evaluate(&image),
                "{fen}"
            );
        }
        let swapped = classical.breakdown(&position(&swap_colors(&fen)));
        let breakdown = classical.breakdown(&original);
        for term in Term::ALL {
            assert_eq!(breakdown.get(term), -swapped.get(term), "{fen} {term:?}");
        }
    }
}

#[test]
fn evaluations_are_ordinary_scores_and_equal_their_breakdown() {
    let evaluator = ClassicalEvaluator::default();
    for position in sample() {
        let score = evaluator.evaluate(&position);
        assert!(!score.is_mate());
        let breakdown = evaluator.breakdown(&position);
        let sum: i32 = Term::ALL.iter().map(|&term| breakdown.get(term)).sum();
        assert_eq!(breakdown.total(), sum);
        let relative = match position.side_to_move() {
            Color::White => sum,
            Color::Black => -sum,
        };
        assert_eq!(score, Score::centipawns(relative));
        assert_eq!(score, evaluator.evaluate(&position));
    }
}

#[test]
fn evaluation_ignores_the_move_counters() {
    let evaluator = ClassicalEvaluator::default();
    assert_eq!(
        evaluator.evaluate(&position("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")),
        evaluator.evaluate(&position("4k3/8/8/8/8/8/4P3/4K3 w - - 90 99")),
    );
}

#[test]
fn extreme_material_stays_in_range() {
    let fen = "QQQQQQQQ/Q7/8/8/8/k7/8/K7 w - - 0 1";
    let mut evaluator = MaterialEvaluator::default();
    // Nine queens attack the king, so only a legal arrangement is evaluated.
    if let Ok(position) = Position::from_fen(fen) {
        assert!(!evaluator.evaluate(&position).is_mate());
    }
    evaluator.values.queen = 1_000_000;
    let position = position("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1");
    assert_eq!(evaluator.evaluate(&position), Score::MAX_EVALUATION);
}

#[test]
fn material_uses_the_conventional_values() {
    for (white, value) in [("P", 100), ("N", 320), ("B", 330), ("R", 500), ("Q", 900)] {
        for (side, sign) in [("w", 1), ("b", -1)] {
            let fen = format!("k7/8/8/8/2{white}5/8/8/7K {side} - - 0 1");
            let Ok(position) = Position::from_fen(&fen) else {
                continue; // The queen would give check.
            };
            let expected = Score::centipawns(sign * value);
            assert_eq!(MaterialEvaluator::default().evaluate(&position), expected);
        }
    }
    let mut evaluator = MaterialEvaluator::default();
    evaluator.values.pawn = 90;
    let position = position("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1");
    assert_eq!(evaluator.evaluate(&position), Score::centipawns(90));
}

/// Returns one term from White's point of view.
fn term(term: Term, fen: &str) -> Tapered {
    ClassicalEvaluator::default()
        .breakdown(&position(fen))
        .tapered(term)
}

#[test]
fn bishop_pair() {
    let weight = ClassicalEvaluator::default().weights.bishop_pair;
    let value = |fen| term(Term::BishopPair, fen);
    assert_eq!(value("4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1"), weight);
    assert_eq!(value("4k3/8/8/8/8/8/8/2B1K3 w - - 0 1"), Tapered::default());
    assert_eq!(value("2b1kb2/8/8/8/8/8/8/4K3 w - - 0 1"), weight * -1);
}

#[test]
fn passed_pawns() {
    let weights = ClassicalEvaluator::default().weights.passed_pawn;
    let value = |fen| term(Term::PassedPawns, fen);
    assert_eq!(value("4k3/8/8/3P4/8/8/8/4K3 w - - 0 1"), weights[4]);
    assert_eq!(value("4k3/8/8/8/3p4/8/8/4K3 w - - 0 1"), weights[4] * -1);
    // Stopped on its own file or a neighboring one, but not from behind.
    assert_eq!(value("4k3/3p4/8/3P4/8/8/8/4K3 w - - 0 1"), weights[0]);
    assert_eq!(value("4k3/4p3/8/3P4/8/8/8/4K3 w - - 0 1"), weights[0]);
    let behind = value("4k3/8/8/3P4/4p3/8/8/4K3 w - - 0 1");
    assert_eq!(behind, weights[4] - weights[4]);
    // Of two doubled pawns only the front one counts.
    assert_eq!(value("4k3/8/8/3P4/3P4/8/8/4K3 w - - 0 1"), weights[4]);
    // Opposite edges of the board are not neighbors.
    assert_eq!(
        value("4k3/7p/8/8/P7/8/8/4K3 w - - 0 1"),
        weights[3] - weights[1]
    );
}

#[test]
fn isolated_and_doubled_pawns() {
    let weights = ClassicalEvaluator::default().weights;
    let isolated = |fen| term(Term::IsolatedPawns, fen);
    let doubled = |fen| term(Term::DoubledPawns, fen);
    let fen = "4k3/8/8/8/3P4/P2P4/P7/4K3 w - - 0 1";
    assert_eq!(isolated(fen), weights.isolated_pawn * 4);
    assert_eq!(doubled(fen), weights.doubled_pawn * 2);
    let chain = "4k3/8/8/8/3P4/2P5/1P6/4K3 w - - 0 1";
    assert_eq!(isolated(chain), Tapered::default());
    assert_eq!(doubled(chain), Tapered::default());
    let edges = "4k3/8/8/8/8/8/P6P/4K3 w - - 0 1";
    assert_eq!(isolated(edges), weights.isolated_pawn * 2);
}

#[test]
fn mobility_counts_available_squares() {
    let weights = ClassicalEvaluator::default().weights;
    let weight = weights.mobility[1];
    let baseline = weights.mobility_baseline[1];
    let value = |fen| term(Term::Mobility, fen);
    assert_eq!(
        value("4k3/8/8/8/3N4/8/8/4K3 w - - 0 1"),
        weight * (8 - baseline)
    );
    assert_eq!(
        value("4k3/8/8/8/8/8/8/N3K3 w - - 0 1"),
        weight * (2 - baseline)
    );
    // The pawn on d7 covers c6 and e6.
    assert_eq!(
        value("4k3/3p4/8/8/3N4/8/8/4K3 w - - 0 1"),
        weight * (6 - baseline)
    );
    // Own pieces block b3 and f5.
    assert_eq!(
        value("4k3/8/8/5P2/3N4/1P6/8/4K3 w - - 0 1"),
        weight * (6 - baseline)
    );
}

#[test]
fn king_safety() {
    let weights = ClassicalEvaluator::default().weights;
    let value = |fen| term(Term::KingSafety, fen);
    // Black's king has no pawns and White's has all three.
    let shield = weights.missing_shield_pawn;
    assert_eq!(value("6k1/8/8/8/8/8/5PPP/6K1 w - - 0 1"), shield * -3);
    // Advanced by one square a pawn still helps, by two it does not.
    assert_eq!(value("6k1/8/8/8/8/6P1/5P1P/6K1 w - - 0 1"), shield * -3);
    assert_eq!(value("6k1/8/8/8/6P1/8/5P1P/6K1 w - - 0 1"), shield * -2);
    // A king on the edge has only two files to cover.
    assert_eq!(value("7k/8/8/8/8/8/6PP/7K w - - 0 1"), shield * -2);

    // A rook and a knight next to the king weigh more than one of them.
    let penalties = weights.king_attack_penalty;
    let attack = |fen| value(fen).middlegame;
    let quiet = attack("6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1");
    let rook = attack("6k1/5ppp/8/5R2/8/8/5PPP/6K1 w - - 0 1");
    let both = attack("6k1/5ppp/8/4NR2/8/8/5PPP/6K1 w - - 0 1");
    assert_eq!(quiet, 0);
    assert_eq!(rook, -penalties[3]);
    assert_eq!(both, -penalties[5]);
}

#[test]
fn piece_squares_follow_their_purpose() {
    let value = |fen| term(Term::PieceSquares, fen);
    let central = value("4k3/8/8/8/3N4/8/8/4K3 w - - 0 1");
    let corner = value("4k3/8/8/8/8/8/8/N3K3 w - - 0 1");
    assert!(central.middlegame > corner.middlegame);
    let sheltered = value("4k3/8/8/8/8/8/8/6K1 w - - 0 1");
    let exposed = value("4k3/8/8/8/3K4/8/8/8 w - - 0 1");
    assert!(sheltered.middlegame > exposed.middlegame);
    assert!(sheltered.endgame < exposed.endgame);
}

#[test]
fn interpolation() {
    let value = Tapered::new(100, -20);
    assert_eq!(value.interpolate(24), 100);
    assert_eq!(value.interpolate(0), -20);
    assert_eq!(value.interpolate(12), 40);
    assert_eq!((value * -1).interpolate(7), -value.interpolate(7));

    let phase = |fen| {
        ClassicalEvaluator::default()
            .breakdown(&position(fen))
            .phase()
    };
    assert_eq!(phase(START), 24);
    assert_eq!(phase("4k3/pppp4/8/8/8/8/8/4K3 w - - 0 1"), 0);
    assert_eq!(phase("4k3/8/8/8/8/8/8/Q3K2R w - - 0 1"), 6);
    // Promoted pieces cannot push the phase beyond the middlegame.
    assert_eq!(phase("qqqqk3/8/8/8/8/8/8/3QKQQQ w - - 0 1"), 24);
}

#[test]
fn terms_can_be_switched_individually() {
    let full = ClassicalEvaluator::default();
    for original in sample().iter().step_by(10) {
        let breakdown = full.breakdown(original);
        for term in Term::ALL {
            let only = ClassicalEvaluator::with_terms(&[term]);
            assert_eq!(only.breakdown(original).total(), breakdown.get(term));
            let mut without = full.clone();
            without.set_enabled(term, false);
            assert_eq!(
                without.breakdown(original).total(),
                breakdown.total() - breakdown.get(term)
            );
        }
    }
    let only_material = ClassicalEvaluator::with_terms(&[Term::Material]);
    let position = position(KIWIPETE);
    assert_eq!(
        only_material.evaluate(&position),
        MaterialEvaluator::default().evaluate(&position)
    );
}

#[test]
fn evaluators_have_names_and_descriptions() {
    let classical: StandardEvaluator = "classical".parse().unwrap();
    assert!(classical.to_string().contains("king-safety"));
    let material: StandardEvaluator = "material".parse().unwrap();
    assert_eq!(
        material.to_string(),
        "material(p=100 n=320 b=330 r=500 q=900)"
    );
    assert!("neural".parse::<StandardEvaluator>().is_err());
}
