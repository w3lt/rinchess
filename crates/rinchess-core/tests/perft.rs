//! Move-tree leaf counts against the Chess Programming Wiki reference values
//! at <https://www.chessprogramming.org/Perft_Results>.

mod common;

use common::position;
use rinchess_core::Position;
use rinchess_core::perft::{perft, perft_divide};

/// Counts up to this size run by default; larger ones are extended tests.
const DEFAULT_NODE_LIMIT: u64 = 20_000_000;

/// Checks the reference counts, indexed by depth, that `select` accepts.
fn verify(fen: &str, counts: &[u64], select: impl Fn(u64) -> bool) {
    let mut position = position(fen);
    let original = position.clone();
    let mut checked = 0;
    for (depth, &expected) in counts.iter().enumerate() {
        if select(expected) {
            let start = std::time::Instant::now();
            let actual = perft(&mut position, depth as u32);
            let elapsed = start.elapsed();
            println!("{fen} depth {depth}: {actual}, expected {expected}, {elapsed:?}");
            assert_eq!(actual, expected, "{fen}, depth {depth}");
            assert_eq!(position, original);
            checked += 1;
        }
    }
    assert!(checked > 0);
}

/// Defines a default and an extended test per position, so that positions run
/// in parallel. Counts start at depth 0.
macro_rules! reference_positions {
    ($($name:ident: $fen:expr, $counts:expr;)*) => {$(
        mod $name {
            #[test]
            fn default_depths() {
                super::verify($fen, &$counts, |nodes| nodes < super::DEFAULT_NODE_LIMIT);
            }

            #[test]
            #[ignore = "extended: run in release mode"]
            fn extended_depths() {
                super::verify($fen, &$counts, |nodes| nodes >= super::DEFAULT_NODE_LIMIT);
            }
        }
    )*};
}

reference_positions! {
    initial_position: crate::common::START,
        [1, 20, 400, 8_902, 197_281, 4_865_609, 119_060_324, 3_195_901_860];
    position_2_kiwipete: crate::common::KIWIPETE,
        [1, 48, 2_039, 97_862, 4_085_603, 193_690_690, 8_031_647_685];
    position_3: crate::common::POSITION_3,
        [1, 14, 191, 2_812, 43_238, 674_624, 11_030_083, 178_633_661, 3_009_794_393];
    position_4: crate::common::POSITION_4,
        [1, 6, 264, 9_467, 422_333, 15_833_292, 706_045_033];
    position_4_mirrored: crate::common::POSITION_4_MIRRORED,
        [1, 6, 264, 9_467, 422_333, 15_833_292, 706_045_033];
    position_5: crate::common::POSITION_5,
        [1, 44, 1_486, 62_379, 2_103_487, 89_941_194];
    position_6: crate::common::POSITION_6,
        [1, 46, 2_079, 89_890, 3_894_594, 164_075_551, 6_923_051_137];
}

#[test]
fn divide_sums_to_perft() {
    let mut position = position(common::KIWIPETE);
    let divided = perft_divide(&mut position, 3);
    assert_eq!(divided.len(), 48);
    assert_eq!(divided.iter().map(|(_, nodes)| nodes).sum::<u64>(), 97_862);
    let moves: Vec<_> = divided.iter().map(|(mv, _)| *mv).collect();
    assert_eq!(moves, position.legal_moves().as_slice());
    assert!(perft_divide(&mut position, 0).is_empty());
}

#[test]
fn perft_ignores_draw_rules() {
    // The clock already exceeds 75 moves and the material is dead.
    let mut position = position("4k3/8/8/8/8/8/8/4K3 w - - 200 200");
    assert_eq!(perft(&mut position, 1), 5);
    assert!(perft(&mut position, 4) > 0);
    assert_eq!(perft(&mut Position::startpos(), 0), 1);
}
