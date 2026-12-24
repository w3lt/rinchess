use super::*;
use crate::{File, Rank};

/// Offsets are `(file, rank)`.
const ORTHOGONAL: [(i32, i32); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
const DIAGONAL: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, -1), (-1, 1)];

fn offset(square: Square, (df, dr): (i32, i32)) -> Option<Square> {
    let file = usize::try_from(square.file().index() as i32 + df).ok()?;
    let rank = usize::try_from(square.rank().index() as i32 + dr).ok()?;
    Some(Square::new(
        File::from_index(file)?,
        Rank::from_index(rank)?,
    ))
}

/// Reference implementation: walk each ray up to and including a blocker.
fn walk(square: Square, occupied: Bitboard, directions: &[(i32, i32)]) -> Bitboard {
    let mut attacks = Bitboard::EMPTY;
    for &direction in directions {
        let mut current = square;
        while let Some(next) = offset(current, direction) {
            attacks.insert(next);
            if occupied.contains(next) {
                break;
            }
            current = next;
        }
    }
    attacks
}

fn step(square: Square, offsets: &[(i32, i32)]) -> Bitboard {
    offsets.iter().filter_map(|&o| offset(square, o)).collect()
}

#[test]
fn leaper_attacks_match_offsets() {
    for square in Square::ALL {
        assert_eq!(
            knight_attacks(square),
            step(
                square,
                &[
                    (1, 2),
                    (2, 1),
                    (2, -1),
                    (1, -2),
                    (-1, -2),
                    (-2, -1),
                    (-2, 1),
                    (-1, 2)
                ]
            )
        );
        let king = [ORTHOGONAL, DIAGONAL].concat();
        assert_eq!(king_attacks(square), step(square, &king));
        assert_eq!(
            pawn_attacks(Color::White, square),
            step(square, &[(-1, 1), (1, 1)])
        );
        assert_eq!(
            pawn_attacks(Color::Black, square),
            step(square, &[(-1, -1), (1, -1)])
        );
    }
}

#[test]
fn slider_attacks_match_ray_walks_for_varied_occupancies() {
    let mut state = 0x5eed_u64;
    let mut random = || {
        // xorshift64; quality is irrelevant here, reproducibility is not.
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut occupancies = vec![0, !0, 0xff00_0000_0000_00ff, 0xffff_0000_0000_ffff];
    for _ in 0..2_000 {
        let (a, b, c) = (random(), random(), random());
        occupancies.extend([a, a & b, a & b & c, a | b]);
    }
    for occupied in occupancies.into_iter().map(Bitboard::from_bits) {
        for square in Square::ALL {
            let rook = walk(square, occupied, &ORTHOGONAL);
            let bishop = walk(square, occupied, &DIAGONAL);
            assert_eq!(
                rook_attacks(square, occupied),
                rook,
                "{square} {occupied:?}"
            );
            assert_eq!(
                bishop_attacks(square, occupied),
                bishop,
                "{square} {occupied:?}"
            );
            assert_eq!(queen_attacks(square, occupied), rook | bishop);
        }
    }
}

#[test]
fn between_and_line_match_ray_walks() {
    for a in Square::ALL {
        for b in Square::ALL {
            let mut expected_between = Bitboard::EMPTY;
            let mut expected_line = Bitboard::EMPTY;
            for direction in [ORTHOGONAL, DIAGONAL].concat() {
                let ray = walk(a, Bitboard::EMPTY, &[direction]);
                if ray.contains(b) {
                    let backward = walk(a, Bitboard::EMPTY, &[(-direction.0, -direction.1)]);
                    expected_line = ray | backward | a.into();
                    expected_between = walk(a, b.into(), &[direction]) - b.into();
                }
            }
            assert_eq!(between(a, b), expected_between, "between {a} {b}");
            assert_eq!(line(a, b), expected_line, "line {a} {b}");
        }
    }
}
