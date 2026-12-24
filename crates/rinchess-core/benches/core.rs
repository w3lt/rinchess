//! Benchmarks of the operations a search or self-play loop depends on.
//!
//! Run with `cargo bench -p rinchess-core`. Sampling is configured so that the
//! whole suite takes less than a minute; pass a filter to run part of it.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rinchess_core::perft::perft;
use rinchess_core::{Bitboard, Move, MoveList, Position, Square, Undo, attacks};
use std::hint::black_box;
use std::time::Duration;

const POSITIONS: &[(&str, &str)] = &[
    (
        "opening",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    ),
    (
        "middlegame",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    ),
    ("endgame", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
    (
        "tactical",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ),
    (
        "in_check",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    ),
    (
        "many_moves",
        "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1",
    ),
    // Castling, en passant, promotions, and promotion captures all at once.
    ("special_moves", "1n2k3/P7/8/2pP4/8/8/8/R3K2R w KQ c6 0 1"),
];

fn position(fen: &str) -> Position {
    Position::from_fen(fen).expect("benchmark positions are valid")
}

fn report_sizes() {
    println!("Position:  {:>4} bytes", size_of::<Position>());
    println!("Move:      {:>4} bytes", size_of::<Move>());
    println!("Undo:      {:>4} bytes", size_of::<Undo>());
    println!("MoveList:  {:>4} bytes", size_of::<MoveList>());
}

fn move_generation(c: &mut Criterion) {
    report_sizes();
    let mut group = c.benchmark_group("legal_moves");
    for (name, fen) in POSITIONS {
        let position = position(fen);
        let mut moves = MoveList::new();
        group.throughput(Throughput::Elements(position.legal_move_count() as u64));
        group.bench_function(*name, |b| {
            b.iter(|| {
                black_box(&position).legal_moves_into(&mut moves);
                black_box(moves.len())
            });
        });
    }
    group.finish();

    let tactical = position(POSITIONS[3].1);
    let mut group = c.benchmark_group("move_queries");
    group.bench_function("legal_moves_new_buffer", |b| {
        b.iter(|| black_box(black_box(&tactical).legal_moves()).len());
    });
    group.bench_function("legal_captures", |b| {
        b.iter(|| black_box(black_box(&tactical).legal_captures()).len());
    });
    group.bench_function("legal_move_count", |b| {
        b.iter(|| black_box(&tactical).legal_move_count());
    });
    group.bench_function("has_legal_moves", |b| {
        b.iter(|| black_box(&tactical).has_legal_moves());
    });
    let mv = tactical.parse_uci("f3f6").expect("the move is legal");
    group.bench_function("is_legal", |b| {
        b.iter(|| black_box(&tactical).is_legal(black_box(mv)));
    });
    group.finish();
}

fn attack_generation(c: &mut Criterion) {
    let tactical = position(POSITIONS[3].1);
    let occupied = tactical.occupied();
    let mut group = c.benchmark_group("attacks");
    // One iteration covers every square.
    group.throughput(Throughput::Elements(64));
    let mut sliders = |name: &str, attacks: fn(Square, Bitboard) -> Bitboard| {
        group.bench_function(name, |b| {
            b.iter(|| {
                let occupied = black_box(occupied);
                Square::ALL
                    .into_iter()
                    .fold(Bitboard::EMPTY, |all, square| {
                        all ^ attacks(square, occupied)
                    })
            });
        });
    };
    sliders("bishop", |square, occupied| {
        attacks::bishop_attacks(square, occupied)
    });
    sliders("rook", |square, occupied| {
        attacks::rook_attacks(square, occupied)
    });
    sliders("queen", |square, occupied| {
        attacks::queen_attacks(square, occupied)
    });
    group.bench_function("attackers_to", |b| {
        b.iter(|| {
            let position = black_box(&tactical);
            Square::ALL
                .into_iter()
                .fold(Bitboard::EMPTY, |all, square| {
                    all ^ position.attackers_to(square, position.side_to_move())
                })
        });
    });
    group.finish();
}

fn make_unmake(c: &mut Criterion) {
    let mut group = c.benchmark_group("make_unmake");
    for (name, fen) in POSITIONS {
        let mut position = position(fen);
        let moves = position.legal_moves();
        group.throughput(Throughput::Elements(moves.len() as u64));
        group.bench_function(*name, |b| {
            b.iter(|| {
                for &mv in &moves {
                    let undo = position.make_legal_move(black_box(mv));
                    black_box(&mut position).unmake_move(mv, undo);
                }
            });
        });
    }
    let mut tactical = position(POSITIONS[3].1);
    let moves = tactical.legal_moves();
    group.throughput(Throughput::Elements(moves.len() as u64));
    group.bench_function("tactical_checked", |b| {
        b.iter(|| {
            for &mv in &moves {
                let undo = tactical
                    .make_move(black_box(mv))
                    .expect("the move is legal");
                black_box(&mut tactical).unmake_move(mv, undo);
            }
        });
    });
    group.finish();
}

/// Making a move already includes the incremental hash update, so its cost is
/// bounded by `make_unmake`. This measures what it saves.
fn hashing(c: &mut Criterion) {
    let tactical = position(POSITIONS[3].1);
    let mut group = c.benchmark_group("zobrist");
    group.bench_function("full_recomputation", |b| {
        b.iter(|| black_box(&tactical).compute_zobrist_hash());
    });
    group.bench_function("repetition_key", |b| {
        b.iter(|| black_box(&tactical).repetition_key());
    });
    group.finish();
}

fn notation(c: &mut Criterion) {
    let fen = POSITIONS[3].1;
    let tactical = position(fen);
    let mut group = c.benchmark_group("notation");
    group.bench_function("parse_fen", |b| {
        b.iter(|| Position::from_fen(black_box(fen)))
    });
    group.bench_function("format_fen", |b| b.iter(|| black_box(&tactical).to_fen()));
    group.bench_function("parse_uci", |b| {
        b.iter(|| black_box(&tactical).parse_uci(black_box("e1g1")));
    });
    group.finish();
}

/// Like perft, but makes and unmakes every leaf move as a search would.
fn traverse(position: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut nodes = 0;
    for &mv in &position.legal_moves() {
        let undo = position.make_legal_move(mv);
        nodes += traverse(position, depth - 1);
        position.unmake_move(mv, undo);
    }
    nodes
}

fn tree_throughput(c: &mut Criterion) {
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    for (group_name, count) in [
        ("perft", perft as fn(&mut Position, u32) -> u64),
        ("traverse_leaves", traverse),
    ] {
        let mut group = c.benchmark_group(group_name);
        group.sample_size(10);
        for (name, fen, depth) in [
            ("startpos", start, 5),
            ("middlegame", POSITIONS[1].1, 4),
            ("endgame", POSITIONS[2].1, 5),
            ("tactical", POSITIONS[3].1, 4),
        ] {
            let mut position = position(fen);
            group.throughput(Throughput::Elements(count(&mut position, depth)));
            group.bench_function(BenchmarkId::new(name, depth), |b| {
                b.iter(|| count(&mut position, black_box(depth)));
            });
        }
        group.finish();
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(50)
        .warm_up_time(Duration::from_millis(200))
        .measurement_time(Duration::from_millis(600));
    targets = move_generation, attack_generation, make_unmake, hashing, notation, tree_throughput
}
criterion_main!(benches);
