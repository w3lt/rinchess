//! Microbenchmarks for noticing performance regressions.
//!
//! They complement `rinchess-bench`, which compares configurations over many
//! positions. The searches here are cold.

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use rinchess_core::{Game, Position};
use rinchess_search::{
    ClassicalEvaluator, Evaluator, MaterialEvaluator, Preset, SearchEngine, SearchLimits,
};
use std::hint::black_box;

const POSITIONS: [(&str, &str); 3] = [
    (
        "middlegame",
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 1",
    ),
    (
        "tactical",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ),
    ("endgame", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
];

fn position(fen: &str) -> Position {
    Position::from_fen(fen).expect("the position is valid")
}

fn evaluation(c: &mut Criterion) {
    let mut group = c.benchmark_group("evaluate");
    for (name, fen) in POSITIONS {
        let position = position(fen);
        let material = MaterialEvaluator::default();
        let classical = ClassicalEvaluator::default();
        group.bench_function(format!("material/{name}"), |b| {
            b.iter(|| material.evaluate(black_box(&position)));
        });
        group.bench_function(format!("classical/{name}"), |b| {
            b.iter(|| classical.evaluate(black_box(&position)));
        });
    }
    group.finish();
}

fn search(c: &mut Criterion) {
    let mut group = c.benchmark_group("search_depth_4");
    group.sample_size(20);
    for (name, fen) in POSITIONS {
        let game = Game::from_position(position(fen));
        for preset in [Preset::AlphaBetaOrdering, Preset::Full] {
            let mut config = preset.config();
            config.hash_mib = 1;
            let mut engine = SearchEngine::new(ClassicalEvaluator::default(), config)
                .expect("the configuration is valid");
            let limits = SearchLimits::depth(4);
            let nodes = engine
                .search(&game, limits)
                .expect("there is a depth limit")
                .stats
                .total_nodes();
            group.throughput(Throughput::Elements(nodes));
            group.bench_function(format!("{preset}/{name}"), |b| {
                let engine = std::cell::RefCell::new(&mut engine);
                b.iter_batched(
                    || engine.borrow_mut().clear(),
                    |()| engine.borrow_mut().search(&game, limits),
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

criterion_group!(benches, evaluation, search);
criterion_main!(benches);
