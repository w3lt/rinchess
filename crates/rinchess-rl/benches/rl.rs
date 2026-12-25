//! Benchmarks of the native parts of the environment.
//!
//! Run with `cargo bench -p rinchess-rl`, which takes about a minute. The parts
//! that involve Python are measured by `training/benchmarks/bench.py`.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rinchess_core::Game;
use rinchess_rl::encode::{Perspective, candidates};
use rinchess_rl::episode::{DrawPolicy, EpisodeRules, EpisodeStart};
use rinchess_rl::relations::relations;
use rinchess_rl::vector::{VectorConfig, VectorEnv};
use std::hint::black_box;
use std::time::{Duration, Instant};

const SIZES: [usize; 7] = [1, 16, 64, 128, 256, 512, 1024];
const WORKERS: [usize; 2] = [1, 4];

/// An environment whose slots are at different points of random games.
fn env(slots: usize, workers: usize) -> VectorEnv {
    let mut env = VectorEnv::new(VectorConfig {
        slots,
        rules: EpisodeRules {
            draw_policy: DrawPolicy::AutoClaim,
            max_plies: Some(200),
        },
        perspective: Perspective::Actor,
        history: 8,
        workers,
    })
    .expect("the configuration is valid");
    let all: Vec<usize> = (0..slots).collect();
    let starts = vec![EpisodeStart::standard(); slots];
    env.reset(&all, &starts, false)
        .expect("the starts are valid");
    for step in 0..100 {
        // Slots start over at different times.
        let restarted: Vec<usize> = (0..slots).filter(|slot| slot % 100 == step).collect();
        env.reset(&restarted, &starts[..restarted.len()], false)
            .expect("the starts are valid");
        advance(&mut env);
    }
    env
}

/// Plays one random action in every slot and returns the time of the step alone.
fn advance(env: &mut VectorEnv) -> Duration {
    let actions = env.random_actions(1);
    let slots = env.config().slots;
    let generations: Vec<i64> = (0..slots).map(|slot| env.generation(slot) as i64).collect();
    let begin = Instant::now();
    let result = env
        .step(&actions, &generations)
        .expect("the actions are legal");
    let elapsed = begin.elapsed();
    let done: Vec<usize> = (0..slots)
        .filter(|&slot| result.terminated[slot] || result.truncated[slot])
        .collect();
    let starts = vec![EpisodeStart::standard(); done.len()];
    env.reset(&done, &starts, false)
        .expect("the starts are valid");
    elapsed
}

fn batches(c: &mut Criterion) {
    for workers in WORKERS {
        for slots in SIZES {
            let id = BenchmarkId::new(format!("{workers}_threads"), slots);
            let mut env = env(slots, workers);
            let mut group = c.benchmark_group("step");
            group.throughput(Throughput::Elements(slots as u64));
            group.bench_function(id.clone(), |b| {
                b.iter_custom(|count| (0..count).map(|_| advance(&mut env)).sum());
            });
            group.finish();

            let mut group = c.benchmark_group("observe");
            group.throughput(Throughput::Elements(slots as u64));
            group.bench_function(id.clone(), |b| b.iter(|| env.observe()));
            group.finish();

            let pieces = env.observe().pieces;
            let mut group = c.benchmark_group("relations");
            group.throughput(Throughput::Elements(slots as u64));
            group.bench_function(id, |b| {
                b.iter(|| env.install(|| relations(black_box(&pieces))));
            });
            group.finish();
        }
    }
}

/// The parts of a step for a single game.
fn scalar(c: &mut Criterion) {
    let mut game = Game::new();
    for text in "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8e7 e1g1 e8g8".split(' ') {
        game.play_uci(text).expect("the moves are legal");
    }
    let mut group = c.benchmark_group("scalar");
    group.bench_function("legal_moves", |b| {
        b.iter(|| black_box(&game).position().legal_moves());
    });
    for (name, policy) in [
        ("action_encoding_auto", DrawPolicy::AutoClaim),
        ("action_encoding_explicit", DrawPolicy::ExplicitClaim),
    ] {
        group.bench_function(name, |b| {
            b.iter(|| candidates(black_box(&game), policy, Perspective::Actor));
        });
    }
    let mv = game.position().legal_moves()[0];
    group.bench_function("play_and_undo", |b| {
        b.iter(|| {
            game.play(black_box(mv)).expect("the move is legal");
            game.undo();
        });
    });
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_millis(700));
    targets = scalar, batches
}
criterion_main!(benches);
