//! Microbenchmarks of what the arena itself does around the engines.
//!
//! Their point is to show that this overhead is negligible: a single game takes
//! at least milliseconds.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use rinchess_arena::agents::RandomAgent;
use rinchess_arena::config::{Experiment, LimitConfig};
use rinchess_arena::controller::{GameSetup, Played, play};
use rinchess_arena::pgn;
use rinchess_arena::record::GameRecord;
use rinchess_arena::rng::Rng;
use rinchess_arena::schedule::Schedule;
use rinchess_arena::sprt::log_likelihood_ratio;
use rinchess_arena::stats::{Cluster, bootstrap};
use rinchess_search::SearchControl;
use std::hint::black_box;
use std::path::Path;

fn experiment(pairs: u32) -> Experiment {
    let text = format!(
        "schema_version = 1\nname = \"bench\"\nseed = 1\n\
         [tournament]\nformat = \"match\"\npairs = {pairs}\n\
         [openings]\npath = \"../../experiments/openings/default.toml\"\n\
         selection = \"random\"\nreplacement = true\n\
         [limits]\ntype = \"depth\"\ndepth = 1\n\
         [[engines]]\nname = \"A\"\ntype = \"random\"\n\
         [[engines]]\nname = \"B\"\ntype = \"random\"\n"
    );
    Experiment::parse(&text, Path::new(env!("CARGO_MANIFEST_DIR"))).expect("a valid experiment")
}

/// Plays the first game of an experiment between random agents.
fn random_game(experiment: &Experiment, schedule: &Schedule) -> GameRecord {
    let game = &schedule.games[0];
    let setup = GameSetup {
        experiment_id: "bench",
        game,
        opening: schedule
            .opening(&game.opening_id)
            .expect("the opening exists"),
        config: &experiment.config,
        limits: [LimitConfig::Depth { depth: 1 }; 2],
        fingerprints: ["a", "b"],
    };
    let (mut white, mut black) = (RandomAgent::new("A"), RandomAgent::new("B"));
    match play(&setup, &mut white, &mut black, &SearchControl::new()) {
        Played::Finished { record, .. } => *record,
        other => panic!("{other:?}"),
    }
}

fn games(c: &mut Criterion) {
    let experiment = experiment(1);
    let schedule = Schedule::new(&experiment.config, &experiment.suite);
    let record = random_game(&experiment, &schedule);
    let mut group = c.benchmark_group("game");
    group.throughput(Throughput::Elements(u64::from(record.plies)));
    group.bench_function("play", |b| b.iter(|| random_game(&experiment, &schedule)));
    group.bench_function("replay", |b| b.iter(|| black_box(&record).replay()));
    group.bench_function("pgn", |b| {
        b.iter(|| pgn::export(black_box(&record), &experiment.config));
    });
    group.finish();
}

fn schedules(c: &mut Criterion) {
    let experiment = experiment(5_000);
    c.bench_function("schedule/10000 games", |b| {
        b.iter(|| Schedule::new(black_box(&experiment.config), &experiment.suite));
    });
}

fn statistics(c: &mut Criterion) {
    let mut rng = Rng::new(1);
    let clusters: Vec<Cluster> = (0..500)
        .map(|_| Cluster {
            half_points: rng.below(5) as u32,
            games: 2,
        })
        .collect();
    let mut group = c.benchmark_group("statistics");
    group.sample_size(10);
    group.bench_function("bootstrap/500 pairs, 10000 samples", |b| {
        b.iter(|| bootstrap(&clusters, 10_000, &mut Rng::new(2)));
    });
    group.bench_function("llr", |b| {
        b.iter(|| log_likelihood_ratio(black_box(&[20, 90, 200, 110, 30]), 0.0, 5.0));
    });
    group.finish();
}

criterion_group!(benches, games, schedules, statistics);
criterion_main!(benches);
