//! Desktop benchmark runner.
//!
//! The same [`dinovision::bench`] code runs on the Quest through the
//! `android` crate; running it here first gives a reference point from a
//! GPU that *does* have cooperative matrix, which makes the Adreno numbers
//! interpretable rather than just small.
//!
//! ```text
//! cargo run --release --bin bench -- [iters]
//! ```

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let iters = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);

    let gpu = dinovision::init_context(None).expect("failed to initialize GPU context");
    let results = dinovision::bench::run_all(gpu, iters);

    println!("\n{:-<80}", "");
    for t in &results {
        println!("{t}");
    }
}
