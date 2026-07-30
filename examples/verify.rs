//! Compare our encoder against the HuggingFace reference, on desktop.
//!
//! ViT numerics are unforgiving: a transposed weight, a wrong RoPE pairing,
//! or a misordered patch flattening all produce output that looks
//! statistically reasonable and is completely wrong. This has to pass
//! before anything is deployed, because diagnosing it through logcat is
//! miserable.
//!
//! Inputs come from `tools/dump_reference.py`, which writes the *already
//! preprocessed* pixel tensor alongside the expected features. Taking the
//! pixel tensor verbatim keeps image resizing out of the comparison, so a
//! failure here is a failure in the graph.
//!
//! ```text
//! python tools/dump_reference.py --out ref/
//! cargo run --release --bin verify -- ref/ [model.safetensors]
//! ```

use std::path::{Path, PathBuf};

use dinovision::dinov3::Config;

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(
        bytes.len() % 4,
        0,
        "{} is not a whole number of f32 values",
        path.display()
    );
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut args = std::env::args().skip(1);
    let ref_dir = PathBuf::from(
        args.next()
            .expect("usage: verify <reference-dir> [model.safetensors]"),
    );
    let weights_path = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| ref_dir.join("model.safetensors"));

    let pixels = read_f32(&ref_dir.join("pixel_values.bin"));
    let expected = read_f32(&ref_dir.join("features.bin"));

    // Infer the resolution from the pixel tensor rather than assuming it,
    // so the reference script can dump any supported size.
    let side = ((pixels.len() / 3) as f64).sqrt() as usize;
    assert_eq!(
        3 * side * side,
        pixels.len(),
        "pixel tensor is not 3 x N x N"
    );
    let config = Config::vits16().at_resolution(side);
    log::info!(
        "reference: {side}x{side} -> {}x{} grid, {} tokens",
        config.grid(),
        config.grid(),
        config.num_tokens()
    );
    assert_eq!(
        expected.len(),
        config.num_tokens() * config.hidden_size,
        "expected features should be [{}, {}]",
        config.num_tokens(),
        config.hidden_size
    );

    let gpu = dinovision::init_context(None).expect("failed to initialize GPU context");
    let (mut session, _) = dinovision::bench::build_encoder_session(gpu, &config, None);

    let model = meganeura::data::safetensors::SafeTensorsModel::load(weights_path.clone())
        .unwrap_or_else(|e| panic!("{}: {e}", weights_path.display()));
    dinovision::weights::load_encoder(&mut session, &model, &config).expect("load weights");

    let patches = dinovision::preprocess::patches_from_pixels_chw(&pixels, &config);
    session.set_input("patches", &patches);
    session.step();
    session.wait();

    let got = session.read_output(config.num_tokens() * config.hidden_size);

    // Report both absolute error and cosine similarity per token group.
    // Cosine matters more for what we do downstream: PCA colouring and a
    // decoder both care about feature *direction*, and a uniform scale
    // error would still look right while indicating a real bug.
    let mut worst_abs = 0.0f32;
    let mut worst_token = 0usize;
    for t in 0..config.num_tokens() {
        for d in 0..config.hidden_size {
            let i = t * config.hidden_size + d;
            let e = (got[i] - expected[i]).abs();
            if e > worst_abs {
                worst_abs = e;
                worst_token = t;
            }
        }
    }

    let cosine = |a: &[f32], b: &[f32]| -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb).max(f32::MIN_POSITIVE)
    };

    let h = config.hidden_size;
    let cls_cos = cosine(&got[0..h], &expected[0..h]);
    let mut worst_patch_cos = 1.0f32;
    for t in config.num_prefix_tokens()..config.num_tokens() {
        let c = cosine(&got[t * h..(t + 1) * h], &expected[t * h..(t + 1) * h]);
        worst_patch_cos = worst_patch_cos.min(c);
    }

    println!("max |ours - reference| : {worst_abs:.5} (worst at token {worst_token})");
    println!("CLS cosine             : {cls_cos:.6}");
    println!("worst patch cosine     : {worst_patch_cos:.6}");

    // f32 GPU accumulation in a different order than PyTorch's will not
    // reproduce bit-for-bit; 0.999 cosine across every patch is the real
    // signal that the architecture is right.
    let ok = worst_patch_cos > 0.999 && cls_cos > 0.999;
    println!("\n{}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
