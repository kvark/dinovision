//! Train the DINOv3 feature → RGB decoder, using meganeura for both halves.
//!
//! ```text
//! cargo run --release --example train_decoder -- <image-dir> <model.safetensors> [steps]
//! ```
//!
//! Two phases. First every image is encoded once and its features cached in
//! memory, because the encoder is frozen and running it inside the training
//! loop would cost ~30× the decoder's own forward pass for no gradient.
//! Then the decoder trains on those pairs with Adam.
//!
//! Writes `decoder.bin` — raw f32, parameters in graph declaration order —
//! next to the working directory, plus a PNG strip of reconstructions so
//! the result can be judged by eye rather than by loss alone.

use std::path::{Path, PathBuf};
use std::time::Instant;

use dinovision::decoder;
use dinovision::dinov3::Config;
use meganeura::graph::Op;
use meganeura::train::{Mode, SessionConfig};
use meganeura::{Graph, Session};

const BATCH: usize = 8;

/// Collect image paths, round-robin across subdirectories.
///
/// Datasets are laid out one directory per class, so taking the first `n`
/// in walk order draws them all from whichever class comes first — a
/// decoder trained on nothing but parachutes learns sky and little else.
/// Interleaving keeps any prefix of the result class-balanced, and sorting
/// keeps runs comparable.
fn find_images(root: &Path, limit: usize) -> Vec<PathBuf> {
    let mut groups: Vec<Vec<PathBuf>> = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut here = Vec::new();
        let mut items: Vec<_> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        items.sort();
        for path in items {
            if path.is_dir() {
                stack.push(path);
            } else if matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("JPEG" | "jpeg" | "jpg" | "png" | "rgb")
            ) {
                here.push(path);
            }
        }
        if !here.is_empty() {
            groups.push(here);
        }
    }
    groups.sort();

    let mut out = Vec::new();
    let deepest = groups.iter().map(|g| g.len()).max().unwrap_or(0);
    'outer: for i in 0..deepest {
        for group in &groups {
            if let Some(path) = group.get(i) {
                out.push(path.clone());
                if out.len() >= limit {
                    break 'outer;
                }
            }
        }
    }
    out
}

/// Load a frame, whether it is a photograph or a raw camera dump.
///
/// `.rgb` files come straight off the headset via the app's capture mode:
/// interleaved RGB8, already at the encoder's resolution and already
/// through the same YUV conversion and resampling the live path uses. They
/// need no decoding or cropping, and going through the image loader would
/// only risk applying a different resize than the one the device applies.
fn load_frame(path: &Path, size: u32) -> Option<Vec<u8>> {
    if path.extension().and_then(|e| e.to_str()) == Some("rgb") {
        let bytes = std::fs::read(path).ok()?;
        let expected = (size * size * 3) as usize;
        if bytes.len() != expected {
            log::warn!(
                "{}: {} bytes, expected {expected} — captured at a different resolution?",
                path.display(),
                bytes.len()
            );
            return None;
        }
        return Some(bytes);
    }
    load_rgb(path, size)
}

/// Load an image, centre-crop to square, resize to `size`, return
/// interleaved RGB8.
fn load_rgb(path: &Path, size: u32) -> Option<Vec<u8>> {
    let img = image::open(path).ok()?.to_rgb8();
    let (w, h) = (img.width(), img.height());
    let side = w.min(h);
    let cropped = image::imageops::crop_imm(&img, (w - side) / 2, (h - side) / 2, side, side);
    let resized = image::imageops::resize(
        &cropped.to_image(),
        size,
        size,
        image::imageops::FilterType::CatmullRom,
    );
    Some(resized.into_raw())
}

/// Deterministic small init. Kaiming-ish: scaled by fan-in so activations
/// neither vanish nor explode through four stages.
fn init_parameters(session: &mut Session, graph: &Graph) {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        ((state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u32 << 24) as f32) - 0.5
    };
    for node in graph.nodes() {
        let Op::Parameter { name } = &node.op else {
            continue;
        };
        let n = node.ty.num_elements();
        let shape = &node.ty.shape;
        let data: Vec<f32> = if name.ends_with("norm.weight") {
            vec![1.0; n]
        } else if name.ends_with(".bias") {
            vec![0.0; n]
        } else {
            // shape is [out, in, kh, kw]; fan_in = in * kh * kw.
            let fan_in: usize = shape.iter().skip(1).product::<usize>().max(1);
            let scale = (2.0 / fan_in as f32).sqrt() * 2.0;
            (0..n).map(|_| next() * scale).collect()
        };
        session.set_parameter(name, &data);
    }
}

fn save_parameters(session: &Session, graph: &Graph, path: &Path) -> std::io::Result<()> {
    let mut bytes = Vec::new();
    for node in graph.nodes() {
        let Op::Parameter { name } = &node.op else {
            continue;
        };
        let mut buf = vec![0.0f32; node.ty.num_elements()];
        session.read_param(name, &mut buf);
        bytes.extend_from_slice(bytemuck::cast_slice(&buf));
    }
    std::fs::write(path, bytes)
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut args = std::env::args().skip(1);
    let image_dir = PathBuf::from(args.next().expect(
        "usage: train_decoder <image-dir> <model.safetensors> [steps] [images]",
    ));
    let weights = PathBuf::from(args.next().expect("need the DINOv3 checkpoint"));
    let steps: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(3000);
    let max_images: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(2500);
    // Truncating the encoder is the cheapest way to speed it up on a
    // headset, and the later layers are where colour gets discarded, so a
    // shallower encoder may reconstruct better as well as faster.
    let layers: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(12);

    let config = Config::vits16().at_resolution(224).with_layers(layers);
    let gpu = dinovision::init_context(None).expect("GPU context");

    // ---- Phase 1: encode the dataset once ----
    let paths = find_images(&image_dir, max_images);
    assert!(!paths.is_empty(), "no images under {}", image_dir.display());
    log::info!("encoding {} images", paths.len());

    let (mut encoder, _) = dinovision::bench::build_encoder_session(gpu.clone(), &config, None);
    let model = meganeura::data::safetensors::SafeTensorsModel::load(weights).expect("read weights");
    dinovision::weights::load_encoder(&mut encoder, &model, &config).expect("bind weights");

    let feat_len = config.hidden_size * config.num_patches();
    let img_len = 3 * config.image_size * config.image_size;
    let mut features: Vec<f32> = Vec::with_capacity(paths.len() * feat_len);
    // Targets stay u8 and are widened per batch. As f32 the cache would be
    // 900 KB an image, and a few thousand images then no longer fit in RAM.
    let mut targets: Vec<u8> = Vec::with_capacity(paths.len() * img_len);

    let start = Instant::now();
    let mut kept = 0usize;
    let mut scratch = vec![0.0f32; config.num_tokens() * config.hidden_size];
    for (i, path) in paths.iter().enumerate() {
        let Some(rgb) = load_frame(path, config.image_size as u32) else {
            continue;
        };
        let patches = dinovision::preprocess::patches_from_rgb8(&rgb, &config);
        encoder.set_input("patches", &patches);
        encoder.step();
        encoder.wait();
        encoder.read_output_by_index(0, &mut scratch);

        features.extend_from_slice(&decoder::patch_features_to_nchw(&scratch, &config));
        // Target is plain CHW in [0, 1] — the decoder predicts pixels, not
        // ImageNet-normalized values.
        let size = config.image_size;
        for c in 0..3 {
            for p in 0..size * size {
                targets.push(rgb[p * 3 + c]);
            }
        }
        kept += 1;
        if i % 500 == 0 {
            log::info!("  {i}/{} ({:.0}s)", paths.len(), start.elapsed().as_secs_f64());
        }
    }
    drop(encoder);
    log::info!(
        "encoded {kept} images in {:.0}s ({:.0} MB cached)",
        start.elapsed().as_secs_f64(),
        (features.len() * 4 + targets.len()) as f64 / 1e6
    );

    // ---- Phase 2: train the decoder ----
    let mut g = Graph::new();
    let feat_in = g.input("feat", &[BATCH * feat_len]);
    let recon = decoder::build_decoder(&mut g, &config, feat_in, BATCH);
    let target_in = g.input("target", &[BATCH * img_len]);
    // L1 rather than MSE. Squared error optimises the conditional mean, so
    // wherever a feature is ambiguous the decoder hedges by averaging every
    // possibility, which is blur by construction. L1 optimises the median
    // and commits to one answer, usually looking markedly sharper at the
    // same PSNR.
    let loss = g.l1_loss(recon, target_in);
    g.set_outputs(vec![loss, recon]);

    let (mut session, _) = meganeura::train::build(&g, SessionConfig {
        mode: Mode::Training,
        gpu: Some(gpu),
        ..Default::default()
    });
    // `DINOVISION_INIT=decoder.bin` continues from existing weights instead
    // of starting over. Necessary when adapting to a few hundred captured
    // frames: 2M parameters trained from scratch on that much data would
    // simply memorise it, where fine-tuning shifts an already-general
    // decoder onto the new distribution.
    match std::env::var("DINOVISION_INIT") {
        Ok(path) => {
            let path = PathBuf::from(path);
            match decoder::load_parameters(&mut session, &g, &path) {
                Ok(()) => log::info!("fine-tuning from {}", path.display()),
                Err(e) => {
                    log::warn!("could not load {} ({e}); starting fresh", path.display());
                    init_parameters(&mut session, &g);
                }
            }
        }
        Err(_) => init_parameters(&mut session, &g),
    }
    session.set_adam(2e-3, 0.9, 0.999, 1e-8);
    log::info!(
        "training {} decoder parameters for {steps} steps, batch {BATCH}, encoder depth {layers}",
        decoder::parameter_count(&config)
    );

    let mut feat_batch = vec![0.0f32; BATCH * feat_len];
    let mut target_batch = vec![0.0f32; BATCH * img_len];
    let mut cursor = 0usize;
    let train_start = Instant::now();

    for step in 0..steps {
        for b in 0..BATCH {
            let idx = (cursor + b) % kept;
            feat_batch[b * feat_len..(b + 1) * feat_len]
                .copy_from_slice(&features[idx * feat_len..(idx + 1) * feat_len]);
            for (dst, &src) in target_batch[b * img_len..(b + 1) * img_len]
                .iter_mut()
                .zip(&targets[idx * img_len..(idx + 1) * img_len])
            {
                *dst = src as f32 / 255.0;
            }
        }
        cursor = (cursor + BATCH) % kept;

        session.set_input("feat", &feat_batch);
        session.set_input("target", &target_batch);
        // Cosine-ish decay: the last stretch matters for sharpness, and a
        // constant rate leaves the reconstruction visibly noisier.
        let progress = step as f32 / steps as f32;
        session.set_adam(2e-3 * (1.0 - progress).max(0.05), 0.9, 0.999, 1e-8);
        session.step();
        session.wait();

        if step % 100 == 0 || step == steps - 1 {
            let mse = session.read_loss();
            log::info!(
                "step {step:>5}  L1 {mse:.5}  ({:.0}s)",
                train_start.elapsed().as_secs_f64()
            );
        }
    }

    save_parameters(&session, &g, Path::new("decoder.bin")).expect("write decoder.bin");
    log::info!("wrote decoder.bin");

    // ---- Sample strip: original above, reconstruction below ----
    let size = config.image_size;
    for b in 0..BATCH {
        let idx = b % kept;
        feat_batch[b * feat_len..(b + 1) * feat_len]
            .copy_from_slice(&features[idx * feat_len..(idx + 1) * feat_len]);
        for (dst, &src) in target_batch[b * img_len..(b + 1) * img_len]
            .iter_mut()
            .zip(&targets[idx * img_len..(idx + 1) * img_len])
        {
            *dst = src as f32 / 255.0;
        }
    }
    session.set_input("feat", &feat_batch);
    session.step();
    session.wait();
    let mut recon_out = vec![0.0f32; BATCH * img_len];
    session.read_output_by_index(1, &mut recon_out);

    let cols = 6.min(BATCH);
    let mut strip = image::RgbImage::new((cols * size) as u32, (2 * size) as u32);
    let mut total_psnr = 0.0;
    for b in 0..cols {
        let t = &target_batch[b * img_len..(b + 1) * img_len];
        let r = &recon_out[b * img_len..(b + 1) * img_len];
        total_psnr += decoder::psnr(r, t);
        for y in 0..size {
            for x in 0..size {
                let at = |src: &[f32], c: usize| {
                    (src[c * size * size + y * size + x].clamp(0.0, 1.0) * 255.0) as u8
                };
                strip.put_pixel(
                    (b * size + x) as u32,
                    y as u32,
                    image::Rgb([at(t, 0), at(t, 1), at(t, 2)]),
                );
                strip.put_pixel(
                    (b * size + x) as u32,
                    (size + y) as u32,
                    image::Rgb([at(r, 0), at(r, 1), at(r, 2)]),
                );
            }
        }
    }
    strip.save("decoder_samples.png").expect("write samples");
    println!(
        "wrote decoder_samples.png (originals above, reconstructions below)\nmean PSNR {:.2} dB",
        total_psnr / cols as f32
    );
}
