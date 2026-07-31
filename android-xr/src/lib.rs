//! The DinoVision XR application.
//!
//! Renders the DINO feature view to both eyes at the headset's refresh
//! rate, while inference runs on a worker thread at whatever rate it can
//! manage. The renderer never waits for the encoder: it draws the most
//! recent completed grid, so a 40 ms inference does not become a 40 ms
//! frame.
//!
//! ```text
//! cargo apk run --manifest-path android-xr/Cargo.toml --release --no-logcat
//! adb logcat -v time | grep -E "dinovision|RustStdoutStderr"
//! ```
//!
//! Frames come from the passthrough camera when it opens, and from
//! `dinovision::source::TestPattern` when it does not — a missing runtime
//! permission or an older Horizon OS should degrade to something visible
//! rather than a black screen. The camera needs a grant that the manifest
//! alone does not provide:
//!
//! ```text
//! adb shell pm grant rust.dinovision_xr horizonos.permission.HEADSET_CAMERA
//! ```

#![cfg(target_os = "android")]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use blade_graphics as gpu;
use dinovision::dinov3::Config;
use dinovision::inference::{self, Weights, Worker};
use dinovision::render::GridView;
use dinovision::source::{FrameSource, TestPattern};
use log::{info, warn};
use openxr as xr;

const VIEW_TYPE: xr::ViewConfigurationType = xr::ViewConfigurationType::PRIMARY_STEREO;
const MAX_EYES: usize = 2;

/// Where the app looks for weights pushed by `adb push`.
///
/// Bundling 43 MB of f16 weights as an asset is the eventual answer; for
/// bring-up, a path outside the APK avoids a rebuild per weight change.
const WEIGHTS_PATH: &str = "/data/local/tmp/dinovision/model.safetensors";

/// Trained RGB decoder. When present the app shows a real reconstruction
/// instead of the PCA colouring — the roundtrip the project is for.
const DECODER_PATH: &str = "/data/local/tmp/dinovision/decoder.bin";

/// Encoder depth used with the decoder.
///
/// Measured: against a 3-layer encoder the decoder reconstructs at 20.94 dB
/// versus 19.82 dB against the full 12, and the encoder runs 3.69× faster
/// (37.9 ms against 139.7 ms on this device). The deep layers build semantic
/// invariance by discarding colour and texture, which is exactly what a
/// reconstruction needs back. The decoder weights are trained for this depth
/// and are not valid at any other.
const RECONSTRUCTION_LAYERS: usize = 3;

/// Minimum gap between inference submissions, in milliseconds, read from a
/// pushed file so it can be changed without rebuilding:
///
/// ```text
/// adb shell "echo 300 > /data/local/tmp/dinovision/inference_interval_ms"
/// ```
///
/// Inference and rendering share one Vulkan queue, so a long compute
/// submission delays the frame queued behind it. Left unthrottled the
/// worker resubmits the instant it finishes, so the GPU is never free and
/// the render loop is dragged down to the encoder's cadence. Raising this
/// trades feature-update rate for frame rate. A very large value disables
/// inference entirely, which is how the renderer's standalone cost is
/// measured.
const INTERVAL_PATH: &str = "/data/local/tmp/dinovision/inference_interval_ms";

/// How many submissions the encoder is split across, same override
/// mechanism as the interval.
const CHUNKS_PATH: &str = "/data/local/tmp/dinovision/submission_chunks";

/// One chunk per transformer layer, roughly. At ~135 ms for the whole
/// encoder that is ~11 ms of queue occupancy at a time, which fits inside a
/// 90 Hz frame budget instead of blowing through eleven of them.
const DEFAULT_CHUNKS: usize = 12;

fn read_chunks() -> usize {
    let n = std::fs::read_to_string(CHUNKS_PATH)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_CHUNKS);
    info!("submission chunks: {n}");
    n
}

/// Measured on a Quest 3S at 224², where the encoder takes ~135 ms:
///
/// | interval | render | inference |
/// |---------:|-------:|----------:|
/// |      off |  90 Hz |         — |
/// |   500 ms |  67 Hz |    2.0 Hz |
/// |   250 ms |  27 Hz |    3.7 Hz |
/// |        0 |  15 Hz |    7.6 Hz |
///
/// Render rate tracks `(1 - duty cycle) × 90 Hz` fairly closely, which is
/// the whole story: throttling does not avoid the stall, it just chooses
/// how often to pay it. 500 ms keeps rendering comfortable, and the view
/// is nearly static anyway.
const DEFAULT_INTERVAL_MS: u64 = 500;

fn read_interval() -> Duration {
    let ms = std::fs::read_to_string(INTERVAL_PATH)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_INTERVAL_MS);
    info!("inference interval: {ms} ms");
    Duration::from_millis(ms)
}

struct App {
    surface: gpu::XrSurface,
    view: GridView,
    worker: Worker,
    source: Box<dyn FrameSource>,
    config: Config,
    last_shown: u64,
    frames: u64,
    last_report: Instant,
    inference_count: u64,
    /// Minimum gap between inference submissions. See [`INTERVAL_PATH`].
    interval: Duration,
    last_submit: Instant,
}

impl App {
    fn new(context: &Arc<gpu::Context>, config: Config) -> Self {
        let surface = context
            .create_xr_surface()
            .expect("unable to create XR surface");

        // A trained decoder turns this into the actual roundtrip, at a
        // shallower and much cheaper encoder depth.
        let decoder_path = std::path::PathBuf::from(DECODER_PATH);
        let (config, display, view_grid) = if decoder_path.exists() {
            info!("reconstructing with {}", decoder_path.display());
            let config = config.with_layers(RECONSTRUCTION_LAYERS);
            let grid = config.image_size;
            (config, inference::Display::Reconstruction(decoder_path), grid)
        } else {
            let grid = config.grid();
            (config, inference::Display::PcaColour, grid)
        };
        let view = GridView::new(context, surface.format(), view_grid);

        // Real weights if they have been pushed, synthetic otherwise, so
        // the render path can be brought up before the checkpoint is on
        // the device.
        let weights_path = std::path::PathBuf::from(WEIGHTS_PATH);
        let weights = if weights_path.exists() {
            info!("using weights from {}", weights_path.display());
            Weights::SafeTensors(weights_path)
        } else {
            warn!(
                "no weights at {WEIGHTS_PATH} — running synthetic; \
                 adb push the checkpoint there for real features"
            );
            Weights::Synthetic
        };

        // Caching the compiled plan next to the weights turns a multi-second
        // startup into a load on every run after the first.
        let cache_path = std::path::PathBuf::from("/data/local/tmp/dinovision/plan.ron");
        let cache_dir_exists = cache_path.parent().is_some_and(|d| d.exists());
        let worker = inference::spawn(
            Arc::clone(context),
            config.clone(),
            weights,
            cache_dir_exists.then_some(cache_path),
            read_chunks(),
            display,
        );

        // The passthrough camera if it opens, the synthetic scene if not —
        // a missing runtime permission or an older Horizon OS should
        // degrade to something visible rather than a black screen.
        let source: Box<dyn FrameSource> = match dinovision::camera::PassthroughCamera::new(
            config.image_size,
            dinovision::camera::Eye::Left,
            (1280, 960),
        ) {
            Ok(camera) => {
                info!("passthrough camera open");
                Box::new(camera)
            }
            Err(e) => {
                warn!(
                    "passthrough camera unavailable ({e}); falling back to the test pattern. \
                     Grant it with: adb shell pm grant rust.dinovision_xr \
                     horizonos.permission.HEADSET_CAMERA"
                );
                Box::new(TestPattern::new(config.image_size))
            }
        };

        Self {
            surface,
            view,
            source,
            config,
            worker,
            last_shown: 0,
            frames: 0,
            last_report: Instant::now(),
            inference_count: 0,
            interval: read_interval(),
            last_submit: Instant::now(),
        }
    }

    fn render(&mut self, context: &gpu::Context, encoder: &mut gpu::CommandEncoder) {
        // Keep the worker fed. It reports not-ready while busy, and frames
        // offered meanwhile are dropped rather than queued — a queued frame
        // would be stale by the time it ran.
        if self.worker.is_ready()
            && self.last_submit.elapsed() >= self.interval
            && let Some(rgb) = self.source.next_frame()
        {
            let patches = dinovision::preprocess::patches_from_rgb8(rgb, &self.config);
            if self.worker.submit(patches) {
                self.last_submit = Instant::now();
            }
        }

        // Pick up a completed result, if there is a new one.
        let generation = self.worker.generation();
        if generation != self.last_shown
            && let Some(grid) = self.worker.latest()
        {
            self.view.upload(context, grid.patch_rgb());
            self.last_shown = generation;
            self.inference_count += 1;
        }

        let Some(frame) = self.surface.acquire_frame(context) else {
            return;
        };

        encoder.start();
        encoder.init_texture(frame.texture());

        let eyes = frame.xr_view_count().min(MAX_EYES as u32);
        for eye in 0..eyes {
            let mut pass = encoder.render("eye", gpu::RenderTargetSet {
                colors: &[gpu::RenderTarget {
                    view: frame.xr_texture_view(eye),
                    // The view covers every pixel, so clearing would only
                    // be wasted bandwidth on a tiler.
                    init_op: gpu::InitOp::DontCare,
                    finish_op: gpu::FinishOp::Store,
                }],
                depth_stencil: None,
            });
            self.view.draw(&mut pass);
        }

        encoder.present(frame);
        let _sync_point = context.submit(encoder);
        self.frames += 1;

        if self.last_report.elapsed() >= Duration::from_secs(5) {
            let secs = self.last_report.elapsed().as_secs_f64();
            let latency = self
                .worker
                .latest()
                .map(|g| g.latency_ms)
                .unwrap_or(f64::NAN);
            info!(
                "render {:.1} Hz | inference {:.1} Hz ({:.0} ms/frame)",
                self.frames as f64 / secs,
                self.inference_count as f64 / secs,
                latency,
            );
            self.frames = 0;
            self.inference_count = 0;
            self.last_report = Instant::now();
        }
    }

    fn destroy(mut self, context: &gpu::Context) {
        // Drop the worker first: it holds an `Arc<Context>` and must finish
        // any in-flight submission before the surface goes away.
        drop(self.worker);
        self.view.destroy(context);
        context.destroy_xr_surface(&mut self.surface);
    }
}

fn spawn_event_pump() -> Arc<AtomicBool> {
    let should_exit = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&should_exit);
    std::thread::spawn(move || {
        while let Some(event) = ndk_glue::poll_events() {
            if matches!(event, ndk_glue::Event::Destroy) {
                flag.store(true, Ordering::Relaxed);
                break;
            }
        }
    });
    should_exit
}

#[ndk_glue::main]
pub fn main() {
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("dinovision"),
    );
    std::panic::set_hook(Box::new(|info| log::error!("panic: {info}")));
    info!("=== dinovision starting ===");

    let entry = unsafe { xr::Entry::load().expect("no OpenXR loader") };
    entry.initialize_android_loader().unwrap();

    let available = entry.enumerate_extensions().unwrap();
    assert!(
        available.khr_vulkan_enable2,
        "runtime lacks XR_KHR_vulkan_enable2"
    );
    let mut extensions = xr::ExtensionSet::default();
    extensions.khr_vulkan_enable2 = true;
    extensions.khr_android_create_instance = true;

    let xr_instance = entry
        .create_instance(
            &xr::ApplicationInfo {
                application_name: "DinoVision",
                application_version: 0,
                engine_name: "Blade",
                engine_version: 0,
                api_version: xr::Version::new(1, 0, 0),
            },
            &extensions,
            &[],
        )
        .unwrap();
    let system = xr_instance
        .system(xr::FormFactor::HEAD_MOUNTED_DISPLAY)
        .unwrap();

    // One context, shared by the renderer and by meganeura. This is the
    // whole reason the crate pins meganeura's blade revision.
    let context = Arc::new(unsafe {
        gpu::Context::init(gpu::ContextDesc {
            xr: Some(gpu::XrDesc {
                instance: xr_instance.clone(),
                system_id: system,
            }),
            ..Default::default()
        })
        .expect("failed to initialize GPU context")
    });
    let info = context.device_information();
    info!("GPU: {} ({})", info.device_name, info.driver_name);

    // 224, measured. Desktop suggested 256 was nearly free (+15% time for
    // +30% tokens) because it was dispatch-bound there. On the Adreno it is
    // compute-bound, and 256 costs +51% — 85 ms versus 130 ms — for one
    // extra row and column of features. Not worth it.
    let config = Config::vits16().at_resolution(224);

    let mut encoder = context.create_command_encoder(gpu::CommandEncoderDesc {
        name: "dinovision",
        buffer_count: 2,
        manual_barriers: false,
    });

    let mut app: Option<App> = None;
    let should_exit = spawn_event_pump();
    let mut events = xr::EventDataBuffer::new();

    'main: loop {
        if should_exit.load(Ordering::Relaxed) {
            break 'main;
        }

        while let Some(event) = xr_instance.poll_event(&mut events).unwrap() {
            use xr::Event::*;
            match event {
                SessionStateChanged(e) => {
                    info!("XR session state: {:?}", e.state());
                    match e.state() {
                        xr::SessionState::READY => {
                            if app.is_none() {
                                app = Some(App::new(&context, config.clone()));
                            }
                            context.xr_session().unwrap().begin(VIEW_TYPE).unwrap();
                        }
                        xr::SessionState::STOPPING => {
                            context.xr_session().unwrap().end().unwrap();
                            if let Some(app) = app.take() {
                                app.destroy(&context);
                            }
                        }
                        xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => break 'main,
                        _ => {}
                    }
                }
                InstanceLossPending(_) => break 'main,
                _ => {}
            }
        }

        match &mut app {
            Some(app) => app.render(&context, &mut encoder),
            // Not in session yet; idle rather than spin.
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    }

    if let Some(app) = app.take() {
        app.destroy(&context);
    }
    context.destroy_command_encoder(&mut encoder);
    info!("=== dinovision stopped ===");
}
