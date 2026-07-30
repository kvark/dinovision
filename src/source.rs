//! Where frames come from.
//!
//! The passthrough camera is not wired up yet, so this exists mainly as the
//! seam it will slot into: the XR loop pulls from a [`FrameSource`] and does
//! not care whether the pixels came from a camera or were made up.
//!
//! Until then [`TestPattern`] provides something with real spatial
//! structure. That matters more than it sounds — a flat or noisy image
//! makes every patch feature statistically identical, so the PCA colouring
//! would look plausible while proving nothing. A scene with distinct
//! regions shows immediately whether features are tracking content.

/// A source of square RGB8 frames at the encoder's input resolution.
pub trait FrameSource {
    /// Side length in pixels; must match `Config::image_size`.
    fn size(&self) -> usize;

    /// The next frame as interleaved RGB8, `[size, size, 3]`, or `None`
    /// when nothing new is available.
    fn next_frame(&mut self) -> Option<&[u8]>;
}

/// A moving synthetic scene: coloured discs drifting over a gradient, with
/// a checkerboard patch for high-frequency contrast.
///
/// Deliberately built from a few large, distinctly-coloured regions, since
/// that is what DINO features separate well and therefore what makes the
/// PCA view legible while bringing the pipeline up.
pub struct TestPattern {
    size: usize,
    buf: Vec<u8>,
    frame: u32,
}

impl TestPattern {
    pub fn new(size: usize) -> Self {
        Self {
            size,
            buf: vec![0; size * size * 3],
            frame: 0,
        }
    }

    fn render(&mut self) {
        let size = self.size;
        let t = self.frame as f32 * 0.02;
        // Three discs on circular paths, each a saturated primary so the
        // top principal components have something unambiguous to separate.
        let discs = [
            (0.30 + 0.18 * t.cos(), 0.30 + 0.18 * t.sin(), 0.16, [230u8, 60, 50]),
            (0.70 + 0.15 * (t * 0.7 + 2.0).cos(), 0.35 + 0.15 * (t * 0.7).sin(), 0.13, [60, 200, 90]),
            (0.50 + 0.20 * (t * 0.5 + 4.0).sin(), 0.72 + 0.10 * (t * 0.9).cos(), 0.15, [70, 110, 235]),
        ];

        for y in 0..size {
            let v = y as f32 / size as f32;
            for x in 0..size {
                let u = x as f32 / size as f32;

                // Background: a slow vertical gradient.
                let mut rgb = [
                    (40.0 + 60.0 * v) as u8,
                    (50.0 + 40.0 * (1.0 - v)) as u8,
                    (70.0 + 50.0 * v) as u8,
                ];

                // A checkerboard corner, for a region whose texture differs
                // from everything else without its colour doing so.
                if u > 0.72 && v > 0.72 {
                    let cell = ((x / 8) + (y / 8)) % 2;
                    let shade = if cell == 0 { 200 } else { 90 };
                    rgb = [shade, shade, shade];
                }

                for &(cx, cy, r, color) in &discs {
                    let dx = u - cx;
                    let dy = v - cy;
                    if dx * dx + dy * dy < r * r {
                        rgb = color;
                    }
                }

                let i = (y * size + x) * 3;
                self.buf[i] = rgb[0];
                self.buf[i + 1] = rgb[1];
                self.buf[i + 2] = rgb[2];
            }
        }
    }
}

impl FrameSource for TestPattern {
    fn size(&self) -> usize {
        self.size
    }

    fn next_frame(&mut self) -> Option<&[u8]> {
        self.render();
        self.frame = self.frame.wrapping_add(1);
        Some(&self.buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pattern_has_spatial_structure() {
        let mut src = TestPattern::new(224);
        let frame = src.next_frame().unwrap().to_vec();
        assert_eq!(frame.len(), 224 * 224 * 3);

        // A uniform image would make the whole exercise meaningless, so
        // check there is real variation to encode.
        let mean = frame.iter().map(|&b| b as f64).sum::<f64>() / frame.len() as f64;
        let var = frame
            .iter()
            .map(|&b| (b as f64 - mean).powi(2))
            .sum::<f64>()
            / frame.len() as f64;
        assert!(var > 400.0, "test pattern is too flat: variance {var:.1}");
    }

    #[test]
    fn test_pattern_animates() {
        let mut src = TestPattern::new(64);
        let a = src.next_frame().unwrap().to_vec();
        for _ in 0..20 {
            src.next_frame();
        }
        let b = src.next_frame().unwrap().to_vec();
        assert_ne!(a, b, "frames are identical; the scene is not moving");
    }
}
