//! Drawing the coloured feature grid to an eye buffer.
//!
//! Deliberately tiny: a full-screen triangle and a `grid x grid x 3` float
//! buffer. The renderer runs at the headset's refresh rate regardless of
//! how slowly inference produces new grids, so the expensive part of the
//! frame is never on the display path.

use blade_graphics as gpu;

use crate::pca::COMPONENTS;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    grid: u32,
    pad: [u32; 3],
}

#[derive(blade_macros::ShaderData)]
struct ViewData {
    params: gpu::BufferPiece,
    cells: gpu::BufferPiece,
}

/// Renders the latest feature grid full-screen.
pub struct GridView {
    pipeline: gpu::RenderPipeline,
    params_buf: gpu::Buffer,
    cells_buf: gpu::Buffer,
    grid: usize,
}

impl GridView {
    /// `color_format` must match the eye buffer being rendered into —
    /// on an XR surface, `XrSurface::format()`.
    pub fn new(context: &gpu::Context, color_format: gpu::TextureFormat, grid: usize) -> Self {
        let shader = context.create_shader(gpu::ShaderDesc {
            source: include_str!("shaders/grid_view.wgsl"),
            naga_module: None,
        });
        let data_layout = <ViewData as gpu::ShaderData>::layout();
        let pipeline = context.create_render_pipeline(gpu::RenderPipelineDesc {
            name: "grid-view",
            data_layouts: &[&data_layout],
            vertex: shader.at("vs_main"),
            vertex_fetches: &[],
            primitive: gpu::PrimitiveState::default(),
            // The view covers every pixel, so there is nothing to depth-test
            // against and no depth buffer to allocate.
            depth_stencil: None,
            fragment: Some(shader.at("fs_main")),
            color_targets: &[gpu::ColorTargetState::from(color_format)],
            multisample_state: gpu::MultisampleState::default(),
        });

        let params_buf = context.create_buffer(gpu::BufferDesc {
            name: "grid-view-params",
            size: std::mem::size_of::<Params>() as u64,
            memory: gpu::Memory::Shared,
        });
        let cells_buf = context.create_buffer(gpu::BufferDesc {
            name: "grid-view-cells",
            size: (grid * grid * COMPONENTS * std::mem::size_of::<f32>()) as u64,
            memory: gpu::Memory::Shared,
        });

        let mut view = Self {
            pipeline,
            params_buf,
            cells_buf,
            grid,
        };
        unsafe {
            *(view.params_buf.data() as *mut Params) = Params {
                grid: grid as u32,
                pad: [0; 3],
            };
        }
        context.sync_buffer(view.params_buf);
        // A mid-grey field, so a failure to ever produce a result looks
        // like "no data" rather than like a working black-and-nothing view.
        view.upload(context, &vec![0.5; grid * grid * COMPONENTS]);
        view
    }

    /// Replace the displayed grid. `rgb` is `[grid * grid, 3]`, row-major.
    pub fn upload(&mut self, context: &gpu::Context, rgb: &[f32]) {
        let expected = self.grid * self.grid * COMPONENTS;
        debug_assert_eq!(rgb.len(), expected, "grid payload is the wrong size");
        let n = rgb.len().min(expected);
        unsafe {
            std::ptr::copy_nonoverlapping(rgb.as_ptr(), self.cells_buf.data() as *mut f32, n);
        }
        context.sync_buffer(self.cells_buf);
    }

    /// Draw into an already-started render pass.
    pub fn draw(&self, pass: &mut gpu::RenderCommandEncoder) {
        let mut encoder = pass.with(&self.pipeline);
        encoder.bind(
            0,
            &ViewData {
                params: self.params_buf.into(),
                cells: self.cells_buf.into(),
            },
        );
        encoder.draw(0, 3, 0, 1);
    }

    pub fn destroy(mut self, context: &gpu::Context) {
        context.destroy_buffer(self.cells_buf);
        context.destroy_buffer(self.params_buf);
        context.destroy_render_pipeline(&mut self.pipeline);
    }
}
