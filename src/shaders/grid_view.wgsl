// Full-screen view of the DINO feature grid.
//
// One quad covering the eye buffer, coloured by bilinear interpolation over
// the grid x grid patch colours. At 14x14 across a whole field of view the
// result is extremely soft; that softness is the honest resolution of the
// representation, not a filtering artefact.

struct Params {
    grid: u32,
    // Storage buffers want a 16-byte-aligned struct; keep the padding
    // explicit rather than relying on the layout rules.
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
var<storage, read> params: Params;
var<storage, read> cells: array<f32>;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    // Full-screen triangle rather than two triangles: no diagonal seam,
    // and one fewer vertex to no purpose.
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    var out: VsOut;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    // Blade sets a negative-height viewport ("always flipped y", see
    // `Viewport::to_vk`), so clip y = +1 is the *top* of the framebuffer
    // rather than the bottom as raw Vulkan would have it. Row 0 of the grid
    // is the top of the image, so v has to be negated to meet it. Without
    // this the whole view is upside down.
    out.uv = vec2<f32>(x, -y) * 0.5 + 0.5;
    return out;
}

fn cell(ix: i32, iy: i32) -> vec3<f32> {
    let g = i32(params.grid);
    let x = clamp(ix, 0, g - 1);
    let y = clamp(iy, 0, g - 1);
    let base = u32((y * g + x) * 3);
    return vec3<f32>(cells[base], cells[base + 1u], cells[base + 2u]);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let p = in.uv * f32(params.grid) - 0.5;
    let corner = floor(p);
    let frac = p - corner;
    let ix = i32(corner.x);
    let iy = i32(corner.y);

    let top = mix(cell(ix, iy), cell(ix + 1, iy), frac.x);
    let bottom = mix(cell(ix, iy + 1), cell(ix + 1, iy + 1), frac.x);
    let rgb = clamp(mix(top, bottom, frac.y), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb, 1.0);
}
