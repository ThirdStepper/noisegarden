struct Params {
    levels: u32,
}

;

@group(0) @binding(0)
var input_tex: texture_2d<f32>;

@group(0) @binding(1)
var output_tex: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(2)
var<uniform> params: Params;

fn quantize(v: f32, step: f32) -> f32 {
    let idx = round(v / step);
    return clamp(idx * step, 0.0, 1.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(input_tex);
    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }

    let coord = vec2<i32>(gid.xy);
    let color = textureLoad(input_tex, coord, 0);

    let levels = max(params.levels, 2u);
    let step = 1.0 / f32(levels - 1u);

    let r = quantize(color.r, step);
    let g = quantize(color.g, step);
    let b = quantize(color.b, step);

    textureStore(output_tex, coord, vec4<f32>(r, g, b, 1.0));
}