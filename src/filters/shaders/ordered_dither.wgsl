struct Params {
    levels: u32,
    algo: u32,
    matrix_size: u32,
    _pad: u32,
}

;

@group(0) @binding(0)
var input_tex: texture_2d<f32>;

@group(0) @binding(1)
var output_tex: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(2)
var<uniform> params: Params;

var<private> BAYER2X2: array<f32, 4> = array<f32, 4>(0.0, 2.0, 3.0, 1.0,);

var<private> BAYER4X4: array<f32, 16> = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0,);

fn bayer_threshold(coord: vec2<u32>) -> f32 {
    let algo = params.algo;
    if (algo == 0u) {
        let x = coord.x % 2u;
        let y = coord.y % 2u;
        let idx = y * 2u + x;

        // normalize to [0,1]
        return (BAYER2X2[idx] + 0.5) / 4.0;
    }
    else {
        let x = coord.x % 4u;
        let y = coord.y % 4u;
        let idx = y * 4u + x;
        return (BAYER4X4[idx] + 0.5) / 16.0;
    }
}

fn dither_channel(v: f32, coord: vec2<u32>) -> f32 {
    let levels = max(params.levels, 2u);
    let lv = f32(levels - 1u);

    let value = v * lv;
    let base = floor(value);
    let frac = value - base;

    let t = bayer_threshold(coord);
    var idx = base;
    if (frac > t) {
        idx = min(idx + 1.0, lv);
    }

    return idx / lv;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(input_tex);

    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }

    let coord_i = vec2<i32>(gid.xy);
    let coord_u = gid.xy;
    let color = textureLoad(input_tex, coord_i, 0);

    let r = dither_channel(color.r, coord_u);
    let g = dither_channel(color.g, coord_u);
    let b = dither_channel(color.b, coord_u);

    textureStore(output_tex, coord_i, vec4<f32>(r, g, b, 1.0));
}