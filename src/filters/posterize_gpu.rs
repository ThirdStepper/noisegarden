use eframe::egui::ColorImage;
use image::DynamicImage;

use super::GpuFilter;
use crate::gpu::{ self, GpuFilterImpl };

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PosterizeParams {
    levels: u32,
}

#[derive(Clone, Copy)]
pub struct Posterize {
    pub levels: u8, // per channel levels (2..=8 for now)
}

impl Default for Posterize {
    fn default() -> Self {
        Self { levels: 4 }
    }
}

impl GpuFilterImpl for Posterize {
    type Params = PosterizeParams;

    fn shader_source(&self) -> &'static str {
        r#"
struct Params {
    levels: u32,
};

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

    textureStore(output_tex, coord, vec4<f32>(r, g, b, color.a));
}
"#
    }

    fn params(&self) -> Self::Params {
        PosterizeParams {
            levels: self.levels.max(2) as u32,
        }
    }

    fn shader_label(&self) -> &'static str {
        "posterize-shader"
    }
}

impl GpuFilter for Posterize {
    fn name(&self) -> &'static str {
        "Posterize"
    }

    fn ui(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        let mut changed = false;
        ui.label("Levels");
        changed |= ui.add(eframe::egui::Slider::new(&mut self.levels, 2..=8)).changed();
        changed
    }

    fn apply(&self, src: &DynamicImage) -> ColorImage {
        gpu::apply_compute_filter(self, src)
    }
}
