use eframe::egui::ColorImage;
use image::DynamicImage;

use super::{Filter, GpuFilter};
use crate::gpu::{ self, GpuFilterImpl };

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PosterizeParams {
    levels: u32,
}

#[derive(Clone, Copy)]
pub struct Posterize {
    pub levels: u8,
}

impl Default for Posterize {
    fn default() -> Self {
        Self { levels: 4 }
    }
}

impl GpuFilterImpl for Posterize {
    type Params = PosterizeParams;

    fn shader_source(&self) -> &'static str {
        include_str!("shaders/posterize.wgsl")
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

impl Filter for Posterize {
    fn name(&self) -> &'static str {
        "Posterize"
    }

    fn ui(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        let mut changed = false;
        ui.label("Levels");
        changed |= ui.add(eframe::egui::Slider::new(&mut self.levels, 1..=16)).changed();
        changed
    }

    fn apply(&self, src: &DynamicImage) -> ColorImage {
        gpu::apply_compute_filter(self, src)
    }
}

// mark as GPU-accelerated filter
impl GpuFilter for Posterize {}
