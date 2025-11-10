use eframe::egui::ColorImage;
use image::DynamicImage;

use super::{Filter, GpuFilter};
use crate::gpu::{ self, GpuFilterImpl };

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OrderedDitherParams {
    levels: u32,
    algo: u32,
    matrix_size: u32,
    _pad: u32,
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BayerMatrix {
    Bayer2x2 = 0,
    Bayer4x4 = 1,
    // todo: bayer 8x8 = 2
}

impl BayerMatrix {
    pub fn label(&self) -> &'static str {
        match self {
            BayerMatrix::Bayer2x2 => "Bayer 2x2",
            BayerMatrix::Bayer4x4 => "Bayer 4x4",
        }
    }

    pub fn matrix_size(&self) -> u32 {
        match self {
            BayerMatrix::Bayer2x2 => 2,
            BayerMatrix::Bayer4x4 => 4,
        }
    }

    pub fn code(&self) -> u32 {
        *self as u32
    }
}

#[derive(Clone, Copy)]
pub struct OrderedDither {
    pub levels: u8,
    pub algorithm: BayerMatrix,
}

impl Default for OrderedDither {
    fn default() -> Self {
        Self {
            levels: 4,
            algorithm: BayerMatrix::Bayer4x4,
        }
    }
}

impl GpuFilterImpl for OrderedDither {
    type Params = OrderedDitherParams;

    fn shader_source(&self) -> &'static str {
        include_str!("shaders/ordered_dither.wgsl")
    }

    fn params(&self) -> Self::Params {
        OrderedDitherParams {
            levels: self.levels.max(2) as u32,
            algo: self.algorithm.code(),
            matrix_size: self.algorithm.matrix_size(),
            _pad: 0,
        }
    }

    fn shader_label(&self) -> &'static str {
        "ordered-dither-shader"
    }
}

impl Filter for OrderedDither {
    fn name(&self) -> &'static str {
        "Ordered Dither"
    }

    fn ui(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        let mut changed = false;

        ui.label("Levels");
        changed |= ui.add(eframe::egui::Slider::new(&mut self.levels, 2..=8)).changed();

        eframe::egui::ComboBox
            ::from_label("Matrix")
            .selected_text(self.algorithm.label())
            .show_ui(ui, |ui| {
                changed |= ui
                    .selectable_value(&mut self.algorithm, BayerMatrix::Bayer2x2, "Bayer 2x2")
                    .changed();
                changed |= ui
                    .selectable_value(&mut self.algorithm, BayerMatrix::Bayer4x4, "Bayer 4x4")
                    .changed();
            });

        changed
    }

    fn apply(&self, src: &DynamicImage) -> ColorImage {
        gpu::apply_compute_filter(self, src)
    }
}

// mark as GPU-accelerated filter
impl GpuFilter for OrderedDither {}
