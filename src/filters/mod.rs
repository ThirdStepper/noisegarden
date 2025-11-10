use eframe::egui::ColorImage;
use image::DynamicImage;

/// common trait for all image filters (GPU and CPU)
pub trait Filter {
    /// returns the display name of the filter
    fn name(&self) -> &'static str;

    /// draws parameter controls in the UI; returns true if parameters changed
    fn ui(&mut self, ui: &mut eframe::egui::Ui) -> bool;

    /// applies the filter to an image
    fn apply(&self, src: &DynamicImage) -> ColorImage;
}

/// trait for GPU-accelerated image filters (extends filter)
pub trait GpuFilter: Filter {}

pub mod posterize_gpu;
pub mod ordered_dither_gpu;
pub mod error_diffusion_cpu;
