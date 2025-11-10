use eframe::egui::ColorImage;
use image::DynamicImage;

/// Trait for GPU-accelerated image filters
pub trait GpuFilter {
    /// Returns the display name of the filter
    fn name(&self) -> &'static str;

    /// Draws parameter controls in the UI; returns true if parameters changed
    fn ui(&mut self, ui: &mut eframe::egui::Ui) -> bool;

    /// Applies the filter to an image using GPU acceleration
    fn apply(&self, src: &DynamicImage) -> ColorImage;
}

pub mod posterize_gpu;
