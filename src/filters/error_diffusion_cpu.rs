use eframe::egui::ColorImage;
use image::DynamicImage;

use super::Filter;

/// error diffusion dithering algorithms
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ErrorDiffusionAlgorithm {
    FloydSteinberg,
    Atkinson,
    Sierra,
    SierraLite,
    Burkes,
    Stucki,
}

impl ErrorDiffusionAlgorithm {
    pub fn label(&self) -> &'static str {
        match self {
            ErrorDiffusionAlgorithm::FloydSteinberg => "Floyd-Steinberg",
            ErrorDiffusionAlgorithm::Atkinson => "Atkinson",
            ErrorDiffusionAlgorithm::Sierra => "Sierra",
            ErrorDiffusionAlgorithm::SierraLite => "Sierra Lite",
            ErrorDiffusionAlgorithm::Burkes => "Burkes",
            ErrorDiffusionAlgorithm::Stucki => "Stucki",
        }
    }
}

#[derive(Clone, Copy)]
pub struct ErrorDiffusion {
    pub levels: u8,
    pub algorithm: ErrorDiffusionAlgorithm,
}

impl Default for ErrorDiffusion {
    fn default() -> Self {
        Self {
            levels: 4,
            algorithm: ErrorDiffusionAlgorithm::FloydSteinberg,
        }
    }
}

impl ErrorDiffusion {
    /// apply floyd-steinberg error diffusion dithering
    fn apply_floyd_steinberg(&self, src: &DynamicImage) -> ColorImage {
        let rgba = src.to_rgba8();
        let (w, h) = rgba.dimensions();
        let w_usize = w as usize;
        let h_usize = h as usize;

        let mut error_accumulation_buffer: Vec<[f32; 3]> = rgba
            .pixels()
            .map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0])
            .collect();

        let levels = self.levels.max(2) as f32;
        let step = 1.0 / (levels - 1.0);

        for y in 0..h_usize {
            for x in 0..w_usize {
                let idx = y * w_usize + x;

                for c in 0..3 {
                    let old_val = error_accumulation_buffer[idx][c];
                    let new_val = ((old_val / step).round() * step).clamp(0.0, 1.0);
                    let error = old_val - new_val;

                    error_accumulation_buffer[idx][c] = new_val;

                    // diffuse error to neighbors using floyd-steinberg kernel:
                    //        X   7/16
                    // 3/16  5/16  1/16

                    if x + 1 < w_usize {
                        error_accumulation_buffer[idx + 1][c] += error * (7.0 / 16.0);
                    }

                    if y + 1 < h_usize {
                        let next_row_idx = (y + 1) * w_usize + x;

                        if x > 0 {
                            error_accumulation_buffer[next_row_idx - 1][c] += error * (3.0 / 16.0);
                        }

                        error_accumulation_buffer[next_row_idx][c] += error * (5.0 / 16.0);

                        if x + 1 < w_usize {
                            error_accumulation_buffer[next_row_idx + 1][c] += error * (1.0 / 16.0);
                        }
                    }
                }
            }
        }

        let pixels: Vec<u8> = error_accumulation_buffer
            .iter()
            .flat_map(|rgb| {
                let r = (rgb[0].clamp(0.0, 1.0) * 255.0) as u8;
                let g = (rgb[1].clamp(0.0, 1.0) * 255.0) as u8;
                let b = (rgb[2].clamp(0.0, 1.0) * 255.0) as u8;
                [r, g, b, 255u8]
            })
            .collect();

        ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &pixels)
    }

    /// stub for atkinson dithering
    /// todo: implement atkinson error diffusion
    ///
    /// atkinson kernel (only diffuses 3/4 of error):
    ///        X   1/8  1/8
    /// 1/8   1/8  1/8
    ///       1/8
    fn apply_atkinson(&self, src: &DynamicImage) -> ColorImage {
        // todo: user to implement
        // for now, fall back to floyd-steinberg
        self.apply_floyd_steinberg(src)
    }

    /// stub for sierra dithering
    /// todo: implement sierra error diffusion
    ///
    /// sierra kernel:
    ///             X    5/32  3/32
    /// 2/32  4/32  5/32  4/32  2/32
    ///       2/32  3/32  2/32
    fn apply_sierra(&self, src: &DynamicImage) -> ColorImage {
        // todo: user to implement
        // for now, fall back to floyd-steinberg
        self.apply_floyd_steinberg(src)
    }

    /// stub for sierra lite dithering
    /// todo: implement sierra lite error diffusion
    ///
    /// sierra lite kernel:
    ///       X   2/4
    /// 1/4   1/4
    fn apply_sierra_lite(&self, src: &DynamicImage) -> ColorImage {
        // todo: user to implement
        // for now, fall back to floyd-steinberg
        self.apply_floyd_steinberg(src)
    }

    /// stub for burkes dithering
    /// todo: implement burkes error diffusion
    ///
    /// burkes kernel:
    ///             X    8/32  4/32
    /// 2/32  4/32  8/32  4/32  2/32
    fn apply_burkes(&self, src: &DynamicImage) -> ColorImage {
        // todo: user to implement
        // for now, fall back to floyd-steinberg
        self.apply_floyd_steinberg(src)
    }

    /// stub for stucki dithering
    /// todo: implement stucki error diffusion
    ///
    /// stucki kernel:
    ///             X    8/42  4/42
    /// 2/42  4/42  8/42  4/42  2/42
    /// 1/42  2/42  4/42  2/42  1/42
    fn apply_stucki(&self, src: &DynamicImage) -> ColorImage {
        // todo: user to implement
        // for now, fall back to floyd-steinberg
        self.apply_floyd_steinberg(src)
    }
}

impl Filter for ErrorDiffusion {
    fn name(&self) -> &'static str {
        "Error Diffusion"
    }

    fn ui(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        let mut changed = false;

        ui.label("Levels");
        changed |= ui.add(eframe::egui::Slider::new(&mut self.levels, 2..=8)).changed();

        eframe::egui::ComboBox
            ::from_label("Algorithm")
            .selected_text(self.algorithm.label())
            .show_ui(ui, |ui| {
                changed |= ui
                    .selectable_value(
                        &mut self.algorithm,
                        ErrorDiffusionAlgorithm::FloydSteinberg,
                        "Floyd-Steinberg"
                    )
                    .changed();
                changed |= ui
                    .selectable_value(
                        &mut self.algorithm,
                        ErrorDiffusionAlgorithm::Atkinson,
                        "Atkinson (TODO)"
                    )
                    .changed();
                changed |= ui
                    .selectable_value(
                        &mut self.algorithm,
                        ErrorDiffusionAlgorithm::Sierra,
                        "Sierra (TODO)"
                    )
                    .changed();
                changed |= ui
                    .selectable_value(
                        &mut self.algorithm,
                        ErrorDiffusionAlgorithm::SierraLite,
                        "Sierra Lite (TODO)"
                    )
                    .changed();
                changed |= ui
                    .selectable_value(
                        &mut self.algorithm,
                        ErrorDiffusionAlgorithm::Burkes,
                        "Burkes (TODO)"
                    )
                    .changed();
                changed |= ui
                    .selectable_value(
                        &mut self.algorithm,
                        ErrorDiffusionAlgorithm::Stucki,
                        "Stucki (TODO)"
                    )
                    .changed();
            });

        changed
    }

    fn apply(&self, src: &DynamicImage) -> ColorImage {
        match self.algorithm {
            ErrorDiffusionAlgorithm::FloydSteinberg => self.apply_floyd_steinberg(src),
            ErrorDiffusionAlgorithm::Atkinson => self.apply_atkinson(src),
            ErrorDiffusionAlgorithm::Sierra => self.apply_sierra(src),
            ErrorDiffusionAlgorithm::SierraLite => self.apply_sierra_lite(src),
            ErrorDiffusionAlgorithm::Burkes => self.apply_burkes(src),
            ErrorDiffusionAlgorithm::Stucki => self.apply_stucki(src),
        }
    }
}
