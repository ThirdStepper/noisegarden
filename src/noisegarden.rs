use std::path::PathBuf;

use eframe::{ self, egui };
use egui::{ ColorImage, TextureHandle };
use image::{ DynamicImage, RgbaImage };

use crate::filters::{
    Filter,
    posterize_gpu::Posterize,
    ordered_dither_gpu::OrderedDither,
    error_diffusion_cpu::ErrorDiffusion,
};

// filter registry for creating new layers
#[derive(Debug, Clone, Copy)]
pub enum FilterKind {
    Posterize,
    OrderedDither,
    ErrorDiffusion,
    // future filters: brightness, contrast, blur, etc.
}

impl FilterKind {
    pub fn name(&self) -> &'static str {
        match self {
            FilterKind::Posterize => "Posterize",
            FilterKind::OrderedDither => "Ordered Dither",
            FilterKind::ErrorDiffusion => "Error Diffusion",
        }
    }

    pub fn create(&self) -> Box<dyn Filter> {
        match self {
            FilterKind::Posterize => Box::new(Posterize::default()),
            FilterKind::OrderedDither => Box::new(OrderedDither::default()),
            FilterKind::ErrorDiffusion => Box::new(ErrorDiffusion::default()),
        }
    }

    pub const ALL: &'static [FilterKind] = &[
        FilterKind::Posterize,
        FilterKind::OrderedDither,
        FilterKind::ErrorDiffusion,
    ];
}

pub struct NoiseGarden {
    original: Option<DynamicImage>,
    displayed: Option<ColorImage>,
    texture: Option<TextureHandle>,

    layers: Vec<Layer>,

    show_layers_window: bool,
    selected_layer: Option<usize>,
}

impl Default for NoiseGarden {
    fn default() -> Self {
        Self {
            original: None,
            displayed: None,
            texture: None,
            layers: vec![Layer::new(Box::new(Posterize::default()))],
            show_layers_window: true,
            selected_layer: None,
        }
    }
}

pub struct Layer {
    enabled: bool,
    filter: Box<dyn Filter>,
}

impl Layer {
    pub fn new(filter: Box<dyn Filter>) -> Self {
        Self {
            enabled: true,
            filter,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn toggle_enabled(&mut self) {
        self.enabled = !self.enabled;
    }

    pub fn name(&self) -> &'static str {
        self.filter.name()
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) -> bool {
        self.filter.ui(ui)
    }

    pub fn apply(&self, src: &DynamicImage) -> ColorImage {
        self.filter.apply(src)
    }
}

impl NoiseGarden {
    fn load_image_from_path(&mut self, ctx: &egui::Context, path: &PathBuf) {
        match image::open(path) {
            Ok(img) => {
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                let pixels: Vec<u8> = rgba
                    .pixels()
                    .flat_map(|p| p.0)
                    .collect();

                let color_image = ColorImage::from_rgba_unmultiplied(
                    [w as usize, h as usize],
                    &pixels
                );

                self.original = Some(img);
                self.displayed = Some(color_image.clone());

                self.texture = Some(
                    ctx.load_texture("filtered_image", color_image, egui::TextureOptions::LINEAR)
                );

                self.recompute_filtered_image(ctx);
            }
            Err(err) => {
                eprintln!("Failed to load image: {err}");
            }
        }
    }

    fn recompute_filtered_image(&mut self, ctx: &egui::Context) {
        let Some(ref img) = self.original else {
            return;
        };

        let mut color_image = dynamic_to_color_image(img);

        // chain apply only enabled layers in order
        let enabled_layers: Vec<&Layer> = self.layers
            .iter()
            .filter(|l| l.is_enabled())
            .collect();

        if !enabled_layers.is_empty() {
            let mut working_dyn = img.clone();
            for (idx, layer) in enabled_layers.iter().enumerate() {
                let ci = layer.apply(&working_dyn);

                // if there's another layer after this, convert back to DynamicImage
                if idx + 1 < enabled_layers.len() {
                    working_dyn = color_image_to_dynamic(&ci);
                }
                color_image = ci;
            }
        }

        self.displayed = Some(color_image.clone());

        if let Some(tex) = &mut self.texture {
            tex.set(color_image, egui::TextureOptions::LINEAR);
        } else {
            self.texture = Some(
                ctx.load_texture("filtered_image", color_image, egui::TextureOptions::LINEAR)
            );
        }
    }

    fn _dynamic_to_color_image(img: &DynamicImage) -> ColorImage {
        dynamic_to_color_image(img)
    }
}

fn dynamic_to_color_image(img: &DynamicImage) -> ColorImage {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba)
}

fn color_image_to_dynamic(ci: &ColorImage) -> DynamicImage {
    let w = ci.size[0] as u32;
    let h = ci.size[1] as u32;
    let mut bytes = Vec::with_capacity((w * h * 4) as usize);

    for c in &ci.pixels {
        let [r, g, b, a] = c.to_srgba_unmultiplied();
        bytes.extend_from_slice(&[r, g, b, a]);
    }

    let rgba = RgbaImage::from_raw(w, h, bytes).expect("ColorImage buffer dimensions mismatch");
    DynamicImage::ImageRgba8(rgba)
}

impl eframe::App for NoiseGarden {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::TopBottomPanel::top("top_panel").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("NoiseGarden");

                if ui.button("Load Image").clicked() {
                    if
                        let Some(path) = rfd::FileDialog
                            ::new()
                            .add_filter(
                                "Images",
                                &["png", "jpg", "jpeg", "bmp", "gif", "tga", "tif", "tiff", "webp"]
                            )
                            .pick_file()
                    {
                        self.load_image_from_path(ctx, &path);
                    }
                }

                ui.separator();
                if ui.button("Layers").clicked() {
                    self.show_layers_window = !self.show_layers_window;
                }
            });
        });

        if self.show_layers_window {
            egui::Window
                ::new("Layers")
                .resizable(true)
                .scroll(false)
                .collapsible(false)
                .default_size([320.0, 480.0])
                .min_height(200.0)
                .show(ctx, |ui| {
                    let mut needs_recompute = false;

                    ui.horizontal(|ui| {
                        ui.menu_button("+ Add Layer", |ui| {
                            for filter_kind in FilterKind::ALL {
                                if ui.button(filter_kind.name()).clicked() {
                                    self.layers.push(Layer::new(filter_kind.create()));
                                    needs_recompute = true;
                                    ui.close();
                                }
                            }
                        });

                        ui.separator();

                        if
                            ui
                                .button("Duplicate")
                                .on_hover_text("Duplicate selected layer")
                                .clicked()
                        {
                            if let Some(idx) = self.selected_layer {
                                if idx < self.layers.len() {
                                    let filter_name = self.layers[idx].name();
                                    for filter_kind in FilterKind::ALL {
                                        if filter_kind.name() == filter_name {
                                            self.layers.insert(
                                                idx + 1,
                                                Layer::new(filter_kind.create())
                                            );
                                            self.selected_layer = Some(idx + 1);
                                            needs_recompute = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        if ui.button("Delete").on_hover_text("Delete selected layer").clicked() {
                            if let Some(idx) = self.selected_layer {
                                if idx < self.layers.len() {
                                    self.layers.remove(idx);
                                    if self.layers.is_empty() {
                                        self.selected_layer = None;
                                    } else if idx >= self.layers.len() {
                                        self.selected_layer = Some(self.layers.len() - 1);
                                    }
                                    needs_recompute = true;
                                }
                            }
                        }

                        if ui.button("^").on_hover_text("Move selected layer up").clicked() {
                            if let Some(idx) = self.selected_layer {
                                if idx > 0 && idx < self.layers.len() {
                                    self.layers.swap(idx, idx - 1);
                                    self.selected_layer = Some(idx - 1);
                                    needs_recompute = true;
                                }
                            }
                        }

                        if ui.button("v").on_hover_text("Move selected layer down").clicked() {
                            if let Some(idx) = self.selected_layer {
                                if idx + 1 < self.layers.len() {
                                    self.layers.swap(idx, idx + 1);
                                    self.selected_layer = Some(idx + 1);
                                    needs_recompute = true;
                                }
                            }
                        }
                    });

                    ui.separator();

                    let scroll_height = ui.available_height();
                    egui::ScrollArea
                        ::vertical()
                        .max_height(scroll_height)
                        .show(ui, |ui| {
                            let mut layer_to_delete: Option<usize> = None;

                            if self.layers.is_empty() {
                                ui.vertical_centered(|ui| {
                                    ui.add_space(20.0);
                                    if self.original.is_none() {
                                        ui.label("Load an image to preview layers");
                                    } else {
                                        ui.label("Add a layer to get started");
                                    }
                                });
                            } else {
                                for i in 0..self.layers.len() {
                                    let is_selected = self.selected_layer == Some(i);
                                    let is_enabled = self.layers[i].is_enabled();

                                    let panel_frame = if is_selected {
                                        egui::Frame
                                            ::new()
                                            .fill(ui.style().visuals.selection.bg_fill)
                                            .inner_margin(4.0)
                                    } else {
                                        egui::Frame::new().inner_margin(4.0)
                                    };

                                    panel_frame.show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            let eye_icon = if is_enabled { "[•]" } else { "[ ]" };
                                            if
                                                ui
                                                    .button(eye_icon)
                                                    .on_hover_text("Toggle layer visibility")
                                                    .clicked()
                                            {
                                                self.layers[i].toggle_enabled();
                                                needs_recompute = true;
                                            }

                                            let layer_name = format!(
                                                "Layer {} - {}",
                                                i + 1,
                                                self.layers[i].name()
                                            );
                                            if
                                                ui
                                                    .selectable_label(is_selected, &layer_name)
                                                    .clicked()
                                            {
                                                self.selected_layer = Some(i);
                                            }

                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if
                                                        ui
                                                            .small_button("X")
                                                            .on_hover_text("Delete layer")
                                                            .clicked()
                                                    {
                                                        layer_to_delete = Some(i);
                                                    }

                                                    if
                                                        ui
                                                            .small_button("v")
                                                            .on_hover_text("Move down")
                                                            .clicked() &&
                                                        i + 1 < self.layers.len()
                                                    {
                                                        self.layers.swap(i, i + 1);
                                                        if self.selected_layer == Some(i) {
                                                            self.selected_layer = Some(i + 1);
                                                        }
                                                        needs_recompute = true;
                                                    }

                                                    if
                                                        ui
                                                            .small_button("^")
                                                            .on_hover_text("Move up")
                                                            .clicked() &&
                                                        i > 0
                                                    {
                                                        self.layers.swap(i, i - 1);
                                                        if self.selected_layer == Some(i) {
                                                            self.selected_layer = Some(i - 1);
                                                        }
                                                        needs_recompute = true;
                                                    }
                                                }
                                            );
                                        });

                                        if is_enabled {
                                            let changed = self.layers[i].ui(ui);
                                            needs_recompute |= changed;
                                        } else {
                                            ui.add_enabled_ui(false, |ui| {
                                                ui.label("(Layer disabled)");
                                            });
                                        }
                                    });

                                    ui.separator();
                                }
                            }

                            if let Some(idx) = layer_to_delete {
                                if idx < self.layers.len() {
                                    self.layers.remove(idx);
                                    if self.layers.is_empty() {
                                        self.selected_layer = None;
                                    } else if let Some(sel) = self.selected_layer {
                                        if sel >= self.layers.len() {
                                            self.selected_layer = Some(self.layers.len() - 1);
                                        }
                                    }
                                    needs_recompute = true;
                                }
                            }
                        });

                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(format!("Total layers: {}", self.layers.len()));
                        let enabled_count = self.layers
                            .iter()
                            .filter(|l| l.is_enabled())
                            .count();
                        ui.label(format!("Enabled: {}", enabled_count));
                    });

                    if needs_recompute {
                        self.recompute_filtered_image(ctx);
                    }
                });
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(tex) = &self.texture {
                ui.image(tex);
            } else {
                ui.label("No Image Loaded yet.");
            }
        });
    }
}
