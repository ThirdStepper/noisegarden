mod noisegarden;
mod filters;
mod gpu;

use eframe::NativeOptions;
use noisegarden::NoiseGarden;

fn main() -> eframe::Result<()> {
    let native_options = NativeOptions::default();

    eframe::run_native(
        "NoiseGarden",
        native_options,
        Box::new(|_cc| Ok(Box::new(NoiseGarden::default())))
    )
}
