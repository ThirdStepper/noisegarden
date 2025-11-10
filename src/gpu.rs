use eframe::egui::ColorImage;
use image::DynamicImage;
use once_cell::sync::Lazy;
use std::collections::HashMap;
use std::sync::Mutex;
use wgpu::util::DeviceExt;

#[allow(dead_code)]
struct PipelineCacheEntry {
    shader: wgpu::ShaderModule,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: wgpu::ComputePipeline,
}

// Texture pool key: (width, height, usage_flags_bits)
type TexturePoolKey = (u32, u32, u32);

struct TexturePool {
    available: Mutex<HashMap<TexturePoolKey, Vec<wgpu::Texture>>>,
}

impl TexturePool {
    fn new() -> Self {
        Self {
            available: Mutex::new(HashMap::new()),
        }
    }

    fn acquire(
        &self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
        label: &str,
    ) -> wgpu::Texture {
        let key = (width, height, usage.bits());
        let mut pool = self.available.lock().unwrap();

        // Try to reuse existing texture
        if let Some(textures) = pool.get_mut(&key) {
            if let Some(texture) = textures.pop() {
                return texture;
            }
        }

        // No available texture, create new one
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    fn release(&self, texture: wgpu::Texture, width: u32, height: u32, usage: wgpu::TextureUsages) {
        let key = (width, height, usage.bits());
        let mut pool = self.available.lock().unwrap();
        pool.entry(key).or_insert_with(Vec::new).push(texture);
    }
}

pub struct GpuState {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline_cache: Mutex<HashMap<String, PipelineCacheEntry>>,
    texture_pool: TexturePool,
    result_cache: Mutex<HashMap<String, ColorImage>>,
}

impl GpuState {
    async fn new() -> Self {
        let instance = wgpu::Instance::default();

        // headless compute so no surface
        let adapter = instance
            .request_adapter(
                &(wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
            )
            .await
            .expect("No suitable GPU adapter found");

        let (device, queue) = adapter
            .request_device(
                &(wgpu::DeviceDescriptor {
                    label: Some("noisegarden-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                }),
                None,
            )
            .await
            .expect("Failed to create wgpu device");

        Self {
            device,
            queue,
            pipeline_cache: Mutex::new(HashMap::new()),
            texture_pool: TexturePool::new(),
            result_cache: Mutex::new(HashMap::new()),
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
}

// global gpu state for the app (initialized on first use)
static GPU: Lazy<GpuState> = Lazy::new(|| pollster::block_on(GpuState::new()));

pub fn gpu() -> &'static GpuState {
    &GPU
}

/// Trait for GPU filter implementations - defines only the filter-specific parts
pub trait GpuFilterImpl {
    type Params: bytemuck::Pod + bytemuck::Zeroable;

    /// Return the WGSL shader source code
    fn shader_source(&self) -> &'static str;

    /// Return the shader entry point name (default: "main")
    fn entry_point(&self) -> &'static str {
        "main"
    }

    /// Return the filter parameters
    fn params(&self) -> Self::Params;

    /// Create the bind group layout for this filter
    /// Default implementation provides standard 3-binding layout:
    /// - Binding 0: input texture (texture_2d<f32>)
    /// - Binding 1: output texture (texture_storage_2d<rgba8unorm, write>)
    /// - Binding 2: uniform params buffer
    /// Override this method if your filter needs a custom layout
    fn create_bind_group_layout(&self, device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("standard-filter-bgl"),
            entries: &[
                // Binding 0: input texture
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Binding 1: output texture
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // Binding 2: uniform params
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    }

    /// Get the shader label for debugging (default: filter type name)
    fn shader_label(&self) -> &'static str {
        "gpu-filter-shader"
    }
}

/// Apply a GPU compute filter to an image using the standard pattern
pub fn apply_compute_filter<F: GpuFilterImpl>(filter: &F, src: &DynamicImage) -> ColorImage {
    let device = GPU.device();
    let queue = GPU.queue();

    let rgba = src.to_rgba8();
    let (w, h) = rgba.dimensions();
    let size = wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    };

    // --- Acquire textures from pool (reuses previous allocations) ---------
    let input_usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    let output_usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC;

    let input_tex = GPU.texture_pool.acquire(
        device,
        w,
        h,
        wgpu::TextureFormat::Rgba8Unorm,
        input_usage,
        "filter-input",
    );

    let output_tex = GPU.texture_pool.acquire(
        device,
        w,
        h,
        wgpu::TextureFormat::Rgba8Unorm,
        output_usage,
        "filter-output",
    );

    // Upload input pixels
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &input_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(4 * w),
            rows_per_image: Some(h),
        },
        size,
    );

    let input_view = input_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let output_view = output_tex.create_view(&wgpu::TextureViewDescriptor::default());

    // --- Create params buffer --------------------------------------------
    let params = filter.params();
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("filter-params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    // --- Get or create cached pipeline -----------------------------------
    let cache_key = filter.shader_label().to_string();

    // Check cache and create pipeline if needed - scope to release lock quickly
    {
        let mut cache = GPU.pipeline_cache.lock().unwrap();

        if !cache.contains_key(&cache_key) {
            // Pipeline not cached - create it
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(filter.shader_label()),
                source: wgpu::ShaderSource::Wgsl(filter.shader_source().into()),
            });

            let bind_group_layout = filter.create_bind_group_layout(device);

            let pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("filter-pipeline-layout"),
                    bind_group_layouts: &[&bind_group_layout],
                    push_constant_ranges: &[],
                });

            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("filter-pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: filter.entry_point(),
            });

            cache.insert(
                cache_key.clone(),
                PipelineCacheEntry {
                    shader,
                    bind_group_layout,
                    pipeline_layout,
                    pipeline,
                },
            );
        }
    } // Cache lock released here

    // Re-acquire cache to get references (this will be very fast)
    let cache = GPU.pipeline_cache.lock().unwrap();
    let cached = cache.get(&cache_key).unwrap();

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("filter-bind-group"),
        layout: &cached.bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&input_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&output_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: params_buf.as_entire_binding(),
            },
        ],
    });

    let pipeline = &cached.pipeline;
    // Note: cache lock is held through GPU dispatch, but this is okay as
    // wgpu objects are just handles and the actual GPU work is async

    // --- Dispatch compute ------------------------------------------------
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("filter-encoder"),
    });

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("filter-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let gx = (w + 7) / 8;
        let gy = (h + 7) / 8;
        pass.dispatch_workgroups(gx, gy, 1);
    }

    // Copy output texture to a buffer we can map on CPU
    let output_bytes = (w * h * 4) as u64;
    let output_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("filter-output-buffer"),
        size: output_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    encoder.copy_texture_to_buffer(
        wgpu::ImageCopyTexture {
            texture: &output_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::ImageCopyBuffer {
            buffer: &output_buf,
            layout: wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4 * w),
                rows_per_image: Some(h),
            },
        },
        size,
    );

    queue.submit(Some(encoder.finish()));

    // Map buffer and read pixels back
    let slice = output_buf.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        sender.send(res).ok();
    });

    // Non-blocking poll - don't wait for GPU
    device.poll(wgpu::Maintain::Poll);

    // Generate cache key based on filter, size, and params
    use std::hash::{Hash, Hasher};
    use std::collections::hash_map::DefaultHasher;

    let mut hasher = DefaultHasher::new();
    bytemuck::bytes_of(&filter.params()).hash(&mut hasher);
    let cache_key = format!(
        "{}-{}x{}-{}",
        filter.shader_label(),
        w,
        h,
        hasher.finish()
    );

    // Try to get result without blocking
    match receiver.try_recv() {
        Ok(Ok(())) => {
            // GPU finished! Read and cache the result
            let data = slice.get_mapped_range().to_vec();
            let _ = slice;
            output_buf.unmap();

            let image = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &data);

            // Cache this result for future frames
            GPU.result_cache
                .lock()
                .unwrap()
                .insert(cache_key, image.clone());

            // Release textures
            GPU.texture_pool.release(input_tex, w, h, input_usage);
            GPU.texture_pool.release(output_tex, w, h, output_usage);

            image
        }
        Ok(Err(e)) => {
            // GPU error - panic with details
            panic!("GPU mapping error: {:?}", e);
        }
        Err(_) => {
            // GPU still working - return cached result from previous frame
            let cache = GPU.result_cache.lock().unwrap();

            if let Some(cached_image) = cache.get(&cache_key) {
                // Return previous frame's result (1-frame latency)
                cached_image.clone()
            } else {
                // First frame - must wait (only happens once per unique filter+params combo)
                drop(cache); // Release lock before blocking

                device.poll(wgpu::Maintain::Wait);
                receiver
                    .recv()
                    .expect("GPU mapping failed")
                    .expect("map error");

                let data = slice.get_mapped_range().to_vec();
                let _ = slice;
                output_buf.unmap();

                let image = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &data);

                // Cache for next time
                GPU.result_cache
                    .lock()
                    .unwrap()
                    .insert(cache_key, image.clone());

                // Release textures
                GPU.texture_pool.release(input_tex, w, h, input_usage);
                GPU.texture_pool.release(output_tex, w, h, output_usage);

                image
            }
        }
    }
}
