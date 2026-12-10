//! Headless Vulkan preview and parity runner for the planar layout.
use anyhow::{ensure, Context, Result};
use ash::{vk, Entry};
use std::{env, fs, path::Path};
use sunk_planar::{compute::Buffer, Model, Planar, Stamp, CHANNELS};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(matches!(args.len(), 2 | 4),
        "usage: preview MODEL_OR_STARTER OUTPUT.ppm | preview MODEL OUTPUT.f32 INPUT.f32 STEPS");
    let explicit = args.len() == 4;
    let extent = if explicit { [64, 48] } else { [320, 256] };
    let count = extent[0] as usize * extent[1] as usize;
    let model = if args[0] == "starter" { Model::starter() } else { Model::load(Path::new(&args[0]))? };
    let steps = if explicit { args[3].parse::<usize>()? } else { 42 };
    ensure!((1..=180).contains(&steps), "invalid preview steps");

    unsafe {
        let entry = Entry::load()?;
        let info = vk::ApplicationInfo::default().application_name(c"Sunk City planar preview").api_version(vk::API_VERSION_1_1);
        let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        let mut create = vk::InstanceCreateInfo::default().application_info(&info);
        if env::var_os("ALIEN_VULKAN_VALIDATION").is_some() { create = create.enabled_layer_names(&layers); }
        let instance = entry.create_instance(&create, None)?;
        let result = (|| {
            let (physical, family) = instance.enumerate_physical_devices()?.into_iter().find_map(|physical| {
                instance.get_physical_device_queue_family_properties(physical).iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .map(|index| (physical, index as u32))
            }).context("no Vulkan compute device")?;
            let priority = [1.];
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priority)];
            let device = instance.create_device(physical, &vk::DeviceCreateInfo::default().queue_create_infos(&queues), None)?;
            let result = (|| {
                let queue = device.get_device_queue(family, 0);
                let memory = instance.get_physical_device_memory_properties(physical);
                let mut ca = Planar::new(&device, &memory, &model, extent)?;
                let byte_count = count * CHANNELS * 4;
                let input = Buffer::new(&device, &memory, byte_count as u64, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
                let output = Buffer::new(&device, &memory, byte_count as u64, vk::BufferUsageFlags::TRANSFER_DST, true)?;
                if explicit {
                    let contents = fs::read(&args[2])?;
                    ensure!(contents.len() == byte_count, "wrong initial state length");
                    input.write(&contents)?;
                }
                let pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)?;
                let result = (|| {
                    let commands = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool).command_buffer_count(1))?[0];
                    for step in 0..steps {
                        device.reset_command_buffer(commands, vk::CommandBufferResetFlags::empty())?;
                        device.begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default())?;
                        if step == 0 {
                            if explicit { ca.record_import(commands, &input)?; } else { ca.record_reset(commands); }
                        }
                        let stroke = Stamp {
                            segment: [0.20, 0.60, 0.81, 0.36],
                            color_radius: [0.91, 0.32, 0.38, 0.027],
                            geometry: [1., 0.32, 0.58, 0.],
                        };
                        let stamps = if step == 0 && !explicit { std::slice::from_ref(&stroke) } else { &[] };
                        ca.upload_frame(stamps, 1.)?;
                        ca.record_step(commands);
                        if step + 1 == steps {
                            ca.record_readback(commands, &output)?;
                        }
                        device.end_command_buffer(commands)?;
                        device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[commands])], vk::Fence::null())?;
                        device.queue_wait_idle(queue)?;
                    }
                    let mut raw = vec![0; byte_count];
                    output.read(&mut raw)?;
                    if explicit {
                        fs::write(&args[1], raw)?;
                    } else {
                        let mut ppm = format!("P6\n{} {}\n255\n", extent[0], extent[1]).into_bytes();
                        for cell in raw.chunks_exact(32) {
                            for channel in cell[..12].chunks_exact(4) {
                                let color = f32::from_le_bytes(channel.try_into().unwrap());
                                ppm.push((color.clamp(0., 1.) * 255.).round() as u8);
                            }
                        }
                        fs::write(&args[1], ppm)?;
                    }
                    Ok(())
                })();
                device.destroy_command_pool(pool, None);
                result
            })();
            device.destroy_device(None);
            result
        })();
        instance.destroy_instance(None);
        result
    }
}
