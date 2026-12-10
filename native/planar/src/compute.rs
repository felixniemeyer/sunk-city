//! Storage buffers and a compute pipeline shared by the CA and its native clients.
use anyhow::{ensure, Context, Result};
use ash::{vk, Device};
use std::io::Cursor;

pub struct Buffer {
    device: Device,
    pub handle: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    host: bool,
}

impl Buffer {
    pub fn new(
        device: &Device,
        memory: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        usage: vk::BufferUsageFlags,
        host: bool,
    ) -> Result<Self> {
        ensure!(size > 0, "cannot allocate an empty Vulkan buffer");
        let usage = usage | vk::BufferUsageFlags::STORAGE_BUFFER;
        let wanted = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        unsafe {
            let handle = device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )?;
            let req = device.get_buffer_memory_requirements(handle);
            let result = (|| {
                let index = (0..memory.memory_type_count)
                    .find(|&i| {
                        req.memory_type_bits & (1 << i) != 0
                            && memory.memory_types[i as usize].property_flags.contains(wanted)
                    })
                    .context("no suitable Vulkan storage buffer memory")?;
                let allocated = device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(index),
                    None,
                )?;
                if let Err(error) = device.bind_buffer_memory(handle, allocated, 0) {
                    device.free_memory(allocated, None);
                    return Err(error.into());
                }
                Ok(Self { device: device.clone(), handle, memory: allocated, size, host })
            })();
            if result.is_err() {
                device.destroy_buffer(handle, None);
            }
            result
        }
    }

    /// The caller must wait for commands using this buffer before writing.
    pub fn write(&self, bytes: &[u8]) -> Result<()> {
        ensure!(self.host && bytes.len() as u64 <= self.size, "invalid mapped upload");
        if bytes.is_empty() {
            return Ok(());
        }
        unsafe {
            let address = self.device.map_memory(self.memory, 0, self.size, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), address.cast(), bytes.len());
            self.device.unmap_memory(self.memory);
        }
        Ok(())
    }

    /// The caller must wait for commands using this buffer before reading.
    pub fn read(&self, bytes: &mut [u8]) -> Result<()> {
        ensure!(self.host && bytes.len() as u64 <= self.size, "invalid mapped read");
        if bytes.is_empty() {
            return Ok(());
        }
        unsafe {
            let address = self.device.map_memory(self.memory, 0, self.size, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(address.cast(), bytes.as_mut_ptr(), bytes.len());
            self.device.unmap_memory(self.memory);
        }
        Ok(())
    }

    fn descriptor(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo::default().buffer(self.handle).range(self.size)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.handle, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

pub struct Compute {
    device: Device,
    descriptors: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    bindings: usize,
}

impl Compute {
    pub fn new(device: &Device, shader: &[u8], bindings: usize, sets: u32) -> Result<Self> {
        let bindings_info: Vec<_> = (0..bindings as u32)
            .map(|index| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(index)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let push = [vk::PushConstantRange::default()
            .size(16)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let capacity = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(bindings as u32 * sets)];
        let words = ash::util::read_spv(&mut Cursor::new(shader))?;
        let mut result = Self {
            device: device.clone(),
            descriptors: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            sets: Vec::new(),
            bindings,
        };
        unsafe {
            result.descriptors = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings_info),
                None,
            )?;
            let descriptor_layout = [result.descriptors];
            result.layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&descriptor_layout)
                    .push_constant_ranges(&push),
                None,
            )?;
            result.pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().pool_sizes(&capacity).max_sets(sets),
                None,
            )?;
            let layouts = vec![result.descriptors; sets as usize];
            result.sets = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(result.pool).set_layouts(&layouts),
            )?;
            let module = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            let info = [vk::ComputePipelineCreateInfo::default()
                .layout(result.layout)
                .stage(vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main"))];
            let pipeline = device.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            device.destroy_shader_module(module, None);
            result.pipeline = match pipeline {
                Ok(pipelines) => pipelines[0],
                Err((pipelines, error)) => {
                    for pipeline in pipelines {
                        device.destroy_pipeline(pipeline, None);
                    }
                    return Err(error.into());
                }
            };
        }
        Ok(result)
    }

    pub fn bind(&self, index: usize, buffers: &[&Buffer]) {
        assert_eq!(self.bindings, buffers.len());
        let info: Vec<_> = buffers.iter().map(|buffer| [buffer.descriptor()]).collect();
        let updates: Vec<_> = info.iter().enumerate().map(|(binding, descriptor)| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.sets[index])
                .dst_binding(binding as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(descriptor)
        }).collect();
        unsafe { self.device.update_descriptor_sets(&updates, &[]) }
    }

    pub fn dispatch(&self, commands: vk::CommandBuffer, index: usize, push: [u32; 4], grid: [u32; 2]) {
        unsafe {
            self.device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.device.cmd_bind_descriptor_sets(
                commands, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.sets[index]], &[],
            );
            self.device.cmd_push_constants(
                commands, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push),
            );
            self.device.cmd_dispatch(commands, grid[0].div_ceil(8), grid[1].div_ceil(8), 1);
        }
    }
}

impl Drop for Compute {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_descriptor_pool(self.pool, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.descriptors, None);
        }
    }
}
