//! Vulkan inference for a rectangular neural CA with periodic image-space flow and taps.
pub mod compute;

use anyhow::{ensure, Context, Result};
use ash::{vk, Device};
use compute::{Buffer, Compute};
use serde::Deserialize;
use std::{f32::consts::PI, fs, path::Path};

pub const CHANNELS: usize = 8;
const MAX_TAPS: usize = 16;
const MAX_HIDDEN: usize = 32;
pub const MAX_STAMPS: usize = 18;

#[derive(Clone, Debug, Deserialize)]
pub struct ModelSpec {
    pub layout: String,
    pub taps: Vec<[f32; 3]>,
    pub layers: [[usize; 2]; 2],
    pub rate: f32,
    pub max_flow: f32,
    pub update_scale: [f32; CHANNELS],
}

pub struct Model {
    pub spec: ModelSpec,
    weights: Vec<f32>,
}

impl Model {
    pub fn load(path: &Path) -> Result<Self> {
        let spec = serde_json::from_slice(&fs::read(path.join("net.json"))?)?;
        let bytes = fs::read(path.join("weights.bin"))?;
        ensure!(bytes.len() % 4 == 0, "weights.bin has a partial float");
        let weights = bytes.chunks_exact(4).map(|w| f32::from_le_bytes(w.try_into().unwrap())).collect();
        let result = Self { spec, weights };
        result.validate().with_context(|| format!("invalid model in {}", path.display()))?;
        Ok(result)
    }

    fn validate(&self) -> Result<()> {
        let spec = &self.spec;
        ensure!(spec.layout == "planar-v1", "expected planar-v1, got {}", spec.layout);
        ensure!(spec.taps.len() <= MAX_TAPS && !spec.taps.is_empty(), "invalid multiscale tap count");
        for [level, x, y] in &spec.taps {
            ensure!(*level >= 0. && *level <= 4. && level.fract() == 0. && x.is_finite()
                && y.is_finite() && x.abs().max(y.abs()) <= 32., "invalid tap");
        }
        let [[inputs, hidden], [second_input, output]] = spec.layers;
        ensure!(inputs == (1 + spec.taps.len()) * CHANNELS && (1..=MAX_HIDDEN).contains(&hidden)
            && second_input == hidden && output == CHANNELS, "invalid layer widths");
        ensure!(self.weights.len() == (inputs + 1) * hidden + (hidden + 1) * output
            && self.weights.iter().all(|w| w.is_finite()), "invalid weight payload");
        ensure!(spec.rate.is_finite() && spec.rate > 0. && spec.rate <= 120.
            && spec.max_flow.is_finite() && spec.max_flow > 0. && spec.max_flow <= 8.
            && spec.update_scale.iter().all(|&x| (0. ..=2.).contains(&x)), "invalid dynamics");
        Ok(())
    }

    pub fn levels(&self) -> u32 {
        1 + self.spec.taps.iter().map(|tap| tap[0] as u32).max().unwrap()
    }

    /// A deterministic diffusion rule for installation checks before a trained bundle is selected.
    pub fn starter() -> Self {
        let taps: Vec<_> = (0..3).flat_map(|level| (0..3).map(move |k| {
            let angle = (90. + 60. * level as f32 + 120. * k as f32) * PI / 180.;
            let radius = (1 << level) as f32;
            [level as f32, radius * angle.cos(), -radius * angle.sin()]
        })).collect();
        let inputs = (1 + taps.len()) * CHANNELS;
        let hidden = 20;
        let mut weights = vec![0.; (inputs + 1) * hidden + (hidden + 1) * CHANNELS];
        let second = (inputs + 1) * hidden;
        for channel in 0..CHANNELS {
            for sign in 0..2 {
                let direction = if sign == 0 { 1. } else { -1. };
                let row = channel * 2 + sign;
                weights[row * inputs + channel] = -direction;
                for tap in 0..taps.len() {
                    weights[row * inputs + (tap + 1) * CHANNELS + channel] =
                        direction * if tap < 3 { 0.20 } else if tap < 6 { 0.10 } else { 1. / 30. };
                }
                weights[second + channel * hidden + row] = direction;
            }
        }
        for (row, channel, factor) in [(16, 0, 0.32), (17, 1, 0.27), (18, 2, 0.23), (19, 3, 0.04)] {
            weights[row * inputs + channel] = 1.;
            weights[inputs * hidden + row] = -0.15;
            weights[second + channel * hidden + row] = factor;
        }
        Self {
            spec: ModelSpec {
                layout: "planar-v1".into(), taps,
                layers: [[inputs, hidden], [hidden, CHANNELS]],
                rate: 30., max_flow: 3.,
                update_scale: [0.20, 0.18, 0.15, 0.07, 0.06, 0.06, 0.13, 0.13],
            },
            weights,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Stamp {
    pub segment: [f32; 4],
    pub color_radius: [f32; 4],
    /// Wall aspect, centre depth, front depth range, shape (0 sphere, 1 diamond, 2 square).
    pub geometry: [f32; 4],
}

pub struct Planar {
    device: Device,
    compute: Compute,
    state: [Buffer; 2],
    _mips: Buffer,
    _rule: Buffer,
    frame: Buffer,
    extent: [u32; 2],
    levels: u32,
    active: usize,
    pub rate: f32,
}

impl Planar {
    pub fn new(device: &Device, memory: &vk::PhysicalDeviceMemoryProperties, model: &Model, extent: [u32;2]) -> Result<Self> {
        model.validate()?;
        let levels = model.levels();
        let stride = 1 << (levels - 1);
        ensure!(extent.iter().all(|&n| (stride..=1536).contains(&n) && n % stride == 0),
            "CA extent must be divisible by {stride} and within {stride}..=1536");
        let bytes = 32 * u64::from(extent[0]) * u64::from(extent[1]);
        let storage = vk::BufferUsageFlags::empty();
        let transfer = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let state = [
            Buffer::new(device, memory, bytes, transfer, false)?,
            Buffer::new(device, memory, bytes, transfer, false)?,
        ];
        let mip_bytes: u64 = (0..levels).map(|level| bytes >> (level * 2)).sum();
        let mips = Buffer::new(device, memory, mip_bytes, storage, false)?;
        let [[inputs, hidden], _] = model.spec.layers;
        let mut rule: Vec<u32> = vec![model.spec.taps.len() as u32, inputs as u32, hidden as u32, 0];
        rule.extend([model.spec.max_flow, 0., 0., 0.].map(f32::to_bits));
        rule.extend(model.spec.update_scale.map(f32::to_bits));
        for index in 0..MAX_TAPS {
            let [level, x, y] = model.spec.taps.get(index).copied().unwrap_or([0.; 3]);
            rule.extend([level, x, y, 0.].map(f32::to_bits));
        }
        rule.extend(model.weights.iter().map(|w| w.to_bits()));
        let rule_buffer = Buffer::new(device, memory, (rule.len() * 4) as u64, storage, true)?;
        rule_buffer.write(bytemuck::cast_slice(&rule))?;
        let frame = Buffer::new(device, memory, (16 + MAX_STAMPS * 48) as u64, storage, true)?;
        let compute = Compute::new(device, include_bytes!(concat!(env!("OUT_DIR"), "/planar.spv")), 5, 2)?;
        for index in 0..2 {
            compute.bind(index, &[&state[index], &state[1 - index], &mips, &rule_buffer, &frame]);
        }
        Ok(Self {
            device: device.clone(), compute, state, _mips: mips, _rule: rule_buffer,
            frame, extent, levels, active: 0, rate: model.spec.rate,
        })
    }

    pub fn state(&self, index: usize) -> &Buffer { &self.state[index] }
    pub fn active(&self) -> usize { self.active }
    pub fn extent(&self) -> [u32; 2] { self.extent }

    fn dispatch(&self, commands: vk::CommandBuffer, mode: u32, level: u32) {
        let [w, h] = self.extent;
        let grid = if mode == 2 { [w >> level, h >> level] } else { [w, h] };
        self.compute.dispatch(commands, self.active, [w, h, mode, level], grid);
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        unsafe {
            self.device.cmd_pipeline_barrier(
                commands, vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(),
                &[barrier], &[], &[],
            );
        }
    }

    pub fn record_reset(&mut self, commands: vk::CommandBuffer) {
        self.dispatch(commands, 0, 0);
        self.active = 1 - self.active;
    }

    pub fn upload_frame(&self, stamps: &[Stamp], tau: f32) -> Result<()> {
        ensure!(stamps.len() <= MAX_STAMPS, "too many brush stamps for one CA step");
        let mut frame = [0f32; 4 + MAX_STAMPS * 12];
        frame[..4].copy_from_slice(&[tau.clamp(0., 2.), 0., stamps.len() as f32, 0.]);
        for (fields, stamp) in frame[4..].chunks_exact_mut(12).zip(stamps) {
            fields[..4].copy_from_slice(&stamp.segment);
            fields[4..8].copy_from_slice(&stamp.color_radius);
            fields[8..].copy_from_slice(&stamp.geometry);
        }
        self.frame.write(bytemuck::cast_slice(&frame))
    }

    /// Initialise the active state from a buffer with packed cells in row-major order.
    /// Record after waiting for any earlier use of the state.
    pub fn record_import(&self, commands: vk::CommandBuffer, input: &Buffer) -> Result<()> {
        let state = &self.state[self.active];
        ensure!(input.size >= state.size, "initial state is too small");
        let copy = vk::BufferCopy::default().size(state.size);
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        unsafe {
            self.device.cmd_copy_buffer(commands, input.handle, state.handle, &[copy]);
            self.device.cmd_pipeline_barrier(
                commands, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(), &[barrier], &[], &[],
            );
        }
        Ok(())
    }

    /// Copy the current state to a host-visible buffer for preview and parity checks.
    pub fn record_readback(&self, commands: vk::CommandBuffer, output: &Buffer) -> Result<()> {
        let state = &self.state[self.active];
        ensure!(output.size >= state.size, "state readback is too small");
        let copy = vk::BufferCopy::default().size(state.size);
        let shader = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        let host = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        unsafe {
            self.device.cmd_pipeline_barrier(
                commands, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(), &[shader], &[], &[],
            );
            self.device.cmd_copy_buffer(commands, state.handle, output.handle, &[copy]);
            self.device.cmd_pipeline_barrier(
                commands, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(), &[host], &[], &[],
            );
        }
        Ok(())
    }

    pub fn record_step(&mut self, commands: vk::CommandBuffer) {
        self.dispatch(commands, 1, 0);
        for level in 1..self.levels {
            self.dispatch(commands, 2, level);
        }
        self.dispatch(commands, 3, 0);
        self.active = 1 - self.active;
    }
}
