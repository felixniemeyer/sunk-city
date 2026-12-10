"""Train a planar-v1 bundle from interior crops of native-resolution video."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("SUNK_TRAIN_DIR", str(Path(__file__).resolve().parent)))
from sunk.model import tap_offsets
from sunk.video import probe

CHANNELS = 8
UPDATE = [0.20, 0.20, 0.20, 0.12, 0.45, 0.45, 0.15, 0.15]
MAX_FLOW = 3.0
RATE = 30


class Planar(nn.Module):
    def __init__(self, levels=3, hidden=20):
        super().__init__()
        self.taps = tap_offsets(levels, 3)
        self.levels = levels
        self.layers = nn.Sequential(nn.Conv2d(CHANNELS * (1 + len(self.taps)), hidden, 1),
                                    nn.ReLU(), nn.Conv2d(hidden, CHANNELS, 1))
        self.register_buffer("update", torch.tensor(UPDATE).view(1, CHANNELS, 1, 1))
        with torch.no_grad():
            self.layers[-1].weight.mul_(0.1)
            self.layers[-1].bias.zero_()

    @staticmethod
    def read(mip, at, level, periodic):
        h, w = mip.shape[-2:]
        coords = (at + .5) / (2 ** level) - .5
        if periodic:
            # One wrapped texel on either side keeps the two bilinear taps periodic.
            coords = coords.remainder(at.new_tensor([w, h])) + 1
            mip = F.pad(mip, (1, 1, 1, 1), mode="circular")
            w += 2
            h += 2
        xy = 2 * (coords + .5) / at.new_tensor([w, h]) - 1
        return F.grid_sample(mip, xy, mode="bilinear", padding_mode="border", align_corners=False)

    def forward(self, state, tau=1., periodic=False):
        h, w = state.shape[-2:]
        y, x = torch.meshgrid(torch.arange(h, device=state.device), torch.arange(w, device=state.device), indexing="ij")
        at = torch.stack((x, y), -1).to(state.dtype)[None] + state[:, 4:6].movedim(1, -1) * tau
        mips = [state]
        for _ in range(1, self.levels):
            mips.append(F.avg_pool2d(mips[-1], 2))
        center = self.read(state, at, 0, periodic)
        features = [center]
        for level, dx, dy in self.taps:
            features.append(self.read(mips[level], at + at.new_tensor([dx, dy]), level, periodic))
        out = center + self.update * torch.tanh(self.layers(torch.cat(features, 1))) * tau
        return torch.cat((out[:, :4].clamp(0, 1), out[:, 4:6].clamp(-MAX_FLOW, MAX_FLOW),
                          out[:, 6:].clamp(-1, 1)), 1)

    def export(self, target, metadata):
        target.mkdir(parents=True, exist_ok=True)
        layers = [self.layers[0], self.layers[2]]
        weights = [array.detach().cpu().numpy().reshape(-1) for layer in layers
                   for array in (layer.weight, layer.bias)]
        spec = dict(layout="planar-v1", taps=self.taps, rate=RATE, update_scale=UPDATE,
                    max_flow=MAX_FLOW, layers=[[layer.in_channels, layer.out_channels] for layer in layers],
                    training=metadata)
        np.concatenate(weights).astype("<f4").tofile(target / "weights.bin")
        (target / "net.json").write_text(json.dumps(spec, indent=2) + "\n")


def decode(video, seconds, x, y, side, count):
    args = ["ffmpeg", "-v", "error", "-ss", f"{seconds:.4f}", "-i", str(video), "-an",
            "-filter_threads", "1", "-vf", f"fps={RATE},crop={side}:{side}:{x}:{y}:exact=1",
            "-frames:v", str(count), "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(args, check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, side, side, 3).copy()


def make_examples(video, count, side, steps, rng):
    from prepare import Models

    duration, _, width, height = probe(video)
    if min(width, height) < side or duration < (steps + 3) / RATE:
        raise ValueError(f"{video.name} is too small or short for the selected crop")
    models = Models(SimpleNamespace(data=SimpleNamespace(depth_size=224, flow_iters=6)))
    examples = []
    attempts = 0
    while len(examples) < count and attempts < count * 5:
        attempts += 1
        seconds = float(rng.uniform(0, duration - (steps + 3) / RATE))
        x = int(rng.integers(width - side + 1))
        y = int(rng.integers(height - side + 1))
        array = decode(video, seconds, x, y, side, steps + 2)
        if len(array) != steps + 2:
            continue
        rgb = torch.from_numpy(array).movedim(-1, 1).float() / 255.
        if (rgb.diff(dim=0).abs().mean(dim=(1, 2, 3)) > .18).any():
            continue
        with torch.no_grad():
            disparity = models.disparity(rgb)
            low, high = torch.quantile(disparity.flatten(), torch.tensor([.02, .98]))
            depth = ((disparity - low) / (high - low).clamp_min(1e-5)).clamp(0, 1)
            # Backward flow maps a current pixel to the previous frame, as at runtime.
            flow = models.flows(rgb.flip((0,))).flip((0,)).clamp(-MAX_FLOW, MAX_FLOW)
        examples.append(torch.cat((rgb[1:], depth[1:, None], flow,
                                   torch.zeros(steps + 1, 2, side, side)), 1))
        print(f"decoded clip {len(examples)}/{count} from {seconds:.2f}s", flush=True)
    if len(examples) < 2:
        raise RuntimeError(f"could not sample enough usable crops from {video}")
    return torch.stack(examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clips", type=int, default=24)
    parser.add_argument("--updates", type=int, default=1200)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    network = Planar()
    # Coarsest offset, bilinear area footprint and bounded flow can all compound.
    border = args.steps * math.ceil(2 * (2 ** (network.levels - 1)) + MAX_FLOW)
    if args.side % 8 or args.side < 128 or args.side - 2 * border < 8:
        parser.error(f"--side must be a multiple of 8 with at least {max(128, 2 * border + 8)} pixels")
    if args.clips < 3 or args.steps < 1 or args.updates < 1:
        parser.error("use at least three clips and positive rollout and optimization steps")
    examples = make_examples(args.video, args.clips, args.side, args.steps, rng)
    train, check = examples[:-1], examples[-1:]
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.002)
    region = (slice(None), slice(0, 6), slice(border, -border), slice(border, -border))
    importance = torch.tensor([1., 1., 1., .4, .08, .08])[None, :, None, None]

    def error(batch, damage):
        state = batch[:, 0].clone()
        if damage:
            masks = F.interpolate(torch.rand(len(batch), 1, 8, 8), size=state.shape[-2:], mode="bilinear")
            state[:, :4] = torch.where(masks > .78, torch.rand_like(state[:, :4]), state[:, :4])
        loss = state.new_zeros(())
        for frame in batch[:, 1:].unbind(1):
            state = network(state)
            diff = (state[region] - frame[region]).square().add(1e-5).sqrt()
            loss = loss + (diff * importance).mean()
        return loss / args.steps

    best = float("inf")
    for step in range(1, args.updates + 1):
        optimizer.zero_grad()
        batch = train[torch.randint(len(train), (min(len(train), 4),))]
        loss = error(batch, True)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == args.updates:
            with torch.no_grad():
                score = float(error(check, False))
            print(f"{step}/{args.updates} train={float(loss.detach()):.5f} heldout={score:.5f}", flush=True)
            if score < best:
                best = score
                network.export(args.output, dict(video=args.video.name, seed=args.seed, clips=len(examples),
                                                 crop=args.side, interior_border=border, steps=args.steps,
                                                 updates=step, heldout=score))


if __name__ == "__main__":
    main()
