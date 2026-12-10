"""Compare the Sunk City planar Vulkan example against Torch over periodic seams."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from train_planar import Planar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preview_binary", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    spec = json.loads((args.model / "net.json").read_text())
    levels = int(max(tap[0] for tap in spec["taps"])) + 1
    model = Planar(levels=levels, hidden=spec["layers"][0][1])
    model.taps = spec["taps"]
    model.update.copy_(torch.tensor(spec["update_scale"]).view(1, 8, 1, 1))
    payload = np.fromfile(args.model / "weights.bin", dtype="<f4")
    offset = 0
    with torch.no_grad():
        for layer in (model.layers[0], model.layers[-1]):
            for param in (layer.weight, layer.bias):
                n = param.numel()
                param.copy_(torch.from_numpy(payload[offset:offset + n].copy()).view_as(param))
                offset += n
    rng = np.random.default_rng(42)
    raw = rng.random((48, 64, 8), dtype=np.float32)
    raw[:, :, 4:6] = 4 * (raw[:, :, 4:6] - .5)
    raw[:, :, 6:] = 2 * raw[:, :, 6:] - 1
    state = torch.from_numpy(raw.copy()).permute(2, 0, 1).unsqueeze(0)
    steps = 4
    with torch.no_grad():
        for _ in range(steps):
            state = model(state, periodic=True)
    reference = state.squeeze(0).permute(1, 2, 0).numpy()
    with TemporaryDirectory(prefix="planar-parity-") as directory:
        input_path = Path(directory) / "input.f32"
        output_path = Path(directory) / "output.f32"
        raw.astype("<f4").tofile(input_path)
        subprocess.run([args.preview_binary.resolve(), args.model.resolve(), output_path, input_path, str(steps)], check=True)
        result = np.fromfile(output_path, dtype="<f4").reshape(raw.shape)
    error = np.abs(result - reference)
    print(f"maximum Vulkan/Torch error after {steps} periodic steps: {error.max():.7f}")
    np.testing.assert_allclose(result, reference, atol=3e-4, rtol=2e-4)


if __name__ == "__main__":
    main()
