"""Check stored SPIHT prefixes and reconstruct kodim01 from truncated high-rate streams."""
from pathlib import Path
from dataclasses import replace
import argparse
import importlib.metadata
import json
import platform
import sys
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--output', type=Path, default=Path('verification_result.json'))
    args = parser.parse_args()
    root = args.project_root.resolve()
    sys.path.insert(0, str(root / '步骤一二' / 'src'))
    from spiht_pkg.spiht_py import load_encoding, decode_image_py
    encoded = root / '步骤一二/out/encoded/spiht'
    channels = ('Y', 'Cb', 'Cr')
    rates = (.25, .5, .75, 1.)
    failures = []
    checked = 0
    for i in range(1, 25):
        name = f'kodim{i:02}'
        for channel in channels:
            with np.load(encoded / 'bpp_1.50' / f'{name}.{channel}.npz') as data:
                high = np.unpackbits(data['bits'], bitorder='little')[:int(data['n_bits'])]
            for rate in rates:
                with np.load(encoded / f'bpp_{rate:.2f}' / f'{name}.{channel}.npz') as data:
                    low = np.unpackbits(data['bits'], bitorder='little')[:int(data['n_bits'])]
                checked += 1
                if not np.array_equal(low, high[:len(low)]):
                    failures.append(dict(image=name, channel=channel, target_bpp=rate))
    reconstruction_checks = []
    high_channels = [load_encoding(encoded / 'bpp_1.50' / f'kodim01.{c}.npz') for c in channels]
    with Image.open(root / '步骤一二/out/reconstructed/spiht/bpp_0.25/kodim01.png') as im:
        width, height = im.size
    for rate in rates:
        decoded = []
        for c, high in zip(channels, high_channels):
            with np.load(encoded / f'bpp_{rate:.2f}' / f'kodim01.{c}.npz') as data:
                n_bits = int(data['n_bits'])
            decoded.append(decode_image_py(replace(high, encoded_bytes=high.encoded_bytes[:n_bits]))[0])
        y, cb, cr = decoded
        cb = np.asarray(Image.fromarray(cb).resize((width, height), Image.Resampling.BILINEAR))
        cr = np.asarray(Image.fromarray(cr).resize((width, height), Image.Resampling.BILINEAR))
        ycc = np.round(np.stack((y, cb, cr), axis=-1)).clip(0, 255).astype(np.uint8)
        reconstructed = np.asarray(Image.fromarray(ycc, mode='YCbCr').convert('RGB'))
        with Image.open(root / f'步骤一二/out/reconstructed/spiht/bpp_{rate:.2f}/kodim01.png') as im:
            reference = np.asarray(im.convert('RGB'))
        difference = np.abs(reconstructed.astype(np.int16) - reference.astype(np.int16))
        reconstruction_checks.append(dict(image='kodim01', target_bpp=rate,
            max_abs_pixel_difference=int(difference.max()),
            differing_channel_samples=int(np.count_nonzero(difference))))
    result = dict(prefix_checks=checked, prefix_failures=failures,
        truncated_reconstruction_checks=reconstruction_checks,
        verification_environment=dict(python=platform.python_version(), system=platform.platform(),
            packages={p: importlib.metadata.version(p) for p in ('numpy', 'Pillow', 'PyWavelets', 'scikit-image', 'scipy', 'matplotlib')}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if failures or any(r['max_abs_pixel_difference'] for r in reconstruction_checks):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
