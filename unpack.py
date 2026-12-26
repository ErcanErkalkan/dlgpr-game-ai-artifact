"""Reconstruct the original experiment ZIP and check its SHA-256 before use."""
from pathlib import Path
from hashlib import sha256
from shutil import copyfileobj
root = Path(__file__).resolve().parent
out = root / 'experiment_inputs.zip'
if not out.exists():
    with out.open('xb') as stream:
        for n in range(1, 5):
            with (root / f'experiment_inputs.zip.part{n:02}').open('rb') as part:
                copyfileobj(part, stream)
if sha256(out.read_bytes()).hexdigest() != '8bb2864ba73167b6848cb332692c0f7520949b8335721103b6f77bf72ef5377d':
    raise SystemExit('Checksum mismatch. Check all four parts and rebuild in a fresh directory.')
print('Verified experiment_inputs.zip')
