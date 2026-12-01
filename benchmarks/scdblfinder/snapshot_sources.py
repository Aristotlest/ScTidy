#!/usr/bin/env python3
"""Verify that the pre-score staging snapshot still matches its frozen hashes."""
import hashlib,json,argparse
from pathlib import Path
project=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(); parser.add_argument('--snapshot',required=True)
target=Path(parser.parse_args().snapshot)
manifest=json.loads((target/'snapshot.json').read_text())
if not manifest.get('before_real_model_scores'): raise SystemExit('snapshot lacks pre-score attestation')
for name,digest in manifest['sources_sha256'].items():
 p=target/name
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest: raise SystemExit(f'snapshot hash mismatch: {name}')
 if hashlib.sha256((project/name).read_bytes()).hexdigest()!=digest: raise SystemExit(f'working source differs from pre-score snapshot: {name}')
print(f"verified {len(manifest['sources_sha256'])} frozen project sources")
