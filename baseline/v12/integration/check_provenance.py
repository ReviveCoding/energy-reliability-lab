"""Audit the preserved baseline and declared fresh seed identifiers."""
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    baseline = json.loads((ROOT / 'v12/PRESERVED_BASELINE_MANIFEST.json').read_text())
    groups = {
        'DeviceGuard-Sense development': (1210103, 4),
        'DeviceGuard-Sense selection': (1215103, 4),
        'DeviceGuard-Sense final': (1220103, 16),
        'MarketForge-QTR-Energy development': (1230103, 4),
        'MarketForge-QTR-Energy final': (1240103, 16),
        'SignalForge-QX-Acquire new calibration': (1250103, 32),
        'SignalForge-QX-Acquire selection': (1260103, 16),
        'SignalForge-QX-Acquire final': (1270103, 16),
        'PhysicalTwin-Audit development': (1280103, 4),
        'PhysicalTwin-Audit final': (1290103, 16),
        'TwinResolve-Interval development': (1300103, 4),
        'TwinResolve-Interval final': (1310103, 16),
    }
    seeds = {name: [base + 137 * i for i in range(n)] for name, (base, n) in groups.items()}
    flat = [s for group in seeds.values() for s in group]
    assert len(flat) == len(set(flat))
    # Search whole integer tokens only; raw arrays are not interpreted as seed metadata.
    pattern = re.compile(r'(?<![0-9A-Za-z_.])(?:' + '|'.join(map(str, sorted(flat))) + r')(?![0-9A-Za-z_.])')
    mismatches, seed_text_hits = [], []
    examined_text = 0
    total_bytes = 0
    for rel, expected in baseline['files'].items():
        p = ROOT / rel
        if not p.is_file():
            mismatches.append({'path': rel, 'reason': 'missing'})
            continue
        data = p.read_bytes()
        total_bytes += len(data)
        if len(data) != expected['size_bytes'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
            mismatches.append({'path': rel, 'reason': 'bytes_changed'})
        if p.suffix.lower() in ('.json', '.csv', '.py', '.md', '.txt', '.log'):
            examined_text += 1
            hits = sorted(set(pattern.findall(data.decode('utf-8', errors='ignore'))))
            if hits:
                seed_text_hits.append({'path': rel, 'integer_tokens': hits})
    result = dict(passed=not mismatches and not seed_text_hits,
        checked_utc=datetime.now(timezone.utc).isoformat(),
        baseline_files=len(baseline['files']), baseline_bytes=total_bytes,
        byte_mismatches=mismatches, fresh_seed_groups=seeds, fresh_seed_count=len(flat),
        text_files_scanned=examined_text, prior_seed_token_hits=seed_text_hits,
        scope='Fresh primary simulation/release seeds only. Historical training banks and fixed external targets are explicitly reused. Not a new-household claim.')
    (HERE / 'PROVENANCE_VERIFICATION.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'fresh_seed_groups'}, indent=2))
    assert result['passed']


if __name__ == '__main__':
    main()
