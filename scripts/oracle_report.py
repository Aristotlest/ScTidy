"""Summarise an R-oracle deviation report (``SCTIDY_ORACLE_REPORT`` JSON lines).

Each line is written by ``tests/_oracle.py::compare``/``record``. The summary has
one row per (test, label): number of comparisons, tolerance, the maximum
observed absolute and relative deviation, whether every comparison matched
exactly, whether all passed, and the R package versions.

    python scripts/oracle_report.py report.jsonl            # TSV on stdout
    python scripts/oracle_report.py report.jsonl --format md -o summary.md

Standard library only.
"""
import argparse
import json
import sys

COLUMNS = ['test', 'label', 'n', 'rtol', 'atol', 'max_abs', 'max_rel', 'all_exact', 'all_passed', 'versions']


def _max(values):
    values = [v for v in values if v is not None]
    return max(values) if values else None


def _join(values):
    return ','.join(sorted({json.dumps(v) if not isinstance(v, str) else v for v in values}))


def summarise(lines):
    groups = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        entry = json.loads(line)
        groups.setdefault((entry.get('test') or '', entry['label']), []).append(entry)
    rows = []
    for (test, label), entries in groups.items():
        versions = {}
        for entry in entries:
            versions.update(entry.get('versions') or {})
        rows.append({
            'test': test, 'label': label, 'n': len(entries),
            'rtol': _join(e['rtol'] for e in entries), 'atol': _join(e['atol'] for e in entries),
            'max_abs': _max(e.get('max_abs') for e in entries),
            'max_rel': _max(e.get('max_rel') for e in entries),
            'all_exact': all(e.get('exact_match') for e in entries),
            'all_passed': all(e.get('passed') is not False for e in entries),
            'versions': ' '.join(f'{k}={v}' for k, v in sorted(versions.items())),
        })
    return rows


def _cell(value):
    if value is None:
        return 'NA'
    if isinstance(value, float):
        return f'{value:.3g}'
    return str(value)


def render(rows, fmt):
    out = []
    if fmt == 'md':
        out.append('| ' + ' | '.join(COLUMNS) + ' |')
        out.append('|' + ' --- |' * len(COLUMNS))
        for row in rows:
            out.append('| ' + ' | '.join(_cell(row[c]).replace('|', '\\|') for c in COLUMNS) + ' |')
    else:
        out.append('\t'.join(COLUMNS))
        for row in rows:
            out.append('\t'.join(_cell(row[c]) for c in COLUMNS))
    return '\n'.join(out) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('report', help='JSON-lines file written via SCTIDY_ORACLE_REPORT')
    parser.add_argument('--format', choices=('tsv', 'md'), default='tsv')
    parser.add_argument('-o', '--output', help='write here instead of stdout')
    args = parser.parse_args(argv)
    with open(args.report, encoding='utf-8') as handle:
        text = render(summarise(handle), args.format)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
