"""Runs only in the independent grading container. No model access."""
import base64
from copy import copy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from openpyxl import load_workbook


def read_submission(data):
    # Never open macros, embedded objects or external relationships in Calc.
    with ZipFile(BytesIO(data)) as z:
        if len(z.infolist()) > 128 or sum(e.file_size for e in z.infolist()) > 4_000_000:
            raise ValueError("oversize workbook")
        for info in z.infolist():
            if info.filename.lower().endswith(('.bin', '.vml')) or 'externalLinks/' in info.filename:
                raise ValueError("embedded object or link")
            if info.filename.endswith('.rels') and b'external' in z.read(info).lower():
                raise ValueError("external relationship")
    result = load_workbook(BytesIO(data))
    if len(result.worksheets) != 1 or result.defined_names:
        raise ValueError("unexpected worksheets or defined names")
    ws = result.active
    if ws.max_row > 256 or ws.max_column > 32:
        raise ValueError("unexpected dimensions")
    for row in ws:
        for c in row:
            if c.data_type == 'f' and re.search(
                    r"(?:\[|://|\\\\|#REF!|\b(?:DDE|HYPERLINK|WEBSERVICE|FILTERXML|INDIRECT|RTD)\s*\()",
                    str(c.value), re.I):
                raise ValueError("unsupported reference")
    return result


def calculate(src, out):
    files = sorted(src.glob('*.xlsx'))
    subprocess.run(['soffice', '-env:UserInstallation=' + (src / 'profile').as_uri(),
                    '--headless', '--convert-to', 'xlsx', '--outdir', str(out), *map(str, files)],
                   timeout=45, check=True, capture_output=True)
    if {p.name for p in files} != {p.name for p in out.glob('*.xlsx')}:
        raise RuntimeError('missing recalculation result')


def grade(task, frozen, data):
    checks = []

    def check(name, expected, actual):
        checks.append(dict(name=name, expected=expected, actual=actual,
                           passed=actual == expected, reason=None if actual == expected else 'mismatch'))

    def result():
        return dict(verdict='pass' if checks and all(c['passed'] for c in checks) else 'fail',
                    checks=checks)

    if sha256(frozen).hexdigest() != task['input_sha256']:
        raise RuntimeError("frozen input hash mismatch")
    original = load_workbook(BytesIO(frozen)).active
    targets = task['targets']
    if not targets or not all(targets.values()):
        raise RuntimeError('missing assertions')
    try:
        wb = read_submission(data)
    except Exception as exc:
        check("readable_safe_workbook", True, type(exc).__name__ + ': ' + str(exc)[:140])
        return result()
    ws = wb.active
    check('layout', [original.title, original.max_row, original.max_column],
          [ws.title, ws.max_row, ws.max_column])
    check('merged', str(original.merged_cells), str(ws.merged_cells))
    check('hidden', [i for i, r in original.row_dimensions.items() if r.hidden],
          [i for i, r in ws.row_dimensions.items() if r.hidden])
    for row in original:
        for c in row:
            addr = c.coordinate
            found = ws[addr]
            if addr in targets:
                check(addr + '.live', True, found.data_type == 'f')
            else:
                check(addr + '.value', c.value, found.value)
            check(addr + '.format', True, found.number_format == c.number_format
                  and found.font == copy(c.font) and found.fill == copy(c.fill)
                  and found.border == copy(c.border) and found.alignment == copy(c.alignment))
    if result()['verdict'] == 'fail':
        return result()
    # Change each source cell independently, including void rows. Never perturb the original.
    inputs = sorted({c for items in targets.values() for c in items} | set(task['ignored']))
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder)
        out = src / 'out'
        out.mkdir()
        cases = [(None, 0)] + [(c, 37 + i * 11) for i, c in enumerate(inputs)]
        for changed, delta in cases:
            if changed:
                ws[changed] = original[changed].value + delta
            wb.save(src / f'{changed or "base"}.xlsx')
            if changed:
                ws[changed] = original[changed].value
        calculate(src, out)
        for changed, delta in cases:
            name = changed or 'base'
            sheet = load_workbook(out / (name + '.xlsx'), data_only=True).active
            errors = [c.coordinate for row in sheet for c in row if c.data_type == 'e']
            check(name + '.errors', [], errors)
            for addr, items in targets.items():
                expected = sum((original[c].value + (delta if c == changed else 0)) * sign
                               for c, sign in items.items())
                check(name + '.' + addr, expected, sheet[addr].value)
    return result()


def main(argv=None):
    for line in sys.stdin:
        try:
            payload = json.loads(line)
            report = grade(payload['task'], base64.b64decode(payload['input']),
                           base64.b64decode(payload['submission']))
        except Exception as e:
            report = dict(verdict='ungraded', checks=[], reason=f'{type(e).__name__}: {str(e)[:200]}')
        print(json.dumps(report, default=str, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
