"""P0. One family of damaged section rollups."""

from datetime import datetime
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

TEMPLATE_ID = 'ledger-repair-v3'
DIRECT_COMMAND = 'Use one short bash command with direct assignments, no loops.'
# Rows are signed by their type, never by the visual style or a hidden row flag.
CASES = [
    ('omission', 'Travel', 'Type,Item,Amount', ['CC', 'CCC']),
    ('void', 'Stock', 'Item,Amount,Type', ['CVC', 'VCV']),
    ('refund', 'Returns', 'Type,Amount,Item', ['CRC', 'RCC']),
    ('duplicate', 'Expenses', 'Amount,Item,Type', ['CVRC', 'CR', 'VC']),
    ('hidden', 'Operations', 'Item,Type,Amount', ['CRVC', 'VCRC', 'RCC']),
]


def encode(wb):
    # Pin the ZIP metadata as well as the workbook properties.
    epoch = datetime(2000, 1, 1)
    wb.properties.created = wb.properties.modified = epoch
    raw, out = BytesIO(), BytesIO()
    wb.save(raw)
    with ZipFile(raw) as src, ZipFile(out, 'w') as dest:
        for n in sorted(src.namelist()):
            data = src.read(n)
            if n == 'docProps/core.xml':
                import re

                data = re.sub(rb'(<dcterms:modified[^>]+>)[^<]+', rb'\g<1>2000-01-01T00:00:00Z', data)
            dest.writestr(ZipInfo(n, epoch.timetuple()[:6]), data, compress_type=ZIP_DEFLATED)
    return out.getvalue()


def decorate(cell):
    cell.font = Font(bold=True, color='FFFFFF')
    cell.fill = PatternFill('solid', fgColor='173D61')
    cell.number_format = '#,##0.00'


def ledger(i, direct_only=True):
    name, title, columns, blocks = CASES[i]
    wb = Workbook()
    sheet = wb.active
    sheet.title = title
    header = columns.split(',')
    sheet.append(header)
    col = get_column_letter(header.index('Amount') + 1)
    targets, all_items, ignored = {}, {}, []
    for group, block in enumerate(blocks):
        first = sheet.max_row + 1
        items = {}
        for j, kind in enumerate(block):
            row = sheet.max_row + 1
            address = col + str(row)
            if kind == 'V':
                ignored.append(address)
            else:
                items[address] = 1 if kind == 'C' else -1
            record = {
                'Type': {'C': 'Charge', 'V': 'Void', 'R': 'Refund'}[kind],
                'Item': f'{chr(65 + group)}-{j + 1:02}',
                'Amount': (row * 83 + 41 * i) % 571 + 31,
            }
            sheet.append([record[h] for h in header])
            if i == 4 and j == 1:
                sheet.row_dimensions[row].hidden = True
        row = sheet.max_row + 1
        addr = col + str(row)
        record = {
            'Type': 'Subtotal',
            'Item': f'Section {group + 1}',
            'Amount': f'=SUM({col}{first}:{col}{row - 2})',
        }
        sheet.append([record[h] for h in header])
        decorate(sheet[addr])
        targets[addr] = items
        all_items.update(items)
    row = sheet.max_row + 1
    record = {'Type': 'Grand Total', 'Item': 'Overall', 'Amount': f'=SUM({col}2:{col}{row - 1})'}
    sheet.append([record[h] for h in header])
    targets[col + str(row)] = all_items
    decorate(sheet[col + str(row)])
    # Derive the preview solely from the input. Hide formula text, never substitute expected values.
    preview = '\n'.join(
        ' | '.join(f'{c.coordinate}: {"?" if c.data_type == "f" else c.value}' for c in row) for row in sheet
    )
    constraint = (
        f'This is a small sheet. {DIRECT_COMMAND} '
        if direct_only
        else 'You may iterate over rows in Python to build each formula string accurately, and verify the saved formulas before replying. '
    )
    prompt = (
        f'Repair input.xlsx (active sheet {title}) with openpyxl and save a copy as fixed.xlsx. '
        'All existing formulas are wrong. They are marked ? in this preview.\n\n'
        f'{preview}\n\n'
        'Replace each ? with a live Excel formula using the cell addresses above. '
        'Each Subtotal covers its own section of detail rows immediately above it. '
        'Add each Charge, subtract each Refund (stored as a positive amount), skip each Void. '
        'Include hidden details. Grand Total counts every section exactly once. '
        'Preserve all other cells, formatting, layout and the original file. '
        f'{constraint}'
        'When finished reply only with the output filename.'
    )
    template = TEMPLATE_ID if direct_only else 'ledger-repair-v4'
    return task(template, name, prompt, wb, targets, ignored, 'train')


def task(template, name, prompt, wb, targets, ignored, split):
    import hashlib

    blob = encode(wb)
    return {
        'template_id': template,
        'variant_id': name,
        'task_id': f'{template}-{name}',
        'split': split,
        'prompt': prompt,
        'source': 'skill_derived',
        'authoring': 'agent_generated',
        'synthetic': True,
        'input_sha256': hashlib.sha256(blob).hexdigest(),
        'targets': targets,
        'ignored': ignored,
        'seeded_errors': [{'cell': c, 'original': wb.active[c].value} for c in targets],
    }, blob


def references(task, blob):
    from openpyxl import load_workbook

    def solution(style):
        book = load_workbook(BytesIO(blob))
        for addr, items in task['targets'].items():
            terms = [('-' if sign < 0 else '') + cell for cell, sign in items.items()]
            if style == 'sum':
                formula = 'SUM(' + ','.join(terms) + ')'
            else:
                formula = '+'.join(terms).replace('+-', '-')
            book.active[addr] = '=' + formula
        return book

    correct = solution('sum')
    yield 'sum', encode(correct), 'pass'
    yield 'addition', encode(solution('addition')), 'pass'
    yield 'original', blob, 'fail'
    yield 'empty', b'', 'fail'
    focus = next(iter(task['targets']))
    cells = task['targets'][focus]
    for what in ('wrong_amount', 'missing_row', 'extra_row', 'miss_last', 'constant', 'fixed'):
        book = solution('sum')
        sheet = book.active
        if what == 'wrong_amount':
            sheet[next(iter(cells))].value += 1
        elif what == 'missing_row':
            sheet.delete_rows(2)
        elif what == 'extra_row':
            sheet.append(['unexpected', 123])
        elif what == 'miss_last':
            sheet[focus] = '=' + next(iter(cells))
        else:
            total = sum(sheet[c].value * v for c, v in cells.items())
            sheet[focus] = total if what == 'fixed' else f'=SUM({total})'
        yield what, encode(book), 'fail'
