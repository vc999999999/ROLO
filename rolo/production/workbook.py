"""Generic openpyxl cell reads and writes. The agent supplies every cell, formula and file name."""

BOOK_TOOL = dict(
    name="openpyxl",
    description=(
        "Open an Excel file using openpyxl. Call with path only to see the sheet contents. "
        "For a new copy, pass path, output and all edits together. Each edit specifies sheet, cell and "
        "value. Supply live formulas as Excel strings beginning with =. No Python source required."
    ),
    parameters=dict(
        type="object",
        additionalProperties=False,
        required=["path"],
        properties=dict(
            path=dict(type="string", description="Source XLSX file"),
            output=dict(type="string", description="New XLSX file after all edits"),
            edits=dict(
                type="array",
                maxItems=64,
                items=dict(
                    type="object",
                    additionalProperties=False,
                    required=["sheet", "cell", "value"],
                    properties=dict(
                        sheet=dict(type="string", description="Worksheet name"),
                        cell=dict(type="string", description="One A1 cell reference"),
                        value=dict(type="string", description="New cell text or live formula"),
                    ),
                ),
            ),
        ),
    ),
)
BOOK_HELP = (
    "You have a local openpyxl tool for workbook edits. The initial file is input.xlsx. "
    "Inspect it by passing just path if needed. Supply the source path, output file name and all "
    "edits in a single call. Use Excel formulas referencing cells for live calculations. The tool "
    "reads the saved cells back and reports their formulas. Reply briefly in the user's language."
)
BOOK_SCRIPT = """
from pathlib import Path
import re
from openpyxl import load_workbook

def filename(key):
    name=request[key]
    assert Path(name).name==name and name.endswith('.xlsx')
    return name

source=filename('path')
book=load_workbook(source,data_only=False,keep_links=False)
changes=request.get('edits',[])
if not changes:
    for sheet in book:
        print('Sheet',sheet.title)
        for row in sheet.iter_rows(max_row=min(100,sheet.max_row),max_col=min(26,sheet.max_column)):
            hidden=sheet.row_dimensions[row[0].row].hidden
            print('[hidden]' if hidden else '', ' | '.join(
                str(cell.coordinate)+'='+str(cell.value) for cell in row if cell.value is not None))
else:
    dest=filename('output')
    assert source!=dest
    for change in changes:
        ref=change['cell']
        assert re.fullmatch(r'[A-Za-z]{1,3}[1-9][0-9]{0,5}',ref)
        book[change['sheet']][ref]=change['value']
    book.save(dest)
    saved=load_workbook(dest,data_only=False)
    print('Saved',dest)
    for change in changes:
        sheet,ref=change['sheet'],change['cell']
        print(sheet+'!'+ref, saved[sheet][ref].value)
"""
