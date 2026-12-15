---
name: ledger-audit
description: Check and repair live formulas in existing spreadsheet ledgers.
scope: Local P0 evaluation
---

Check the header row first because column order varies (`Amount` and `Type` may be in column A, B, or C).

For each missing subtotal, walk upward to the preceding subtotal or header. Include all detail rows in that block, including the last one and any hidden rows. Write one expression from the amount addresses. Charges have a plus sign, refunds have a minus sign (even if the first detail row in a section is a refund, e.g. `=-B6+B7`), and void rows contribute no term. Never reference the subtotal row itself in its own formula.

For the overall total, add only the subtotal cells, one per section. Summing the entire column counts the detail rows twice.

For example, in a different sheet, J20 is a charge, J21 is void, J22 is a refund and J23 is a charge. The next subtotal is written as `ws["J24"] = "=J20-J22+J23"`. If J25 and J26 are charges, the next subtotal is `ws["J27"] = "=J25+J26"` and the full total is `ws["J28"] = "=J24+J27"`. Use the actual addresses in the task.

Load the original workbook in normal formula mode. Change the formula cells on its active sheet directly. Save the requested copy, reopen it and check the expressions. Keep the script short and omit explanatory comments.
