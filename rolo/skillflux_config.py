"""Optional SkillFlux export settings. Read config/skillflux.json when present, else use the built-in defaults."""

import json
from pathlib import Path

from . import CONFIG

# Built-in defaults, kept identical to config/skillflux.json so behaviour never
# depends on the config file being present.
DEFAULTS = {
    'profile_id': 'qwen3-4b-lora',
    'base_model': 'Qwen/Qwen3-4B-Instruct-2507',
    'catalog_url': 'https://skillflux.app/data/v2/',
    'trace_url': 'https://skillflux.app/traces/{trace_id}/',
    'dataset_url': 'https://skillflux.app/datasets/{slug}/{version}/',
    'cards': {
        'diagnosing-bugs': (
            'python-debugging',
            dict(en='Python · Reproduce a bug and verify the fix', zh='Python 排错 · 从复现到回归'),
            dict(en='Regression debugging', zh='故障复现与修复'),
            dict(
                en='Reproduce a failure in a small Python module, change the implementation and run the regression test again.',
                zh='复现 Python 函数的错误，修改实现，再用同一份回归测试核对修复结果。',
            ),
        ),
        'tdd': (
            'python-test-first',
            dict(en='Python · Write the failing test first', zh='Python 测试先行 · 从失败断言到实现'),
            dict(en='Test-driven development', zh='测试驱动开发'),
            dict(
                en='Write a test against an agreed interface. Observe the failure before implementing the function, then run the test again.',
                zh='针对约定接口先写测试，确认测试在原始代码上失败，再实现函数并重新运行测试。',
            ),
        ),
        'xlsx': (
            'xlsx-live-formulas',
            dict(en='Excel · Formulas that survive input changes', zh='Excel 公式修复 · 改动输入后重算'),
            dict(en='Spreadsheet formula repair', zh='工作簿公式修复'),
            dict(
                en='Edit a workbook with openpyxl. Check recalculated results on the original data and on changed inputs in LibreOffice Calc.',
                zh='用 openpyxl 修复工作簿中的目标单元格。通过 LibreOffice Calc 分别对原始输入和变更后的输入重算。',
            ),
        ),
        'frontend-design': (
            'responsive-interface',
            dict(en='Frontend · Responsive single-page designs', zh='前端设计 · 自适应单页'),
            dict(en='Responsive layout', zh='响应式布局'),
            dict(
                en='Build a self-contained HTML page. Check the requested copy, layout and behavior in Chromium at 375 and 1440 pixels.',
                zh='根据设计要求生成独立 HTML 页面，在 375 和 1440 像素宽的 Chromium 窗口核对文案、布局和交互。',
            ),
        ),
        'webapp-testing': (
            'playwright-browser-checks',
            dict(en='Playwright · Verify a browser interaction', zh='Playwright 浏览器实测 · 用截图核对交互'),
            dict(en='Browser testing', zh='浏览器交互测试'),
            dict(
                en='Interact with a local web page in Chromium, capture the resulting screen and transcribe the visible result. Check both independently.',
                zh='用 Chromium 操作本地页面，保存最终截图并摘录可见结果。独立执行同一交互，分别核对图像和文字。',
            ),
        ),
    },
}


def load(path=None):
    """Return the settings dict. Missing config file falls back to DEFAULTS unchanged."""
    path = CONFIG / 'skillflux.json' if path is None else Path(path)
    if not path.exists():
        return DEFAULTS
    data = json.loads(path.read_text())
    cards = data.get('cards', {})
    return dict(
        DEFAULTS,
        **{k: v for k, v in data.items() if k != 'cards'},
        cards={name: tuple(card) for name, card in cards.items()} if cards else DEFAULTS['cards'],
    )