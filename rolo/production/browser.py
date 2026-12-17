"""A small, declarative Playwright interface for local pages, without navigation or setup code."""

METHODS = ["click", "fill", "press", "check", "uncheck", "select_option", "wait_for"]
BROWSER_TOOL = dict(
    name="browser",
    description=(
        "Operate the local index.html in Chromium via Playwright. Each call starts on the initial page. "
        "Send all actions in order in one request. To save evidence set screenshot to a PNG file name, "
        "text_selector to a CSS selector and text_file to a TXT file name. Returns the visible page text. "
        "Use actions=[] for a layout check."
    ),
    parameters=dict(
        type="object",
        additionalProperties=False,
        required=["actions"],
        properties=dict(
            actions=dict(
                type="array",
                maxItems=12,
                items=dict(
                    type="object",
                    additionalProperties=False,
                    required=["action", "selector"],
                    properties=dict(
                        action=dict(type="string", enum=METHODS),
                        selector=dict(type="string", description="CSS selector for the element"),
                        value=dict(
                            type="string",
                            description="Text for fill, key for press or option for select_option",
                        ),
                    ),
                ),
            ),
            screenshot=dict(type="string", description="Optional PNG file name"),
            text_selector=dict(type="string", description="CSS selector whose visible text to save"),
            text_file=dict(type="string", description="Optional text file name for text_selector"),
            width=dict(type="integer", minimum=300, maximum=2000, description="Optional viewport width"),
        ),
    ),
)

BROWSER_HELP = (
    " Use the browser tool for checks. It opens the local index.html automatically in a new Chromium page. "
    "Use a single call with ordered JSON actions and any requested evidence. Example action: "
    '{"action":"click","selector":"#details"}. Use CSS selectors including # for IDs. '
    "For new pages use write, embedded styles and offline resources only."
)

# Runs inside the isolated Chromium worker. Both private and exported replays use these same bytes.
BROWSER_SCRIPT = """
if 'width' in request:
    page.set_viewport_size({'width':request['width'],'height':820})
for step in request['actions']:
    method=step['action']
    if method not in ALLOWED_METHODS:
        raise ValueError('unsupported browser action')
    locator=page.locator(step['selector'])
    args=[step['value']] if method in ('fill','press','select_option') else []
    getattr(locator,method)(*args)
def dest(name,suffix):
    file=Path(request[name])
    if file.name!=request[name] or file.suffix!=suffix:
        raise ValueError('expected a local file name')
    return file
page.wait_for_timeout(350)
if 'text_file' in request:
    text=page.locator(request['text_selector']).inner_text().strip()
    dest('text_file','.txt').write_text(text)
if 'screenshot' in request:
    page.screenshot(path=str(dest('screenshot','.png')))
print(page.locator('body').inner_text())
print('Viewport:',page.viewport_size['width'],'Content width:',page.evaluate('document.documentElement.scrollWidth'))
""".replace("ALLOWED_METHODS", repr(METHODS))
