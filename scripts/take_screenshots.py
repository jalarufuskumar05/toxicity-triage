"""Take the report screenshots from the running app (python app.py must be running).

    pip install playwright==1.66.0
    python scripts/take_screenshots.py          # uses the installed Microsoft Edge

Writes docs/screenshots/input.png, result.png, queue.png.
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:5000"
COMMENT = "Anyone who votes for that party is a brain-dead moron."

with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge")
    page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
    page.emulate_media(reduced_motion="reduce")       # no animations mid-capture
    page.goto(URL)
    page.add_style_tag(content=".reveal{opacity:1!important;transform:none!important}")

    page.fill("#text", COMMENT)
    page.locator("#form").screenshot(path=str(OUT / "input.png"))

    page.click("#submit")
    page.wait_for_selector("#body:not([hidden])")
    page.wait_for_timeout(1200)
    page.locator("#result").screenshot(path=str(OUT / "result.png"))

    page.set_input_files("#file", str(ROOT / "static" / "sample_thread.csv"))
    page.wait_for_selector("#table tbody tr:not(.placeholder)")
    page.wait_for_timeout(800)
    page.locator("#queue .queue").screenshot(path=str(OUT / "queue.png"))

    page.goto(URL)
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / "hero.png"))
    browser.close()
print("screenshots in", OUT)
