"""Exercise the local FastAPI preview, including the optional recovery gallery.

Run from the checkout: python demo/check_replay_ui.py [--browser PATH].
Install the preview dependencies and Playwright first. If a supported Chrome
or Edge is not already installed, use `playwright install chromium`.
No model, internet connection, or signed-in browser is used.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from urllib.parse import urlsplit

from PIL import Image
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "demo/site/img"
WIDTHS = (320, 375, 450, 768, 1024, 1440)


def verify_pixels(page, name, case, method, row, item=None):
    """Check that each visible canvas samples the exact same source row."""
    actual = page.locator(f".{name}-grid canvas").evaluate_all(
        """cells => cells.map(c => [c.width, c.height,
             ...c.getContext('2d').getImageData(11, 9, 1, 1).data.slice(0, 3)])"""
    )
    prefix = "m6" if name == "motion" else "recovery"
    with Image.open(IMAGES / f"{prefix}-{case}.png") as image:
        w = image.width // 5
        h = image.height // (1 if case == "scene" else 16)
        expected = [[w, h, *image.getpixel((11 + i*w, 9 + h*row))] for i in (0, method, 3, 4)]
    assert actual == expected, (name, case, method, row)
    if item:
        old = "B" if method == 1 else "prior"
        for label, key in (("result", "candidate"), ("prior", old)):
            score = item["methods"][key]["whole_crop_mae"]
            assert page.locator(f"#recovery-{label}").text_content() == f"{score:.2f}"


def drag(page, rail, mobile):
    rail.scroll_into_view_if_needed()
    r = rail.bounding_box()
    y = r["y"] + r["height"] / 2
    if mobile:
        cdp = page.context.new_cdp_session(page)
        try:
            for i, x in enumerate((.96, .90, .75, .50, .40, .25)):
                point = {"x": r["x"] + r["width"] * x, "y": y, "id": 1}
                cdp.send("Input.dispatchTouchEvent", {
                    "type": "touchMove" if i else "touchStart", "touchPoints": [point]})
            cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        finally:
            cdp.detach()
    else:
        page.mouse.move(r["x"] + r["width"] - 7, y)
        page.mouse.down()
        page.mouse.move(r["x"] + r["width"] * .25, y, steps=8)
        page.mouse.up()


def check_panel(page, name, width):
    archived = name == "motion"
    if archived:
        cases = {"seat": None, "sign": None, "wall": None, "scene": None}
        first, start, initial, key = "seat", 61, 0, "region"
    else:
        cases = json.loads((IMAGES / "recovery.json").read_text(encoding="utf-8"))["gallery"]
        first, start, initial, key = "lamp", cases["lamp"]["first"], 7, "sample"
    grid = page.locator(f".{name}-grid")
    grid.wait_for(state="visible")
    rail = page.locator(f"#{name}-scrub")
    play = page.locator(f"#{name}-play")
    verify_pixels(page, name, first, 1, initial, cases[first])
    assert page.locator("#" + name).evaluate("a => a.scrollWidth <= a.clientWidth + 1")
    rail.press("ArrowRight")
    verify_pixels(page, name, first, 1, initial + 1, cases[first])
    rail.press("End")
    verify_pixels(page, name, first, 1, 15, cases[first])
    page.select_option(f"#{name}-method", "2")
    verify_pixels(page, name, first, 2, 15, cases[first])
    drag(page, rail, width <= 390)
    frame = int(rail.input_value())
    assert start < frame < start + 9, frame
    verify_pixels(page, name, first, 2, frame - start, cases[first])
    play.click()
    page.wait_for_function("([id, f]) => +document.getElementById(id).value !== f",
                           arg=[name + "-scrub", frame])
    play.click()
    for case, item in cases.items():
        page.locator(f'[data-{key}="{case}"]').click()
        grid.wait_for(state="visible")
        verify_pixels(page, name, case, 2, initial, item)
        assert rail.is_visible() == (case != "scene")
    if width == max(WIDTHS):
        prefix, absent, wrong = ("m6", "wall", "sign") if archived else ("recovery", "weak", "gain")
        page.route(f"**/img/{prefix}-{absent}.png", lambda route: route.abort())
        page.route(f"**/img/{prefix}-{wrong}.png",
                   lambda route: route.fulfill(path=IMAGES / "m6-scene.png"))
        page.reload(wait_until="domcontentloaded")
        grid.wait_for(state="visible")
        for case, hint in ((absent, "无法读取"), (wrong, "尺寸")):
            page.locator(f'[data-{key}="{case}"]').click()
            page.wait_for_function("([id,t]) => document.getElementById(id).textContent.includes(t)",
                                   arg=[name + "-status", hint])
            assert not grid.is_visible()
        page.locator(f'[data-{key}="{first}"]').click()
        grid.wait_for(state="visible")
        verify_pixels(page, name, first, 1, initial, cases[first])


def run(browser, url, width, expect_gallery):
    mobile = width <= 390
    page = browser.new_page(viewport={"width": width, "height": 935},
                            is_mobile=mobile, has_touch=mobile, reduced_motion="reduce")
    page.set_default_timeout(7000)
    issues = []

    def local_only(route):
        if urlsplit(route.request.url).netloc == urlsplit(url).netloc:
            return route.continue_()
        issues.append(("external", route.request.url))
        return route.abort()

    page.route("**/*", local_only)
    page.on("pageerror", lambda e: issues.append(str(e)))
    page.on("response", lambda r: issues.append((r.status, r.url)) if r.status >= 400 else None)
    page.goto(url + "/#motion", wait_until="domcontentloaded")
    check_panel(page, "motion", width)
    if expect_gallery:
        page.evaluate('location.hash="#recovery"')
        check_panel(page, "recovery", width)
    page.evaluate('location.hash="#study"')
    page.locator("#study-pairs").wait_for(state="visible")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not issues, issues
    print("Verified", width, "px: M_0006", "+ recovery" if expect_gallery else "")
    page.close()


def main():
    if not __debug__:
        raise RuntimeError("Run without python -O so the assertions are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", help="Chrome/Edge executable (default: local or Playwright Chromium)")
    opts = parser.parse_args()
    exe = opts.browser or shutil.which("google-chrome") or shutil.which("chromium")
    html = (ROOT / "demo/site/index.html").read_text(encoding="utf-8")
    gallery = (IMAGES / "recovery.json").is_file()
    assert ('id="recovery"' in html) == gallery, "Gallery markup and data must ship together"
    with closing(socket.socket()) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-B", "-m", "uvicorn", "demo.server:app",
         "--host", "127.0.0.1", "--port", str(port), "--no-access-log", "--log-level", "warning"],
        env=dict(os.environ, DEMO_PRELOAD="0"), cwd=ROOT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(80):
            if proc.poll() is not None:
                raise RuntimeError("Local preview exited during startup")
            try:
                with local.open(url + "/api/status", timeout=1) as res:
                    assert json.load(res)["preview"] is True
                break
            except OSError:
                time.sleep(.2)
        else:
            raise TimeoutError("Local preview did not respond")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=exe, headless=True,
                                         args=["--disable-background-networking", "--disable-sync"])
            try:
                for width in WIDTHS:
                    run(browser, url, width, gallery)
            finally:
                browser.close()
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
