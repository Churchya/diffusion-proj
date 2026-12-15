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


def check_proof(page, width):
    """Check the released gallery against raw keyframe pixels and timestamps."""
    plates = IMAGES.parent / "plates"
    spec = json.loads((plates / "catalog.json").read_text(encoding="utf-8"))
    origins = {"M_0043": (190, 0), "M_0061": (214, 0), "M_0058": (0, 356), "M_0076": (0, 188)}
    grid = page.locator('.proof-grid[aria-busy="false"]')
    rail = page.locator("#proof-scrub")
    frame = page.locator("#proof-frame")
    play = page.locator("#proof-play")
    key = page.locator("#proof-key")
    grid.wait_for(state="visible")
    for clip, item in spec["clips"].items():
        if clip != "M_0043" and width not in (375, 1440):
            continue
        k = item["keyframe"]
        w, h = item["tile"]
        if clip != "M_0043":
            page.locator(f'[data-clip="{clip}"]').click()
            grid.wait_for(state="visible")
        assert frame.text_content() == f"{k} / 80"
        assert clip in page.locator("#proof-poster").get_attribute("href")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

        def pixels(cols, zoom):
            x, y = origins[clip] if zoom else (0, 0)
            size = [512, 512] if zoom else [w, h]
            actual = grid.locator("canvas").evaluate_all(
                """cells => cells.map(c => [c.width, c.height, ...c.getContext('2d')
                .getImageData(238, 235, 1, 1).data.slice(0, 3)])""")
            expected = [[*size, *im.getpixel(((i % 3) * w + x + 238, (i // 3) * h + y + 235))]
                        for i in cols]
            assert actual == expected, (clip, actual, expected)

        with Image.open(plates / f"{clip}.webp") as im:
            pixels((0, 1, 2, 5), True)
            page.select_option("#proof-method", "4")
            page.select_option("#proof-source", "3")
            pixels((3, 4, 2, 5), True)
            page.locator("#proof-zoom").click()
            pixels((3, 4, 2, 5), False)
            page.locator("#proof-zoom").click()
            page.select_option("#proof-method", "1")
            page.select_option("#proof-source", "0")
            grid.locator("button").nth(2).click()
            assert page.locator("#proof-lightbox").is_visible()
            page.locator('.light-methods button[value="5"]').click()
            actual = page.locator("#proof-lightbox canvas").evaluate(
                """c => [c.width, c.height, ...c.getContext('2d')
                   .getImageData(238, 235, 1, 1).data.slice(0, 3)]""")
            assert actual == [w, h, *im.getpixel((2*w + 238, h + 235))]
            page.keyboard.press("Escape")
            assert not page.locator("#proof-lightbox").is_visible()

            rail.press("ArrowRight")
            page.wait_for_function("k => document.querySelector('#proof-frame').value === k + ' / 80'", arg=k + 1)
            drag(page, rail, width <= 390)
            page.wait_for_function("() => /^1[5-9] |^2[0-5] /.test(document.querySelector('#proof-frame').value)")
            key.click()
            pixels((0, 1, 2, 5), True)
            play.click()
            page.wait_for_function("() => +document.querySelector('#proof-scrub').value < 16")
            play.click()
            assert not page.locator("#proof-status").is_visible()
            key.click()
            pixels((0, 1, 2, 5), True)
    page.locator('[data-suite="except_14_and_probe2"]').click()
    assert "47" in page.locator("#suite-main").text_content()
    assert "10.9%" in page.locator("#evaluation .section-lead").text_content()
    page.locator('[data-suite="full80"]').click()
    assert "15.1081" in page.locator("#evaluation table").text_content()
    assert "48.1%" in page.locator("#evaluation .section-lead").text_content()
    page.evaluate('location.hash="#results"')
    page.locator("#scene-picker button").nth(2).click()
    assert page.locator(".sheet svg").first.get_attribute("viewBox") == "0 508 320 212"



def check_landing(browser, url, width, scripts):
    # A transparent ancestor still passes Playwright's usual visibility check.
    # Test normal motion explicitly: reduced motion once hid a broken reveal.
    page = browser.new_page(viewport={"width": width, "height": 900},
                            is_mobile=width < 600, java_script_enabled=scripts,
                            reduced_motion="no-preference")
    try:
        page.route("**/*", lambda route: route.continue_()
                   if urlsplit(route.request.url).netloc == urlsplit(url).netloc else route.abort())
        page.goto(url + "/", wait_until="load")
        for selector in (".hero h1", ".hero-note", "#problem h2", "#problem .prose",
                         "#methods h2", "#evaluation h2", "#results h2", "#try-title"):
            element = page.locator(selector)
            assert element.is_visible() and element.evaluate(
                "el => el.checkVisibility({checkOpacity: true, checkVisibilityCSS: true})"
            ), f"Invisible: {selector}, {width}px, scripts={scripts}"
        photos = page.locator(".hero-panel img, #problem img")
        assert photos.count() == 4 and photos.evaluate_all(
            "els => els.every(el => el.naturalWidth && el.checkVisibility({checkOpacity: true}))"
        )
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert page.locator("a[href^='#']").evaluate_all(
            "links => links.every(a => document.getElementById(a.hash.slice(1)))"
        )
        assert "demo_cli.py" not in page.locator("body").inner_text()
    finally:
        page.close()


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
    page.goto(url + "/#video", wait_until="domcontentloaded")
    check_proof(page, width)
    page.evaluate('location.hash="#motion"')
    check_panel(page, "motion", width)
    if expect_gallery:
        page.evaluate('location.hash="#recovery"')
        check_panel(page, "recovery", width)
    page.evaluate('location.hash="#study"')
    page.locator("#study-pairs").wait_for(state="visible")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not issues, issues
    print("Verified", width, "px: Coherent + M_0006", "+ recovery" if expect_gallery else "")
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
                for width in (390, 1440):
                    for scripts in (True, False):
                        check_landing(browser, url, width, scripts)
                for width in WIDTHS:
                    run(browser, url, width, gallery)
            finally:
                browser.close()
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
