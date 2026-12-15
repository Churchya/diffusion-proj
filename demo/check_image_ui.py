"""Browser-only image editor tests. No model calls, files from users, or GPU."""
from email import policy
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "demo/site/img"
BLOWER = (250 / 960, 630 / 1024)
SANTA = (875 / 960, 375 / 1024)
EXTRA = (.58, .11)


def png(im):
    buf = BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def check_editor(browser, url, width):
    source = (SHOTS / "hero-before.jpg").read_bytes()
    with Image.open(BytesIO(source)) as im:
        w, h = im.size
        uploaded = png(im.resize((480, 512)))
    preset = Image.new("L", (w, h))
    ImageDraw.Draw(preset).ellipse(
        (w * BLOWER[0] - 45, h * BLOWER[1] - 24,
         w * BLOWER[0] + 45, h * BLOWER[1] + 24), fill=255,
    )
    mask = png(preset)
    replies = {
        "hero-osor.jpg": (SHOTS / "hero-osor.jpg").read_bytes(),
        "hero-sdxl.jpg": (SHOTS / "hero-sdxl.jpg").read_bytes(),
    }
    page = browser.new_page(viewport={"width": width, "height": 930},
                            is_mobile=width < 600, has_touch=width < 600,
                            reduced_motion="no-preference")
    page.set_default_timeout(8500)
    requests, slow_cache, slow_mask, errors = [], [], [], []
    hold_cache = hold_mask = False

    def handle(route):
        request = route.request
        net, path = urlsplit(request.url).netloc, urlsplit(request.url).path
        if net != urlsplit(url).netloc:
            errors.append(f"Unexpected external origin: {net}")
            return route.abort()
        if path == "/api/status":
            return route.fulfill(json={"osor": True, "sdxl": True, "preview": False, "loading": []})
        if path == "/api/samples":
            return route.fulfill(json=["000078"])
        if path == "/samples/000078/shot":
            return route.fulfill(content_type="image/jpeg", body=source)
        if path == "/samples/000078/mask":
            if hold_mask:
                slow_mask.append(route)
                return
            return route.fulfill(content_type="image/png", body=mask)
        if path == "/api/remove":
            mime = request.headers["content-type"]
            parsed = BytesParser(policy=policy.default).parsebytes(
                f"Content-Type: {mime}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii")
                + request.post_data_buffer
            )
            parts = {part.get_param("name", header="content-disposition"):
                     part.get_payload(decode=True) for part in parsed.iter_parts()}
            assert parts["method"] == b"osor" and parts["seed"] == b"42"
            requests.append(parts)
            return route.fulfill(content_type="image/jpeg", body=replies["hero-osor.jpg"])
        if hold_cache and request.resource_type == "fetch" and path.rsplit("/", 1)[-1] in replies:
            slow_cache.append(route)
            return
        return route.continue_()

    def choose_sample():
        page.locator("#sample-picker summary").click()
        page.locator(".sample").click()

    def wait_for_routes(found, count):
        for _ in range(75):
            if len(found) == count:
                return
            page.wait_for_timeout(35)
        raise AssertionError("Expected paused request not intercepted")

    def overlay(xy):
        return page.locator("#mask-display").evaluate(
            "(c, p) => c.getContext('2d').getImageData(p[0]*c.width,p[1]*c.height,1,1).data[3]", xy
        )

    def draw(xy):
        canvas = page.locator("#mask-display")
        canvas.evaluate("c => c.scrollIntoView({block: 'center', behavior: 'instant'})")
        rect = canvas.bounding_box()
        x = rect["x"] + xy[0] * rect["width"]
        y = rect["y"] + xy[1] * rect["height"]
        assert page.evaluate("p => document.elementFromPoint(p[0],p[1]).id === 'mask-display'", [x, y])
        if width < 600:
            page.touchscreen.tap(x, y)
        else:
            page.mouse.click(x, y)

    def expect_post(image, marks):
        count = len(requests)
        page.locator("#run").click()
        wait_for_routes(requests, count + 1)
        assert requests[-1]["image"] == image
        with Image.open(BytesIO(requests[-1]["mask"])) as bitmap, Image.open(BytesIO(image)) as image:
            assert bitmap.size == image.size
            gray = bitmap.convert("L")
            for xy, color in marks:
                assert gray.getpixel((int(xy[0] * gray.width), int(xy[1] * gray.height))) == color, (xy, color)
        page.locator("#result-osor.has-image").wait_for()

    try:
        page.route("**/*", handle)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url + "/#demo", wait_until="domcontentloaded")
        tabs = page.get_by_role("tablist")
        assert tabs.get_by_role("tab").all_text_contents() == ["Image", "Video"]
        image_tab = tabs.get_by_role("tab", name="Image", exact=True)
        video_tab = tabs.get_by_role("tab", name="Video", exact=True)
        assert image_tab.get_attribute("aria-selected") == "true"
        assert not page.locator("#video").is_visible()
        page.locator("#result-osor.has-image").wait_for()
        page.locator("#result-sdxl.has-image").wait_for()
        assert overlay(BLOWER) > 0 and overlay(SANTA) == 0
        page.locator('[data-method="osor"]').click()
        expect_post(source, [(BLOWER, 255), (SANTA, 0)])
        draw(SANTA)
        assert overlay(BLOWER) == 0 and overlay(SANTA) > 0
        assert page.locator(".result.has-image").count() == 0
        expect_post(source, [(BLOWER, 0), (SANTA, 255)])
        draw(EXTRA)
        assert page.locator(".result.has-image").count() == 0
        expect_post(source, [(BLOWER, 0), (SANTA, 255), (EXTRA, 255)])
        page.locator("#clear-mask").click()
        assert all(overlay(xy) == 0 for xy in [BLOWER, SANTA, EXTRA])
        before = len(requests)
        page.locator("#run").click()
        assert len(requests) == before and page.locator(".result.has-image").count() == 0

        # Late cached output must not replace the results of a newly drawn mask.
        hold_cache = True
        choose_sample()
        wait_for_routes(slow_cache, 2)
        assert overlay(BLOWER) > 0
        draw(SANTA)
        for pending in slow_cache:
            pending.fulfill(content_type="image/jpeg", body=replies[pending.request.url.rsplit("/", 1)[-1]])
        page.wait_for_timeout(100)
        assert page.locator(".result.has-image").count() == 0
        assert overlay(BLOWER) == 0 and overlay(SANTA) > 0
        hold_cache = False

        # A late sample mask cannot overwrite an upload or painting on it.
        hold_mask = True
        choose_sample()
        wait_for_routes(slow_mask, 1)
        page.locator("#upload").set_input_files({"name": "test-upload.png", "mimeType": "image/png", "buffer": uploaded})
        page.wait_for_function("() => document.querySelector('#image-label').textContent === 'test-upload.png'")
        assert overlay(SANTA) == 0
        draw(SANTA)
        slow_mask[0].fulfill(content_type="image/png", body=mask)
        page.wait_for_timeout(100)
        assert page.locator("#image-label").text_content() == "test-upload.png"
        expect_post(uploaded, [(BLOWER, 0), (SANTA, 255)])

        video_tab.click()
        assert video_tab.get_attribute("aria-selected") == "true"
        assert page.locator("#video").is_visible() and not page.locator("#image-demo").is_visible()
        page.locator("#proof-play").click()
        page.wait_for_function("() => document.querySelector('#proof-play').textContent === '暂停'")
        video_tab.press("ArrowLeft")
        assert image_tab.get_attribute("aria-selected") == "true"
        assert page.locator("#image-label").text_content() == "test-upload.png"
        video_tab.click()
        assert page.locator("#proof-play").text_content() != "暂停"
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors, errors
        print(f"Verified image mask and Image / Video tabs at {width}px ({'touch' if width < 600 else 'mouse'})")
    finally:
        page.close()

