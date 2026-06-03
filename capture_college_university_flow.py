# capture_college_university_flow.py
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from threading import Thread
import json
import os
import re
import time
from playwright.sync_api import sync_playwright

HTML_FILE = Path("/home/user/hello-world/neurix-onboarding-to-dashboard.html")
OUT_DIR = Path("/home/user/hello-world/neurix-college-university-flow-screenshots")

VIEWPORT = {"width": 1440, "height": 1100}
FULL_PAGE = False


def start_server():
    os.chdir(HTML_FILE.parent)
    server = ThreadingHTTPServer(("127.0.0.1", 8766), SimpleHTTPRequestHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.png"):
        old.unlink()

    server = start_server()
    url = f"http://127.0.0.1:8766/{HTML_FILE.name}"

    manifest = []
    step = 0

    def screenshot(page, label, action):
        nonlocal step
        time.sleep(0.8)
        filename = f"{step:02d}_{slug(label)}.png"
        path = OUT_DIR / filename
        page.screenshot(path=str(path), full_page=FULL_PAGE)
        manifest.append({
            "index": step,
            "file": filename,
            "label": label,
            "action": action,
            "url": page.url,
            "viewport": f"{VIEWPORT['width']}x{VIEWPORT['height']}",
            "full_page": FULL_PAGE,
        })
        print(f"  [{step:02d}] {filename}  — {action}")
        step += 1

    def click_button(page, name, label, action, exact=True):
        locator = page.get_by_role("button", name=name, exact=exact)
        count = locator.count()
        if count == 0:
            locator = page.get_by_role("button", name=name, exact=False)
            count = locator.count()
            if count == 0:
                raise RuntimeError(f"No button matching {name!r}")
        locator.first.click()
        screenshot(page, label, action)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1)

        # Step 0 — initial screen
        page.goto(url, wait_until="load")
        screenshot(page, "initial learner choice", "Loaded onboarding start screen")

        # Step 1 — select College & University
        click_button(page, "College", "selected college university",
                     "Clicked College & University", exact=False)

        # Step 2 — continue to level screen
        click_button(page, "Continue", "level screen",
                     "Clicked Continue to academic level selection")

        # Step 3 — select Undergraduate
        click_button(page, "Undergraduate", "selected undergraduate",
                     "Clicked Undergraduate", exact=False)

        # Step 4 — continue to subjects screen
        click_button(page, "Continue", "subjects screen",
                     "Clicked Continue with Undergraduate level")

        # Step 5 — continue with default subjects
        click_button(page, "Continue", "goals screen",
                     "Clicked Continue using default subjects")

        # Step 6 — continue with default goals
        click_button(page, "Continue", "formats screen",
                     "Clicked Continue using default goals")

        # Step 7 — continue with default learning formats
        click_button(page, "Continue", "support screen",
                     "Clicked Continue using default learning formats")

        # Step 8 — continue with default support choices
        click_button(page, "Continue", "recap screen",
                     "Clicked Continue using default support choices")

        # Step 9 — start first session → dashboard
        page.get_by_role("button", name=re.compile("Start your first session", re.IGNORECASE)).click()
        screenshot(page, "dashboard", "Clicked Start your first session")

        browser.close()

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    server.shutdown()

    print(f"\nSaved {len(manifest)} screenshots to:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()
