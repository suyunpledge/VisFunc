"""Paired native page-load events and OCR observations. Offline fixtures only."""

from __future__ import annotations

import argparse
import asyncio
import html
import json

from browser_handoff import ScreenTextReader, check_pixels, decode
from playwright.async_api import async_playwright

CASES = (
    ("ordinary", "account", "Account overview"),
    ("ordinary", "saved", "Saved items"),
    ("ordinary", "mail", "Verify your email"),
    ("ordinary", "settings", "账户设置"),
    ("ordinary", "help", "如何解决人机验证问题"),
    ("ordinary", "privacy", "This site is protected by reCAPTCHA."),
    ("prompt", "human", "Verify you are human"),
    ("prompt", "robot", "I'm not a robot"),
    ("prompt", "zh-human", "请完成人机验证"),
    ("quoted", "en-example", "“I'm not a robot”"),
    ("quoted", "zh-example", "“我不是机器人”"),
    ("blank", "empty", ""),
)


async def frames(browser, text):
    """Hold the parser after the empty body. Capture each side of the load event."""
    page = await browser.new_page(viewport={"width": 720, "height": 320}, offline=True)
    pending, release, loaded = [asyncio.Event() for _ in range(3)]
    page.on("load", lambda _: loaded.set())
    markup = (
        "<meta charset=utf-8><body><div style='height:24px'></div>"
        "<script src='/hold.js'></script><p style='font:22px Arial,Microsoft YaHei'>"
        + html.escape(text)
        + "</p>"
    )

    async def local(route):
        if route.request.url == "https://fixture.test/hold.js":
            pending.set()
            await release.wait()
            await route.fulfill(content_type="application/javascript", body="/* loaded */")
        elif route.request.url == "https://fixture.test/":
            await route.fulfill(content_type="text/html", body=markup)
        else:
            await route.abort()

    await page.route("**/*", local)
    try:
        await page.goto("https://fixture.test/", wait_until="commit")
        await asyncio.wait_for(pending.wait(), timeout=6)
        early = await page.screenshot(timeout=4000)
        assert not loaded.is_set() and decode(early).min() == 255
        release.set()
        await asyncio.wait_for(loaded.wait(), timeout=6)
        late = await page.screenshot(timeout=4000)
        return early, late
    finally:
        release.set()
        await page.close()


async def run(executable):
    reader = ScreenTextReader()
    samples = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, executable_path=executable)
        try:
            for group, name, text in CASES:
                early, late = await frames(browser, text)
                samples.append(
                    {
                        "group": group,
                        "case": name,
                        "before": check_pixels(reader, early),
                        "after": check_pixels(reader, late),
                    }
                )
            return {"chromium": browser.version, "samples": samples}
        finally:
            await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable")
    print(json.dumps(asyncio.run(run(parser.parse_args().executable))))
