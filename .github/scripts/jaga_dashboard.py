#!/usr/bin/env python3
"""Jaga dashboard Streamlit Community Cloud tetap aktif.

Cara kerja:
1. Membuka APP_URL memakai Chromium headless (Playwright). Ini membuat sesi
   browser nyata, bukan sekadar request HTTP biasa.
2. Jika halaman tidur Streamlit muncul, tombol bangunkan akan diklik otomatis.
3. Menunggu sampai aplikasi selesai dimuat (elemen dashboard terlihat), lalu
   keluar dengan kode 0. Jika gagal setelah beberapa percobaan, keluar dengan
   kode 1 agar GitHub Actions menandai run gagal.

Variabel lingkungan:
- APP_URL: URL dashboard Streamlit (default: https://temuproperti.streamlit.app/)
- PLAYWRIGHT_CHANNEL: opsional, misalnya "msedge" untuk uji lokal di Windows.
"""
from __future__ import annotations

import os
import re
import sys
import time
from urllib.parse import urlparse

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

DEFAULT_URL = "https://temuproperti.streamlit.app/"
WAKE_TEXT = re.compile(r"(get this app back up|wake\s+(it\s+)?up)", re.I)
SLEEP_MARKERS = (
    "this app has gone to sleep",
    "zzzz",
    "would you like to wake it back up",
    "get this app back up",
)
APP_READY_SELECTORS = (
    ".hero",
    ".compact-hero",
    ".brand-name",
    ".results-head",
)


def get_url() -> str:
    raw = (os.environ.get("APP_URL") or DEFAULT_URL).strip()
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        print(f"[jaga-dashboard] APP_URL tidak valid: {raw!r}", file=sys.stderr)
        raise SystemExit(2)
    return raw


def page_state(page) -> str:
    """Kembalikan 'ready', 'sleeping', atau 'loading'.

    Streamlit Community Cloud dapat membungkus aplikasi dalam iframe
    (misalnya ``https://<app>.streamlit.app/~/+/``), sehingga seluruh frame
    perlu diperiksa, bukan hanya dokumen utama.
    """
    for frame in page.frames:
        try:
            body = frame.locator("body").inner_text(timeout=5_000).lower()
        except PlaywrightError:
            body = ""
        if any(marker in body for marker in SLEEP_MARKERS):
            return "sleeping"

    for frame in page.frames:
        for selector in APP_READY_SELECTORS:
            try:
                loc = frame.locator(selector).first
                if loc.count() > 0 and loc.is_visible():
                    return "ready"
            except PlaywrightError:
                continue
    return "loading"


def wait_for_state(page, timeout_seconds: int) -> str:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        state = page_state(page)
        if state in ("ready", "sleeping"):
            return state
        page.wait_for_timeout(2_000)
    return "timeout"


def click_wake(page) -> bool:
    for frame in page.frames:
        candidates = (
            frame.get_by_role("button", name=WAKE_TEXT),
            frame.get_by_role("link", name=WAKE_TEXT),
            frame.locator("button, a, [role='button']").filter(has_text=WAKE_TEXT),
        )
        for locator in candidates:
            try:
                count = locator.count()
            except PlaywrightError:
                continue
            for index in range(min(count, 3)):
                element = locator.nth(index)
                try:
                    if not element.is_visible():
                        continue
                    print("  Tombol bangunkan ditemukan; mengklik...", flush=True)
                    element.click(timeout=15_000)
                    return True
                except PlaywrightError:
                    continue
    return False


def wait_after_wake(page, timeout_seconds: int = 180) -> str:
    """Tunggu aplikasi bangun; klik ulang bila halaman tidur masih bertahan."""
    deadline = time.monotonic() + timeout_seconds
    last_click = time.monotonic()
    while time.monotonic() < deadline:
        state = page_state(page)
        if state == "ready":
            return "ready"
        if state == "sleeping" and (time.monotonic() - last_click) > 30:
            print("  Halaman tidur masih tampil; mencoba klik bangunkan lagi...", flush=True)
            if click_wake(page):
                last_click = time.monotonic()
        page.wait_for_timeout(2_000)
    return "timeout"


def main() -> int:
    url = get_url()
    print(f"[jaga-dashboard] Target: {url}", flush=True)

    launch_kwargs: dict = {"headless": True, "args": ["--no-sandbox"]}
    channel = (os.environ.get("PLAYWRIGHT_CHANNEL") or "").strip()
    if channel:
        launch_kwargs["channel"] = channel

    ok = False
    with sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        context = browser.new_context(
            viewport={"width": 1280, "height": 900},
            locale="id-ID",
        )
        page = context.new_page()

        try:
            for attempt in range(1, 4):
                print(f"[percobaan {attempt}/3] Membuka halaman...", flush=True)
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=120_000)
                except PlaywrightTimeoutError:
                    print("  goto melewati batas waktu; halaman tetap diperiksa.", flush=True)
                except PlaywrightError as exc:
                    print(f"  Gagal membuka halaman: {exc}", flush=True)
                    if attempt < 3:
                        page.wait_for_timeout(15_000)
                    continue

                state = wait_for_state(page, timeout_seconds=90)
                if state == "sleeping":
                    print("  Dashboard sedang tidur (Streamlit sleep page).", flush=True)
                    if click_wake(page):
                        page.wait_for_timeout(8_000)
                        state = wait_after_wake(page, timeout_seconds=180)
                    else:
                        print("  Tombol bangunkan tidak ditemukan.", flush=True)

                if state == "ready":
                    try:
                        title = page.title()
                    except PlaywrightError:
                        title = ""
                    stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
                    print(f"[OK] Dashboard aktif pada {stamp}. Title: {title!r}", flush=True)
                    ok = True
                    break

                print(f"  Status halaman: {state}. Mencoba memuat ulang...", flush=True)
                if attempt < 3:
                    page.wait_for_timeout(10_000)

        finally:
            if not ok:
                try:
                    print(f"  URL terakhir: {page.url}", flush=True)
                    snippets = []
                    for frame in page.frames:
                        try:
                            text = frame.locator("body").inner_text(timeout=2_000)
                            if text.strip():
                                snippets.append(" ".join(text.split())[:200])
                        except PlaywrightError:
                            continue
                    print("  Cuplikan halaman:", " | ".join(snippets)[:400], flush=True)
                except PlaywrightError:
                    pass
            context.close()
            browser.close()

    if not ok:
        print(
            "[GAGAL] Dashboard tidak dapat dibuka/dibangunkan. Pastikan URL deployment benar; "
            "atur Repository Variable STREAMLIT_APP_URL bila URL bukan default.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
