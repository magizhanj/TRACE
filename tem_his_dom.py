"""
tem_his_dom.py — Standalone WebSocket test harness for the TRACE browser extension.

Mimics the Friday backend's /ws/browser endpoint on port 8000.
Lets you exercise every browser action directly from the terminal and
inspect raw responses — no agent, no LLM involved.

Usage:
    1. Stop the main Friday backend (frees port 8000).
    2. source virtual/bin/activate && python tem_his_dom.py
    3. Open Chrome with the TRACE extension loaded.
    4. The extension auto-connects. Use the menu to run actions.

Key structural facts confirmed by testing:
    ✅  Direct Chrome API actions (get_active_tab, get_tabs, navigate, cookies, history)
        — work on ANY tab including chrome:// pages.
    ❌  Content-script actions (get_dom, get_meta, get_selection)
        — ONLY work on http:// / https:// pages. chrome:// pages block injection.
    ✅  Browser history (get_history, get_history_visits)
        — use chrome.history API in the service worker, no content script needed.
"""

import asyncio
import json
import os
import signal
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

# Make the local backend importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from backend.routes.scrape import _html_to_text, _html_to_markdown, _extract_title
    HAS_SCRAPE_HELPERS = True
except ImportError:
    HAS_SCRAPE_HELPERS = False

# ── Shared state ──────────────────────────────────────────────────────────────

connected_ws: WebSocket | None = None
pending_requests: dict[str, asyncio.Future] = {}
_stop = asyncio.Event()   # set by SIGINT to unblock the disconnected-wait loop


# ── Helpers ───────────────────────────────────────────────────────────────────

def _ms_to_human(ms: float | None) -> str:
    """Convert a Chrome timestamp (ms since epoch) to a readable string."""
    if ms is None:
        return "—"
    return datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M:%S")


def _is_chrome_internal(url: str | None) -> bool:
    return bool(url and (url.startswith("chrome://") or url.startswith("chrome-extension://")))


async def send_command(action: str, params: dict | None = None, timeout: float = 10.0):
    global connected_ws
    if connected_ws is None:
        print("❌  Extension is not connected.")
        return None

    req_id = str(uuid.uuid4())
    loop = asyncio.get_running_loop()
    future: asyncio.Future = loop.create_future()
    pending_requests[req_id] = future

    try:
        await connected_ws.send_json({"id": req_id, "action": action, "params": params or {}})
        print(f"   → Sent '{action}'  (id: {req_id[:8]}…)")
        return await asyncio.wait_for(future, timeout=timeout)
    except asyncio.TimeoutError:
        print(f"❌  '{action}' timed out after {timeout}s.")
        return {"error": "Timeout"}
    except Exception as exc:
        print(f"❌  Error during '{action}': {exc}")
        return {"error": str(exc)}
    finally:
        pending_requests.pop(req_id, None)


def _show(label: str, data) -> None:
    print(f"\n── {label} ──")
    print(json.dumps(data, indent=2, default=str))


async def _get_active_url() -> str | None:
    """Quick helper: fetch current tab URL to give context-aware error messages."""
    res = await send_command("get_active_tab", timeout=3.0)
    if res and "result" in res:
        return res["result"].get("url")
    return None


# ── Menu actions ──────────────────────────────────────────────────────────────

async def do_get_dom():
    url = await _get_active_url()
    if _is_chrome_internal(url):
        print(f"\n⚠️  Active tab is '{url}'")
        print("   Content scripts cannot be injected into chrome:// or chrome-extension:// pages.")
        print("   Navigate to an https:// page first, then try again.")
        print("   Tip: Use option 13 to read browsing history without needing DOM access.")
        return

    res = await send_command("get_dom", timeout=15.0)
    if res and "result" in res:
        dom = res["result"]
        if isinstance(dom, dict):
            dom = dom.get("html", str(dom))
        print(f"\n── DOM of active tab ──")
        print(f"   Size: {len(dom):,} characters")
        print(f"   Preview (first 600 chars):\n")
        print(dom[:600])
        print("\n   … [truncated] …")
    else:
        _show("Response", res)


async def do_get_meta():
    url = await _get_active_url()
    if _is_chrome_internal(url):
        print(f"\n⚠️  Active tab is '{url}' — content script unavailable on this page.")
        return
    _show("Page Metadata", await send_command("get_meta"))


async def do_get_selection():
    url = await _get_active_url()
    if _is_chrome_internal(url):
        print(f"\n⚠️  Active tab is '{url}' — content script unavailable on this page.")
        return
    _show("Text Selection", await send_command("get_selection"))


async def do_history():
    q = await asyncio.to_thread(input, "   Search keyword (blank = all): ")
    days_str = await asyncio.to_thread(input, "   Days back [7]: ")
    max_str  = await asyncio.to_thread(input, "   Max results [50]: ")

    days = int(days_str.strip()) if days_str.strip().isdigit() else 7
    maxr = int(max_str.strip())  if max_str.strip().isdigit()  else 50

    res = await send_command(
        "get_history",
        {"query": q.strip(), "maxResults": maxr, "startTime_days": days},
        timeout=10.0,
    )

    if not res or "result" not in res:
        _show("Response", res)
        return

    items = res["result"]
    if not isinstance(items, list):
        _show("Response", res)
        return

    print(f"\n── Browser History  ({len(items)} items, last {days} days) ──\n")
    print(f"  {'#':>3}  {'Visits':>6}  {'Last Visited':<20}  Title / URL")
    print(f"  {'─'*3}  {'─'*6}  {'─'*20}  {'─'*50}")
    for i, h in enumerate(items, 1):
        ts   = _ms_to_human(h.get("lastVisitTime"))
        cnt  = h.get("visitCount", "?")
        title = (h.get("title") or "(no title)")[:55]
        url   = (h.get("url") or "")[:80]
        print(f"  {i:>3}  {cnt:>6}  {ts:<20}  {title}")
        print(f"  {'':>3}  {'':>6}  {'':>20}  {url}")
    print()


async def do_history_visits():
    url = await asyncio.to_thread(input, "   Full URL to inspect: ")
    url = url.strip()
    if not url:
        print("❌  No URL entered.")
        return

    res = await send_command("get_history_visits", {"url": url}, timeout=10.0)
    if not res or "result" not in res:
        _show("Response", res)
        return

    visits = res["result"]
    if not isinstance(visits, list):
        _show("Response", res)
        return

    print(f"\n── Visit log for: {url}  ({len(visits)} visits) ──\n")
    print(f"  {'#':>4}  {'Visit Time':<22}  {'Transition':<14}  Visit ID")
    print(f"  {'─'*4}  {'─'*22}  {'─'*14}  {'─'*12}")
    for i, v in enumerate(visits, 1):
        ts = _ms_to_human(v.get("visitTime"))
        tr = v.get("transition", "?")
        vid = v.get("visitId", "?")
        print(f"  {i:>4}  {ts:<22}  {tr:<14}  {vid}")
    print()


async def do_scrape_and_format():
    if not HAS_SCRAPE_HELPERS:
        print("❌  scrape.py helpers not available (check import path).")
        return

    url = await _get_active_url()
    if _is_chrome_internal(url):
        print(f"\n⚠️  Active tab is '{url}' — need an https:// page to fetch DOM.")
        return

    print("   Fetching DOM of active tab…")
    res = await send_command("get_dom", timeout=15.0)
    if not res or "result" not in res or not isinstance(res["result"], str):
        print("❌  Failed to fetch DOM.")
        return

    html = res["result"]
    title   = _extract_title(html)
    text_c  = _html_to_text(html)
    md_c    = _html_to_markdown(html)

    print(f"\n── Extracted Title: {title or '(none)'} ──")
    print(f"\n── Plain Text (total {len(text_c):,} chars) — preview ──\n{text_c[:500]}\n…")
    print(f"\n── Markdown (total {len(md_c):,} chars) — preview ──\n{md_c[:500]}\n…")


# ── Console menu loop ─────────────────────────────────────────────────────────

async def console_menu():
    await asyncio.sleep(1.5)   # let uvicorn print its startup banner first

    print()
    print("═" * 70)
    print("  TRACE Browser WebSocket Test Harness  (tem_his_dom.py)")
    print("═" * 70)
    print("  Starts a /ws/browser server on port 8000 that the TRACE Chrome")
    print("  extension connects to.  Use the menu to send commands and inspect")
    print("  raw responses — no agent / no LLM involved.")
    print()
    print("  Prerequisites:")
    print("    • Main Friday backend must be STOPPED (to free port 8000).")
    print("    • TRACE Chrome extension must be loaded and enabled in Chrome.")
    print("═" * 70)

    while not _stop.is_set():
        # ── Wait for connection ──────────────────────────────────────────────
        if connected_ws is None:
            print("\n  [Waiting for extension to connect…]  (Ctrl-C to quit)")
            try:
                await asyncio.wait_for(_stop.wait(), timeout=4.0)
            except asyncio.TimeoutError:
                pass
            continue

        # ── Main menu ────────────────────────────────────────────────────────
        print()
        print("  ┌───────────────────────────────────────────────────────────────┐")
        print("  │  Browser Action Menu                                          │")
        print("  ├────────────────────────────────┬──────────────────────────────┤")
        print("  │  STATE / READ (Chrome API)     │  CONTENT SCRIPT (https only) │")
        print("  │  1. Get active tab             │  4. Get page DOM             │")
        print("  │  2. Get page title             │  5. Get highlighted text     │")
        print("  │  3. List all open tabs         │  6. Get page metadata        │")
        print("  ├────────────────────────────────┤                              │")
        print("  │  HISTORY & DATA                │  WRITE / NAVIGATE            │")
        print("  │  11. Get cookies               │  8.  Navigate active tab     │")
        print("  │  13. Get browsing history      │  9.  Open new tab            │")
        print("  │  14. Visit log for a URL       │  10. Close tab by ID         │")
        print("  │  15. Search downloads          │  18. Open settings           │")
        print("  │  16. Search bookmarks          │  19. Print page (Ctrl+P)     │")
        print("  │  17. Bookmark current page     │                              │")
        print("  ├────────────────────────────────┤  ADVANCED                    │")
        print("  │  SCRAPE                        │  12. Scrape & format DOM     │")
        print("  │  7.  Scrape URL in BG tab      │                              │")
        print("  └────────────────────────────────┴──────────────────────────────┘")
        print("   0. Exit")

        choice = (await asyncio.to_thread(input, "\n  Choice: ")).strip()

        if choice == "0":
            _stop.set()
            break

        elif choice == "1":
            _show("Active Tab", await send_command("get_active_tab"))

        elif choice == "2":
            _show("Page Title", await send_command("get_page_title"))

        elif choice == "3":
            res = await send_command("get_tabs")
            if res and "result" in res:
                tabs = res["result"]
                print(f"\n── Open Tabs ({len(tabs)}) ──")
                for t in tabs:
                    active = " ◀" if t.get("active") else "  "
                    print(f"  [{t['id']}]{active}  {(t.get('title') or '')[:50]}")
                    print(f"         {t.get('url', '')[:80]}")
            else:
                _show("Tabs", res)

        elif choice == "4":
            await do_get_dom()

        elif choice == "5":
            await do_get_selection()

        elif choice == "6":
            await do_get_meta()

        elif choice == "7":
            url = (await asyncio.to_thread(input, "   URL to scrape: ")).strip()
            if not url:
                continue
            res = await send_command("scrape_url", {"url": url}, timeout=35.0)
            if res and "result" in res:
                html = res["result"]
                if isinstance(html, dict):
                    html = html.get("html") or html.get("outerHTML") or str(html)
                print(f"\n── Scraped HTML  ({len(html):,} chars) ──\n{html[:600]}\n…")
            else:
                _show("Response", res)

        elif choice == "8":
            url = (await asyncio.to_thread(input, "   URL to navigate to: ")).strip()
            if url:
                _show("Navigate", await send_command("navigate", {"url": url}))

        elif choice == "9":
            url = (await asyncio.to_thread(input, "   URL to open: ")).strip()
            if not url:
                continue
            foc = (await asyncio.to_thread(input, "   Focus new tab? [Y/n]: ")).strip().lower()
            active = foc != "n"
            _show("Open Tab", await send_command("open_tab", {"url": url, "active": active}))

        elif choice == "10":
            tid_str = (await asyncio.to_thread(input, "   Tab ID to close: ")).strip()
            if tid_str.isdigit():
                _show("Close Tab", await send_command("close_tab", {"tab_id": int(tid_str)}))
            else:
                print("❌  Tab ID must be an integer.")

        elif choice == "11":
            domain = (await asyncio.to_thread(input, "   Domain filter (blank = all): ")).strip()
            params = {"domain": domain} if domain else {}
            _show("Cookies", await send_command("get_cookies", params))

        elif choice == "12":
            await do_scrape_and_format()

        elif choice == "13":
            await do_history()

        elif choice == "14":
            await do_history_visits()

        elif choice == "15":
            query = (await asyncio.to_thread(input, "   Search downloads (blank = all): ")).strip()
            params = {"query": query} if query else {}
            _show("Downloads", await send_command("get_downloads", params))

        elif choice == "16":
            query = (await asyncio.to_thread(input, "   Search bookmarks (blank = full tree): ")).strip()
            params = {"query": query} if query else {}
            _show("Bookmarks", await send_command("get_bookmarks", params))

        elif choice == "17":
            url = await _get_active_url()
            if not url:
                print("❌  Could not get active tab URL.")
                continue
            title = (await asyncio.to_thread(input, f"   Title for bookmark '{url}': ")).strip()
            _show("Create Bookmark", await send_command("create_bookmark", {"url": url, "title": title}))

        elif choice == "18":
            page = (await asyncio.to_thread(input, "   Settings page (e.g. privacy, downloads, blank for main): ")).strip()
            params = {"page": page} if page else {}
            _show("Open Settings", await send_command("open_settings", params))

        elif choice == "19":
            _show("Print Page", await send_command("print_page"))

        else:
            print("  ❌  Unknown option.")

    print("\n  Goodbye!\n")
    os._exit(0)


# ── FastAPI / WebSocket server ────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Install SIGINT handler so Ctrl-C sets _stop and exits cleanly
    def _on_sigint(*_):
        _stop.set()
        os._exit(0)

    signal.signal(signal.SIGINT, _on_sigint)

    menu_task = asyncio.create_task(console_menu())
    yield
    menu_task.cancel()
    try:
        await menu_task
    except asyncio.CancelledError:
        pass


app = FastAPI(title="TRACE Browser Test Harness", lifespan=lifespan)

EXTENSION_SECRET = "change-me-in-production"


@app.websocket("/ws/browser")
async def ws_endpoint(websocket: WebSocket, secret: str = ""):
    global connected_ws

    if secret != EXTENSION_SECRET:
        print(f"\n  [WS] Rejected — wrong secret: {secret!r}")
        await websocket.close(code=4001)
        return

    await websocket.accept()
    connected_ws = websocket
    print(f"\n  🔌  Extension connected  ({websocket.client})")

    try:
        while True:
            data = await websocket.receive_json()
            req_id = data.get("id", "")
            if req_id in pending_requests:
                fut = pending_requests[req_id]
                if not fut.done():
                    fut.set_result(data)
            else:
                print(f"\n  [Unsolicited WS message] {data}")
    except WebSocketDisconnect:
        print("\n  🔌  Extension disconnected.")
    except Exception as exc:
        print(f"\n  ❌  WS error: {exc}")
    finally:
        connected_ws = None
        for fut in pending_requests.values():
            if not fut.done():
                fut.set_exception(RuntimeError("WebSocket disconnected"))
        pending_requests.clear()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting TRACE test harness on ws://127.0.0.1:8000 …")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
