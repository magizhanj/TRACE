/**
 * service-worker.js — Friday's heartbeat.
 *
 * Responsibilities:
 *   1. Forward navigation events to the backend (/activity)
 *   2. Run the proactive check loop via chrome.alarms (/notify/pending)
 *   3. Route messages from content scripts and the side panel
 *   4. Manage the badge counter for pending items
 *
 * Everything here is offline-capable: the fetch calls fail gracefully
 * if the local server isn't running.
 */

import { post, get } from "../utils/api.js";

const ALARM_NAME = "friday-check";
const CHECK_INTERVAL_MINUTES = 10;

// ── Browser channel config ────────────────────────────────────────────────────

const WS_URL_BASE = "ws://127.0.0.1:8000/ws/browser";
// The secret must match EXTENSION_SECRET in the server's .env.
// In production, store this in chrome.storage.local after user setup.
const EXTENSION_SECRET = "change-me-in-production";

let ws = null;
let reconnectDelay = 1000; // ms — doubles on each failure, capped at 30s
let wsConnected = false;

// ── Startup ───────────────────────────────────────────────────────────────────

chrome.runtime.onInstalled.addListener(async () => {
  console.log("[Friday] Extension installed / updated.");

  await chrome.alarms.create(ALARM_NAME, {
    delayInMinutes: 1,
    periodInMinutes: CHECK_INTERVAL_MINUTES,
  });

  chrome.sidePanel.setOptions({ enabled: true });
  connectBrowserChannel();
});

// Reconnect when Chrome starts (service worker was killed on browser close)
chrome.runtime.onStartup.addListener(() => {
  console.log("[Friday] Browser started — reconnecting channel.");
  connectBrowserChannel();
});

// ── Navigation observation ────────────────────────────────────────────────────

chrome.webNavigation.onCompleted.addListener(
  async (details) => {
    // Only track top-level frames, ignore extension pages
    if (details.frameId !== 0) return;
    if (details.url.startsWith("chrome")) return;
    if (details.url.startsWith("chrome-extension")) return;

    try {
      await post("/activity", {
        type: "navigation",
        url: details.url,
        timestamp: Date.now(),
      });
    } catch (err) {
      // Backend not running — log quietly, don't crash
      console.debug("[Friday] Backend unreachable, activity not logged.", err.message);
    }
  },
  { url: [{ schemes: ["http", "https"] }] }
);

// Track tab activation (helps working memory know what user is looking at)
chrome.tabs.onActivated.addListener(async (activeInfo) => {
  try {
    const tab = await chrome.tabs.get(activeInfo.tabId);
    if (!tab.url || tab.url.startsWith("chrome")) return;

    await post("/activity", {
      type: "tab_switch",
      url: tab.url,
      timestamp: Date.now(),
    });
  } catch (_) {}
});

// ── Proactive alarm loop ──────────────────────────────────────────────────────

chrome.alarms.onAlarm.addListener(async (alarm) => {
  if (alarm.name !== ALARM_NAME) return;

  // Service worker just woke up for an alarm — reconnect if the socket died
  // while the worker was suspended (setTimeout reconnect loop doesn't survive
  // suspension, so we must re-trigger here).
  connectBrowserChannel();

  try {
    const data = await get("/notify/pending");
    const items = data?.items ?? [];

    // Update badge
    const count = items.length;
    await chrome.action.setBadgeText({ text: count > 0 ? String(count) : "" });
    await chrome.action.setBadgeBackgroundColor({ color: "#7C3AED" });

    // Fire Chrome notifications for high-urgency items
    for (const item of items.filter((i) => i.urgency === "high")) {
      chrome.notifications.create(`friday-${item.task_id}-${Date.now()}`, {
        type: "basic",
        iconUrl: "../icons/icon48.png",
        title: "Friday",
        message: item.message,
        priority: 1,
      });
    }

    // Relay all items to the side panel
    chrome.runtime.sendMessage({ type: "PENDING_ITEMS", items }).catch(() => {});
  } catch (err) {
    console.debug("[Friday] Check loop failed:", err.message);
  }
});

// ── Message routing ───────────────────────────────────────────────────────────

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  // Service worker woke up to handle a message — ensure the WS channel is up.
  connectBrowserChannel();

  handleMessage(message, sender).then(sendResponse).catch((err) => {
    sendResponse({ error: err.message });
  });
  return true; // keep channel open for async
});

async function handleMessage(message, sender) {
  switch (message.type) {
    case "CREATE_TASK": {
      return await post("/tasks", message.payload);
    }

    case "GET_TASKS": {
      return await get(`/tasks?status=${message.status ?? "pending"}`);
    }

    case "UPDATE_TASK": {
      const { task_id, ...body } = message.payload;
      return await post(`/tasks/${task_id}`, body, "PATCH");
    }

    case "MARK_DONE": {
      return await post(`/tasks/${message.task_id}/done`, {});
    }

    case "SNOOZE_TASK": {
      return await post(`/tasks/${message.task_id}/snooze`, {});
    }

    case "GET_CONTEXT": {
      return await get("/context");
    }

    case "CONTENT_EVENT": {
      // Forwarded from content script
      return await post("/activity", message.payload);
    }

    default:
      return { error: `Unknown message type: ${message.type}` };
  }
}

// ── Browser channel (WebSocket) ───────────────────────────────────────────────

/**
 * Open a persistent WebSocket to the Friday backend.
 * The server can then request browser data on behalf of the agent.
 */
function connectBrowserChannel() {
  // Guard: don't open a second socket while one is already connecting or live.
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
    return;
  }

  const url = `${WS_URL_BASE}?secret=${encodeURIComponent(EXTENSION_SECRET)}`;
  ws = new WebSocket(url);

  ws.onopen = () => {
    wsConnected = true;
    reconnectDelay = 1000;
    console.log("[Friday] Browser channel connected.");
    // Notify popup/sidepanel if they're open
    chrome.runtime.sendMessage({ type: "WS_STATUS", connected: true }).catch(() => {});
  };

  ws.onmessage = async (event) => {
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch {
      console.warn("[Friday] Received non-JSON WS message.");
      return;
    }

    // Keepalive ping from server
    if (msg.type === "ping") {
      ws.send(JSON.stringify({ type: "pong" }));
      return;
    }

    const { id, action, params = {} } = msg;
    try {
      const result = await dispatchBrowserAction(action, params);
      ws.send(JSON.stringify({ id, result }));
    } catch (err) {
      ws.send(JSON.stringify({ id, error: err.message }));
    }
  };

  ws.onclose = () => {
    wsConnected = false;
    // Use debug level — a closed socket during reconnect is not an error.
    console.debug(`[Friday] Browser channel closed. Retrying in ${reconnectDelay}ms…`);
    chrome.runtime.sendMessage({ type: "WS_STATUS", connected: false }).catch(() => {});
    setTimeout(() => {
      reconnectDelay = Math.min(reconnectDelay * 2, 30_000);
      connectBrowserChannel();
    }, reconnectDelay);
  };

  // ERR_CONNECTION_REFUSED is expected while the backend isn't running.
  // Log at debug level so it doesn't appear in the Extensions error panel.
  ws.onerror = () => {
    console.debug("[Friday] Browser channel: backend unreachable, will retry.");
    // onclose fires immediately after onerror — reconnect is handled there.
  };
}

// NOTE: connectBrowserChannel() is intentionally NOT called at module scope.
// It is called from onInstalled, onStartup, the alarm handler, and the message
// listener — all reliable wake-up points that survive service worker suspension.
// The guard inside connectBrowserChannel() prevents opening duplicate sockets.

/**
 * Dispatch an action from the server to the appropriate Chrome API
 * or content script handler.
 */
async function dispatchBrowserAction(action, params) {
  switch (action) {
    // ── State tools — instant Chrome API reads ──
    case "get_active_tab": {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      return tab ? { id: tab.id, url: tab.url, title: tab.title } : null;
    }
    case "get_page_title": {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      return { title: tab?.title ?? null };
    }

    // ── Read tools ──
    case "get_tabs": {
      const tabs = await chrome.tabs.query({});
      return tabs.map((t) => ({ id: t.id, url: t.url, title: t.title, active: t.active }));
    }
    case "get_cookies": {
      const cookies = await chrome.cookies.getAll({ domain: params.domain ?? undefined });
      return cookies.map((c) => ({ name: c.name, value: c.value, domain: c.domain, path: c.path }));
    }
    case "get_dom":       return sendToBridge("GET_DOM",      params);
    case "get_selection": return sendToBridge("GET_SELECTION", params);
    case "get_meta":      return sendToBridge("GET_META",      params);

    // ── Write tools ──
    case "navigate": {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      await chrome.tabs.update(tab.id, { url: _sanitizeUrl(params.url) });
      return { ok: true, tab_id: tab.id };
    }
    case "open_tab": {
      const tab = await chrome.tabs.create({ url: _sanitizeUrl(params.url), active: params.active ?? true });
      return { ok: true, tab_id: tab.id };
    }
    case "close_tab": {
      await chrome.tabs.remove(params.tab_id);
      return { ok: true };
    }
    case "click":      return sendToBridge("CLICK",      params);
    case "fill_input": return sendToBridge("FILL_INPUT", params);
    case "scrape_url": {
      // Open a new tab, wait for it to load, grab the DOM, then close it
      const tab = await chrome.tabs.create({ url: params.url, active: false });
      await waitForTabLoad(tab.id);
      const result = await chrome.tabs.sendMessage(tab.id, { type: "GET_DOM", payload: {} });
      await chrome.tabs.remove(tab.id);
      return result;
    }

    // ── History tools — use chrome.history API (no content script needed) ──
    case "get_history": {
      // chrome.history.search returns items visited in the last N days.
      // params: { query?: string, maxResults?: int, startTime_days?: int }
      const daysBack = params.startTime_days ?? 7;
      const startTime = Date.now() - daysBack * 24 * 60 * 60 * 1000;
      const items = await chrome.history.search({
        text: params.query ?? "",          // "" means all history
        maxResults: params.maxResults ?? 50,
        startTime,
      });
      return items.map((h) => ({
        id:            h.id,
        url:           h.url,
        title:         h.title,
        lastVisitTime: h.lastVisitTime,
        visitCount:    h.visitCount,
        typedCount:    h.typedCount,
      }));
    }
    case "get_history_visits": {
      // chrome.history.getVisits returns every individual visit for one URL.
      // params: { url: string }
      const visits = await chrome.history.getVisits({ url: params.url });
      return visits.map((v) => ({
        visitId:          v.visitId,
        visitTime:        v.visitTime,
        referringVisitId: v.referringVisitId,
        transition:       v.transition,
      }));
    }

    // ── Downloads tools — chrome.downloads API ────────────────────────────────
    case "get_downloads": {
      // Search download history.
      // params: { query?: string, state?: "in_progress"|"interrupted"|"complete",
      //           limit?: int, orderBy?: string[] }
      const query = {};
      if (params.query)   query.query    = [params.query];
      if (params.state)   query.state    = params.state;
      if (params.limit)   query.limit    = params.limit;
      if (params.order_by) query.orderBy = params.order_by;  // e.g. ["-startTime"]
      const items = await chrome.downloads.search(query);
      return items.map((d) => ({
        id:           d.id,
        filename:     d.filename,
        url:          d.url,
        finalUrl:     d.finalUrl,
        state:        d.state,
        paused:       d.paused,
        error:        d.error ?? null,
        bytesReceived: d.bytesReceived,
        totalBytes:   d.totalBytes,
        fileSize:     d.fileSize,
        startTime:    d.startTime,
        endTime:      d.endTime ?? null,
        exists:       d.exists,
        danger:       d.danger,
        mime:         d.mime,
      }));
    }
    case "cancel_download": {
      // params: { id: int }
      await chrome.downloads.cancel(params.id);
      return { ok: true, id: params.id };
    }
    case "erase_download": {
      // Remove a download from history (does NOT delete the file).
      // params: { id: int }
      const erased = await chrome.downloads.erase({ id: params.id });
      return { ok: true, erased };
    }
    case "open_download": {
      // Open the downloaded file with its default app.
      // params: { id: int }
      await chrome.downloads.open(params.id);
      return { ok: true, id: params.id };
    }
    case "show_download": {
      // Reveal the downloaded file in the OS file manager.
      // params: { id: int }
      await chrome.downloads.show(params.id);
      return { ok: true, id: params.id };
    }

    // ── Bookmarks tools — chrome.bookmarks API ────────────────────────────────
    case "get_bookmarks": {
      // Search bookmarks by keyword; returns flat list of matches.
      // params: { query?: string }   (empty = all bookmarks via getTree)
      if (params.query) {
        const results = await chrome.bookmarks.search(params.query);
        return results.map((b) => ({
          id: b.id, parentId: b.parentId, title: b.title,
          url: b.url ?? null, dateAdded: b.dateAdded,
        }));
      }
      // No query — return the full tree (folders + items).
      const [tree] = await chrome.bookmarks.getTree();
      function flatten(node, depth = 0) {
        const out = [{
          id: node.id, parentId: node.parentId ?? null,
          title: node.title, url: node.url ?? null,
          dateAdded: node.dateAdded ?? null, depth,
          isFolder: !node.url,
        }];
        for (const child of node.children ?? []) {
          out.push(...flatten(child, depth + 1));
        }
        return out;
      }
      return flatten(tree);
    }
    case "create_bookmark": {
      // params: { title: string, url: string, parentId?: string }
      const created = await chrome.bookmarks.create({
        title:    params.title,
        url:      params.url,
        parentId: params.parentId,   // omit → adds to "Other Bookmarks"
      });
      return { ok: true, bookmark: created };
    }
    case "delete_bookmark": {
      // params: { id: string }
      await chrome.bookmarks.remove(params.id);
      return { ok: true, id: params.id };
    }
    case "delete_bookmark_folder": {
      // Removes a folder and all its contents.
      // params: { id: string }
      await chrome.bookmarks.removeTree(params.id);
      return { ok: true, id: params.id };
    }
    case "move_bookmark": {
      // params: { id: string, parentId?: string, index?: int }
      const moved = await chrome.bookmarks.move(params.id, {
        parentId: params.parentId,
        index:    params.index,
      });
      return { ok: true, bookmark: moved };
    }

    // ── Settings navigation — navigate to chrome://settings sub-pages ─────────
    case "open_settings": {
      // params: { page?: string }
      // page can be: "" | "privacy" | "security" | "passwords" | "appearance"
      //              | "languages" | "downloads" | "printing" | "accessibility"
      //              | "reset" | "system"
      const sub = params.page ? `/${params.page}` : "";
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tab) {
        await chrome.tabs.update(tab.id, { url: `chrome://settings${sub}` });
        return { ok: true, navigated_to: `chrome://settings${sub}` };
      }
      return { ok: false, error: "No active tab to navigate." };
    }

    // ── Print — triggers the browser print dialog on the active https:// tab ──
    case "print_page": {
      // Sends window.print() into the active tab via the bridge content script.
      // NOTE: fails on chrome:// pages (no content script injection allowed).
      return sendToBridge("PRINT_PAGE", {});
    }

    default:
      throw new Error(`Unknown action: ${action}`);
  }
}

/**
 * Sanitize a URL before passing to chrome.tabs APIs.
 * Bare domains like "google.com" must become "https://google.com" or
 * chrome will interpret them as relative extension-package paths.
 */
function _sanitizeUrl(url) {
  if (!url) return url;
  if (/^https?:\/\//i.test(url) || /^chrome/i.test(url) || /^file:/i.test(url)) {
    return url;
  }
  return "https://" + url;
}

/** Inject a message into the active tab's bridge.js content script. */
async function sendToBridge(type, payload = {}) {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab) throw new Error("No active tab found.");
  return chrome.tabs.sendMessage(tab.id, { type, payload });
}

/** Promise that resolves when a tab finishes loading. */
function waitForTabLoad(tabId) {
  return new Promise((resolve) => {
    function onUpdated(id, changeInfo) {
      if (id === tabId && changeInfo.status === "complete") {
        chrome.tabs.onUpdated.removeListener(onUpdated);
        resolve();
      }
    }
    chrome.tabs.onUpdated.addListener(onUpdated);
  });
}
