"""Lightweight built-in Browser Automation tool using Playwright and Accessibility Tree snapshots.

Provides 5 compact commands optimized for small-context and text-only models:
  1. browser_open(url)
  2. browser_snapshot()
  3. browser_click(ref)
  4. browser_type(ref, text, enter=False)
  5. browser_scroll(direction="down") / browser_back()

Uses a persistent Chromium profile inside `.kenny/browser_profile` so logins and cookies
persist across sessions, and defaults to headed mode so users can watch live or handle
CAPTCHAs/MFA manually.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import weakref

from .config import BROWSER_PROFILE_DIR

logger = logging.getLogger("kenny.browser")

INSTALL_HINT = "pip install playwright && playwright install chromium"
DEFAULT_MAX_SNAPSHOT_CHARS = 6000
DEFAULT_MAX_ELEMENTS = 150
DEFAULT_NAV_TIMEOUT_MS = 30_000
DEFAULT_ACTION_TIMEOUT_MS = 10_000

_DESTRUCTIVE_KEYWORDS_RE = re.compile(
    r"\b("
    r"delete|remove|destroy|erase|drop|purge|reset|"
    r"submit|confirm|send|post|publish|apply|save\s+changes|"
    r"buy|purchase|checkout|order|pay|payment|subscribe|upgrade|transfer|withdraw|"
    r"sign\s*out|log\s*out|deactivate|cancel\s+subscription|"
    r"видалити|підтвердити|надіслати|оплатити|купити|замовити|оформити"
    r")\b",
    re.IGNORECASE,
)

_ACTIVE_BROWSERS: weakref.WeakSet[BrowserTool] = weakref.WeakSet()
_ATEXIT_REGISTERED = False


def _register_browser(instance: BrowserTool) -> None:
    global _ATEXIT_REGISTERED
    _ACTIVE_BROWSERS.add(instance)
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_browsers_atexit)
        _ATEXIT_REGISTERED = True


def _cleanup_browsers_atexit() -> None:
    for inst in list(_ACTIVE_BROWSERS):
        ctx = inst._context
        if ctx is not None:
            try:
                loop = asyncio.get_event_loop()
                if not loop.is_closed() and not loop.is_running():
                    loop.run_until_complete(inst.close())
            except Exception as exc:
                logger.debug("[Browser] atexit cleanup skipped: %s", exc)


_SNAPSHOT_JS = """
(maxElements) => {
  // Remove previous ref markers before assigning fresh sequential refs
  document.querySelectorAll('[data-kenny-ref]').forEach((el) => {
    el.removeAttribute('data-kenny-ref');
  });

  const isVisible = (el) => {
    if (!el || el.nodeType !== 1) return false;
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') === 0) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 1 && rect.height > 1;
  };

  const getRole = (el) => {
    const explicit = (el.getAttribute('role') || '').trim().toLowerCase();
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a' && el.hasAttribute('href')) return 'link';
    if (tag === 'button') return 'button';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'select') return 'combobox';
    if (tag === 'summary') return 'button';
    if (tag === 'input') {
      const t = (el.getAttribute('type') || 'text').toLowerCase();
      if (t === 'submit' || t === 'button' || t === 'reset' || t === 'image') return 'button';
      if (t === 'checkbox') return 'checkbox';
      if (t === 'radio') return 'radio';
      if (t === 'search') return 'searchbox';
      if (t === 'hidden') return '';
      return 'textbox';
    }
    if (el.isContentEditable) return 'textbox';
    return '';
  };

  const cleanText = (s, maxLen = 100) => {
    const txt = String(s || '').replace(/\\s+/g, ' ').trim();
    if (!txt) return '';
    return txt.length > maxLen ? txt.slice(0, maxLen - 1) + '…' : txt;
  };

  const getName = (el) => {
    const ariaLabel = el.getAttribute('aria-label');
    if (ariaLabel && ariaLabel.trim()) return cleanText(ariaLabel);
    const labelledBy = el.getAttribute('aria-labelledby');
    if (labelledBy) {
      const parts = labelledBy.split(/\\s+/).map((id) => {
        const target = document.getElementById(id);
        return target ? (target.innerText || target.textContent || '') : '';
      }).filter(Boolean).join(' ');
      if (parts.trim()) return cleanText(parts);
    }
    const id = el.getAttribute('id');
    if (id && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT')) {
      const lbl = document.querySelector(`label[for="${CSS.escape(id)}"]`);
      if (lbl) return cleanText(lbl.innerText || lbl.textContent || '');
    }
    const placeholder = el.getAttribute('placeholder');
    const title = el.getAttribute('title');
    const alt = el.getAttribute('alt');
    const valueAttr = (el.tagName === 'INPUT' && ['submit', 'button', 'reset'].includes((el.getAttribute('type') || '').toLowerCase()))
      ? el.getAttribute('value')
      : '';
    const inner = (el.innerText || el.textContent || '').trim();
    return cleanText(valueAttr || inner || placeholder || title || alt || '');
  };

  const selector = [
    'a[href]',
    'button',
    'input:not([type="hidden"])',
    'textarea',
    'select',
    'summary',
    '[role="button"]',
    '[role="link"]',
    '[role="textbox"]',
    '[role="searchbox"]',
    '[role="checkbox"]',
    '[role="radio"]',
    '[role="combobox"]',
    '[role="tab"]',
    '[role="menuitem"]',
    '[contenteditable="true"]',
    'h1, h2, h3'
  ].join(',');

  const lines = [];
  const refs = {};
  let refCounter = 0;

  const nodes = document.querySelectorAll(selector);
  for (const el of nodes) {
    if (!isVisible(el)) continue;
    const tag = el.tagName.toLowerCase();

    if (tag === 'h1' || tag === 'h2' || tag === 'h3') {
      const heading = cleanText(el.innerText || el.textContent || '', 120);
      if (heading) lines.push(`${tag.toUpperCase()}: ${heading}`);
      continue;
    }

    const role = getRole(el);
    if (!role) continue;
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') continue;

    refCounter += 1;
    if (refCounter > maxElements) {
      lines.push(`... (truncated at ${maxElements} interactive elements)`);
      break;
    }
    const ref = `e${refCounter}`;
    el.setAttribute('data-kenny-ref', ref);

    const name = getName(el);
    const inputType = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : '';
    const extra = [];
    if (role === 'checkbox' || role === 'radio') {
      extra.push(el.checked || el.getAttribute('aria-checked') === 'true' ? 'checked' : 'unchecked');
    }
    if (tag === 'input' && inputType === 'password') {
      extra.push('password');
    }
    if (tag === 'select') {
      const selOpt = el.options && el.selectedIndex >= 0 ? el.options[el.selectedIndex] : null;
      if (selOpt) extra.push(`value="${cleanText(selOpt.text, 40)}"`);
    } else if ((tag === 'input' || tag === 'textarea') && inputType !== 'password' && el.value) {
      extra.push(`value="${cleanText(el.value, 50)}"`);
    }
    const href = tag === 'a' ? cleanText(el.getAttribute('href') || '', 80) : '';
    const extraStr = extra.length ? ` (${extra.join(', ')})` : '';
    const labelStr = name ? ` "${name}"` : '';
    lines.push(`[${ref}] ${role}${labelStr}${extraStr}`);

    refs[ref] = {
      ref,
      role,
      tag,
      name,
      input_type: inputType,
      href,
      form_submit: Boolean(
        (tag === 'button' && (el.getAttribute('type') || 'submit').toLowerCase() === 'submit' && el.closest('form')) ||
        (tag === 'input' && inputType === 'submit')
      ),
    };
  }

  // Add compact main-text excerpt so text-only models can read articles/results
  let excerpt = '';
  const mainEl = document.querySelector('main, article, [role="main"]') || document.body;
  if (mainEl) {
    excerpt = String(mainEl.innerText || '')
      .replace(/\\n{3,}/g, '\\n\\n')
      .replace(/[ \\t]{2,}/g, ' ')
      .trim()
      .slice(0, 1800);
  }

  return {
    url: location.href,
    title: document.title || '',
    lines,
    refs,
    excerpt,
    total_elements: refCounter,
  };
}
"""


def _normalize_url(raw_url: str) -> tuple[str | None, str | None]:
    """Validate and normalize a URL for browser_open. Allows http, https, and about:blank."""
    url = str(raw_url or "").strip()
    if not url:
        return None, "URL cannot be empty."
    if url.lower() == "about:blank":
        return "about:blank", None
    if "://" not in url:
        url = f"https://{url}"
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        return None, f"Unsupported URL scheme '{parsed.scheme}'. Only http:// and https:// URLs are allowed."
    if not parsed.netloc:
        return None, f"Invalid URL: '{raw_url}'."
    return url, None


def _truncate_text(text: str, max_chars: int = DEFAULT_MAX_SNAPSHOT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 40].rstrip() + "\n... [snapshot truncated for context]"


class BrowserToolError(RuntimeError):
    """Raised when Playwright or Chromium is unavailable or a browser operation fails."""


class BrowserTool:
    """Manages a persistent Playwright Chromium session with compact Accessibility Tree snapshots."""

    def __init__(
        self,
        *,
        profile_dir: Path | None = None,
        headless: bool = False,
        max_snapshot_chars: int = DEFAULT_MAX_SNAPSHOT_CHARS,
        max_elements: int = DEFAULT_MAX_ELEMENTS,
    ) -> None:
        self.profile_dir = (profile_dir or BROWSER_PROFILE_DIR).resolve()
        self.headless = bool(headless)
        self.max_snapshot_chars = int(max_snapshot_chars)
        self.max_elements = int(max_elements)
        self._playwright: Any = None
        self._context: Any = None
        self._page: Any = None
        self._current_headless: bool | None = None
        self._refs: dict[str, dict[str, Any]] = {}
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        _register_browser(self)

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def configure(self, *, headless: bool | None = None) -> None:
        if headless is not None:
            self.headless = bool(headless)

    async def _ensure_page(self) -> Any:
        # Restart persistent context if headless mode setting changed
        if self._context is not None and self._current_headless != self.headless:
            await self.close()

        if self._page is not None:
            try:
                if not self._page.is_closed():
                    return self._page
            except Exception as exc:
                logger.debug("[Browser] Previous page check failed: %s", exc)
                self._page = None

        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise BrowserToolError(
                f"Playwright is not installed. Install it with:\n{INSTALL_HINT}"
            ) from exc

        try:
            if self._playwright is None:
                self._playwright = await async_playwright().start()
            if self._context is None:
                self.profile_dir.mkdir(parents=True, exist_ok=True)
                self._context = await self._playwright.chromium.launch_persistent_context(
                    user_data_dir=str(self.profile_dir),
                    headless=self.headless,
                    viewport={"width": 1280, "height": 800},
                )
                self._current_headless = self.headless
            pages = list(self._context.pages)
            self._page = pages[0] if pages else await self._context.new_page()
            return self._page
        except Exception as exc:
            msg = str(exc)
            if "Executable doesn't exist" in msg or "playwright install" in msg.lower():
                raise BrowserToolError(
                    f"Chromium browser binary for Playwright is missing. Install it with:\n{INSTALL_HINT}"
                ) from exc
            raise BrowserToolError(f"Failed to launch Chromium browser: {msg}") from exc

    def describe_ref(self, ref: str) -> dict[str, Any] | None:
        return self._refs.get(str(ref or "").strip().lower())

    def is_potentially_destructive(
        self,
        action: str,
        *,
        ref: str = "",
        enter: bool = False,
    ) -> tuple[bool, str]:
        """Return (needs_confirm, reason) for potentially destructive browser actions."""
        clean_ref = str(ref or "").strip().lower()
        info = self._refs.get(clean_ref) or {}
        label = str(info.get("name") or "")
        role = str(info.get("role") or "")
        tag = str(info.get("tag") or "")
        input_type = str(info.get("input_type") or "")

        if action == "browser_click":
            if _DESTRUCTIVE_KEYWORDS_RE.search(label):
                return True, f"Click '{label}' ({role or tag}) [{clean_ref}]"
            if info.get("form_submit") and role == "button":
                return True, f"Submit form via button '{label or clean_ref}' [{clean_ref}]"
        elif action == "browser_type":
            if input_type == "password":
                return True, f"Type into password field '{label or clean_ref}' [{clean_ref}]"
            if enter and _DESTRUCTIVE_KEYWORDS_RE.search(label):
                return True, f"Submit '{label or clean_ref}' [{clean_ref}] with Enter"
        return False, ""

    async def _capture_snapshot(self, page: Any) -> dict[str, Any]:
        raw = await page.evaluate(_SNAPSHOT_JS, self.max_elements)
        url = str(raw.get("url") or "")
        title = str(raw.get("title") or "")
        lines = [str(line) for line in (raw.get("lines") or [])]
        refs_raw = raw.get("refs") or {}
        self._refs = {str(k).lower(): dict(v) for k, v in refs_raw.items() if isinstance(v, dict)}
        excerpt = str(raw.get("excerpt") or "").strip()

        parts = [f"URL: {url}", f"Title: {title}"]
        if lines:
            parts.append("Interactive elements:")
            parts.extend(lines)
        else:
            parts.append("Interactive elements: (none visible)")
        if excerpt:
            parts.append("")
            parts.append("Page text excerpt:")
            parts.append(excerpt)

        snapshot_text = _truncate_text("\n".join(parts), self.max_snapshot_chars)
        return {
            "url": url,
            "title": title,
            "element_count": len(self._refs),
            "snapshot": snapshot_text,
        }

    async def browser_open(self, url: str) -> dict[str, Any]:
        norm_url, err = _normalize_url(url)
        if err or not norm_url:
            return {"ok": False, "error": err or "Invalid URL."}
        async with self._get_lock():
            try:
                page = await self._ensure_page()
                await page.goto(norm_url, wait_until="domcontentloaded", timeout=DEFAULT_NAV_TIMEOUT_MS)
                await asyncio.sleep(0.35)
                snap = await self._capture_snapshot(page)
                return {"ok": True, **snap}
            except BrowserToolError as exc:
                return {"ok": False, "error": str(exc)}
            except Exception as exc:
                return {"ok": False, "error": f"Failed to open '{norm_url}': {exc}"}

    async def browser_snapshot(self) -> dict[str, Any]:
        async with self._get_lock():
            try:
                page = await self._ensure_page()
                snap = await self._capture_snapshot(page)
                return {"ok": True, **snap}
            except BrowserToolError as exc:
                return {"ok": False, "error": str(exc)}
            except Exception as exc:
                return {"ok": False, "error": f"Failed to capture snapshot: {exc}"}

    async def browser_click(self, ref: str) -> dict[str, Any]:
        clean_ref = str(ref or "").strip().lower()
        if not clean_ref:
            return {"ok": False, "error": "Missing required element ref (e.g. 'e3')."}
        async with self._get_lock():
            try:
                page = await self._ensure_page()
                locator = page.locator(f'[data-kenny-ref="{clean_ref}"]')
                if await locator.count() == 0:
                    return {
                        "ok": False,
                        "error": f"Ref '{clean_ref}' not found on the current page. Call browser_snapshot() to refresh refs.",
                    }
                await locator.first.click(timeout=DEFAULT_ACTION_TIMEOUT_MS)
                try:
                    await page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception as load_exc:
                    logger.debug("[Browser] Post-click load wait skipped: %s", load_exc)
                await asyncio.sleep(0.35)
                snap = await self._capture_snapshot(page)
                return {"ok": True, "clicked": clean_ref, **snap}
            except BrowserToolError as exc:
                return {"ok": False, "error": str(exc)}
            except Exception as exc:
                return {"ok": False, "error": f"Failed to click '{clean_ref}': {exc}"}

    async def browser_type(self, ref: str, text: str, enter: bool = False) -> dict[str, Any]:
        clean_ref = str(ref or "").strip().lower()
        if not clean_ref:
            return {"ok": False, "error": "Missing required element ref (e.g. 'e2')."}
        async with self._get_lock():
            try:
                page = await self._ensure_page()
                locator = page.locator(f'[data-kenny-ref="{clean_ref}"]')
                if await locator.count() == 0:
                    return {
                        "ok": False,
                        "error": f"Ref '{clean_ref}' not found on the current page. Call browser_snapshot() to refresh refs.",
                    }
                target = locator.first
                await target.fill(str(text or ""), timeout=DEFAULT_ACTION_TIMEOUT_MS)
                if enter:
                    await target.press("Enter", timeout=DEFAULT_ACTION_TIMEOUT_MS)
                    try:
                        await page.wait_for_load_state("domcontentloaded", timeout=5000)
                    except Exception as load_exc:
                        logger.debug("[Browser] Post-enter load wait skipped: %s", load_exc)
                    await asyncio.sleep(0.4)
                snap = await self._capture_snapshot(page)
                return {"ok": True, "typed": clean_ref, "enter": bool(enter), **snap}
            except BrowserToolError as exc:
                return {"ok": False, "error": str(exc)}
            except Exception as exc:
                return {"ok": False, "error": f"Failed to type into '{clean_ref}': {exc}"}

    async def browser_scroll(self, direction: str = "down") -> dict[str, Any]:
        dir_low = str(direction or "down").strip().lower()
        if dir_low == "back":
            return await self.browser_back()
        if dir_low not in ("up", "down"):
            return {"ok": False, "error": f"Invalid direction '{direction}'. Use 'up', 'down', or 'back'."}
        async with self._get_lock():
            try:
                page = await self._ensure_page()
                delta_y = -650 if dir_low == "up" else 650
                await page.evaluate("(dy) => window.scrollBy(0, dy)", delta_y)
                await asyncio.sleep(0.25)
                snap = await self._capture_snapshot(page)
                return {"ok": True, "scrolled": dir_low, **snap}
            except BrowserToolError as exc:
                return {"ok": False, "error": str(exc)}
            except Exception as exc:
                return {"ok": False, "error": f"Failed to scroll '{dir_low}': {exc}"}

    async def browser_back(self) -> dict[str, Any]:
        async with self._get_lock():
            try:
                page = await self._ensure_page()
                await page.go_back(wait_until="domcontentloaded", timeout=DEFAULT_NAV_TIMEOUT_MS)
                await asyncio.sleep(0.35)
                snap = await self._capture_snapshot(page)
                return {"ok": True, "navigated": "back", **snap}
            except BrowserToolError as exc:
                return {"ok": False, "error": str(exc)}
            except Exception as exc:
                return {"ok": False, "error": f"Failed to navigate back: {exc}"}

    async def close(self) -> None:
        ctx = self._context
        pw = self._playwright
        self._page = None
        self._context = None
        self._playwright = None
        self._current_headless = None
        self._refs.clear()
        if ctx is not None:
            try:
                await ctx.close()
            except Exception as exc:
                logger.debug("[Browser] Context close error: %s", exc)
        if pw is not None:
            try:
                await pw.stop()
            except Exception as exc:
                logger.debug("[Browser] Playwright stop error: %s", exc)
