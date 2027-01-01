/* Kenny AI Agent Environment — Antigravity-Style Project Workspace Controller */

const CLOUD_PROVIDERS = [
  "gemini",
  "openrouter",
  "groq",
  "mistral",
  "cerebras",
  "cloudflare",
  "zai",
];
const BASE_SELECTABLE_PROVIDERS = [...CLOUD_PROVIDERS, "local"];
const VALID_PROVIDERS = [
  ...BASE_SELECTABLE_PROVIDERS,
  "dual",
  "switch_models",
];
const FAVORITE_PROVIDERS = [
  "openrouter",
  "groq",
  "mistral",
  "cerebras",
  "cloudflare",
  "zai",
];

function emptyFavoriteModelsMap() {
  const out = {};
  for (const p of FAVORITE_PROVIDERS) out[p] = [];
  return out;
}

function normalizeFavoriteModelsMap(raw) {
  const out = emptyFavoriteModelsMap();
  if (raw && typeof raw === "object") {
    for (const p of FAVORITE_PROVIDERS) {
      if (Array.isArray(raw[p])) out[p] = raw[p].map((x) => String(x || "").trim()).filter(Boolean);
    }
  }
  return out;
}

const MODEL_FAMILY_LOGOS = [
  { pattern: /deepseek/i, icon: "/icons/models/DeepSeek.png", label: "DeepSeek" },
  { pattern: /gemini/i, icon: "/icons/models/Gemini.png", label: "Gemini" },
  { pattern: /gemma/i, icon: "/icons/models/gemma.png", label: "Gemma" },
  { pattern: /\b(gpt|openai|chatgpt|o1-|o3-|o4-)/i, icon: "/icons/models/GPT.png", label: "GPT" },
  { pattern: /granite|\bibm\b/i, icon: "/icons/models/granite.png", label: "Granite" },
  { pattern: /llama|meta-llama/i, icon: "/icons/models/llama.png", label: "Llama" },
  { pattern: /mistral|mixtral|codestral|devstral|magistral|pixtral/i, icon: "/icons/models/Mistral.png", label: "Mistral" },
  { pattern: /qwen|qween|\bqwq\b/i, icon: "/icons/models/Qween.png", label: "Qwen" },
];

function getModelLogoInfo(modelId, modelName = "") {
  const hay = `${modelId || ""} ${modelName || ""}`.toLowerCase();
  for (const entry of MODEL_FAMILY_LOGOS) {
    if (entry.pattern.test(hay)) return entry;
  }
  return null;
}

function updateSelectSuffixLogo(selectEl, logoEl) {
  if (!selectEl || !logoEl) return;
  const wrap = selectEl.closest(".model-select-wrap");
  const opt = selectEl.options && selectEl.selectedIndex >= 0 ? selectEl.options[selectEl.selectedIndex] : null;
  const info = getModelLogoInfo(selectEl.value, opt ? opt.textContent : "");
  if (info) {
    logoEl.src = info.icon;
    logoEl.alt = info.label;
    logoEl.title = info.label;
    logoEl.classList.remove("hidden");
    if (wrap) wrap.classList.add("has-logo");
  } else {
    logoEl.removeAttribute("src");
    logoEl.alt = "";
    logoEl.title = "";
    logoEl.classList.add("hidden");
    if (wrap) wrap.classList.remove("has-logo");
  }
}

function refreshAllModelSuffixLogos() {
  updateSelectSuffixLogo($("modelSelect"), $("modelSelectLogo"));
  updateSelectSuffixLogo($("dualPlannerModel"), $("dualPlannerModelLogo"));
  updateSelectSuffixLogo($("dualExecutorModel"), $("dualExecutorModelLogo"));
  updateSelectSuffixLogo($("switchAddModel"), $("switchAddModelLogo"));
}

let _openModelDropdownClose = null;

function closeOpenModelDropdown() {
  if (typeof _openModelDropdownClose === "function") {
    const fn = _openModelDropdownClose;
    _openModelDropdownClose = null;
    fn();
  }
}

function enhanceModelSelect(selectEl) {
  if (!selectEl || selectEl.dataset.logoDropdownBound === "1") return;
  const wrap = selectEl.closest(".model-select-wrap");
  if (!wrap) return;
  selectEl.dataset.logoDropdownBound = "1";

  const openMenu = () => {
    if (selectEl.disabled) return;
    const existing = wrap.querySelector(".model-select-menu");
    if (existing) {
      closeOpenModelDropdown();
      return;
    }
    closeOpenModelDropdown();

    const menu = document.createElement("div");
    menu.className = "model-select-menu";
    menu.setAttribute("role", "listbox");

    const addOptionItem = (opt) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "model-select-option" + (opt.value === selectEl.value ? " is-selected" : "");
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", String(opt.value === selectEl.value));
      btn.title = opt.textContent || opt.value;

      const info = getModelLogoInfo(opt.value, opt.textContent);
      if (info) {
        const img = document.createElement("img");
        img.className = "model-select-option-logo";
        img.src = info.icon;
        img.alt = "";
        img.setAttribute("aria-hidden", "true");
        btn.appendChild(img);
      } else {
        const spacer = document.createElement("span");
        spacer.className = "model-select-option-spacer";
        btn.appendChild(spacer);
      }

      const span = document.createElement("span");
      span.className = "model-select-option-text";
      span.textContent = opt.textContent || opt.value;
      btn.appendChild(span);

      btn.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        selectEl.value = opt.value;
        closeOpenModelDropdown();
        selectEl.dispatchEvent(new Event("change", { bubbles: true }));
      });
      menu.appendChild(btn);
      return btn;
    };

    let selectedBtn = null;
    for (const child of Array.from(selectEl.children)) {
      if (child.tagName === "OPTGROUP") {
        const lbl = document.createElement("div");
        lbl.className = "model-select-group-label";
        lbl.textContent = child.label || "";
        menu.appendChild(lbl);
        for (const opt of Array.from(child.children)) {
          if (opt.tagName === "OPTION") {
            const b = addOptionItem(opt);
            if (opt.value === selectEl.value) selectedBtn = b;
          }
        }
      } else if (child.tagName === "OPTION") {
        const b = addOptionItem(child);
        if (child.value === selectEl.value) selectedBtn = b;
      }
    }

    wrap.appendChild(menu);
    if (selectedBtn && typeof selectedBtn.scrollIntoView === "function") {
      selectedBtn.scrollIntoView({ block: "nearest" });
    }

    const onDocMouseDown = (ev) => {
      if (!wrap.contains(ev.target)) closeOpenModelDropdown();
    };
    const onDocKeyDown = (ev) => {
      if (ev.key === "Escape") closeOpenModelDropdown();
    };
    document.addEventListener("mousedown", onDocMouseDown);
    document.addEventListener("keydown", onDocKeyDown);
    _openModelDropdownClose = () => {
      menu.remove();
      document.removeEventListener("mousedown", onDocMouseDown);
      document.removeEventListener("keydown", onDocKeyDown);
    };
  };

  selectEl.addEventListener("mousedown", (ev) => {
    if (ev.button !== 0 || selectEl.disabled) return;
    ev.preventDefault();
    selectEl.focus();
    openMenu();
  });
  selectEl.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " " || ev.key === "ArrowDown") {
      ev.preventDefault();
      openMenu();
    }
  });
}

function getLocalModelQuantFromId(modelId) {
  const raw = String(modelId || "");
  const idx = raw.indexOf(":");
  if (idx > 0 && idx < raw.length - 1) return raw.slice(idx + 1).trim().toUpperCase();
  return "";
}

const state = {
  lang: localStorage.getItem("kenny_lang") || "uk",
  provider: "gemini",
  models: [],
  projects: [],
  activeProject: null,
  explorerRelPath: ".",
  explorerParentPath: null,
  openFilePath: null,
  currentSessionId: null,
  previousInteractionId: null,
  messages: [],
  abortController: null,
  chatAutoScroll: true,
  chatLastScrollTop: 0,
  localPollTimer: null,
  terminalHistory: [],
  terminalHistoryIndex: -1,
  lastTerminalEntry: null,
  localQuantization: "Q4_K_M",
  localTemperature: (() => {
    const v = parseFloat(localStorage.getItem("kenny_local_temperature") || "0.25");
    return Number.isFinite(v) ? Math.max(0, Math.min(2, v)) : 0.25;
  })(),
  localTopP: (() => {
    const v = parseFloat(localStorage.getItem("kenny_local_top_p") || "0.9");
    if (!Number.isFinite(v) || v <= 0.04) return 0.9;
    return Math.max(0, Math.min(1, v));
  })(),
  localMinP: (() => {
    const v = parseFloat(localStorage.getItem("kenny_local_min_p") || "0.05");
    return Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0.05;
  })(),
  localTopK: (() => {
    const v = parseInt(localStorage.getItem("kenny_local_top_k") || "40", 10);
    return Number.isFinite(v) ? Math.max(1, Math.min(500, v)) : 40;
  })(),
  agentMode: localStorage.getItem("kenny_agent_mode") !== "false",
  thinkingEnabled: localStorage.getItem("kenny_thinking_enabled") !== "false",
  localDisableThinking: localStorage.getItem("kenny_local_disable_thinking") !== "false",
  localAutoContinue: localStorage.getItem("kenny_local_auto_continue") !== "false",
  localMaxTokens: (() => {
    const v = parseInt(localStorage.getItem("kenny_local_max_tokens") || "2048", 10);
    return Number.isFinite(v) ? Math.max(512, Math.min(6144, v)) : 2048;
  })(),
  chatHistoryLimit: (() => {
    const v = parseInt(localStorage.getItem("kenny_chat_history_limit") || "12", 10);
    return Number.isFinite(v) ? Math.max(2, Math.min(30, v)) : 12;
  })(),
  cloudHistoryLimit: (() => {
    const v = parseInt(localStorage.getItem("kenny_cloud_history_limit") || "47", 10);
    return Number.isFinite(v) ? Math.max(2, Math.min(200, v)) : 47;
  })(),
  cardQuantOverrides: {},
  debugMode: localStorage.getItem("kenny_debug_mode") === "true",
  debugEntries: [],
  lastBackendDebugId: 0,
  localRuntime: null,
  pendingAttachments: [],
  dragDepth: 0,
  terminalTurboMode: false,
  terminalBlacklist: [],
  terminalWhitelistEnabled: false,
  terminalWhitelist: [],
  geminiRotationEnabled: false,
  geminiApiKeys: [],
  browserToolEnabled: false,
  browserHeadless: false,
  providerFreeOnly: {
    gemini: true,
    openrouter: true,
    groq: false,
    mistral: false,
    cerebras: false,
    cloudflare: false,
    zai: false,
  },
  pricingReported: {},
  modelsCacheSummary: {},
  providerConfigured: {},
  clearedKeys: new Set(),
  teamPlanners: [{ provider: "gemini", model: "gemini-3.5-flash-lite" }],
  teamExecutors: [{ provider: "gemini", model: "gemini-3.5-flash-lite" }],
  dualPlanner: { provider: "gemini", model: "gemini-3.5-flash-lite" },
  dualExecutor: { provider: "gemini", model: "gemini-3.5-flash-lite" },
  switchModelsChain: [],
  desktopNotificationsEnabled: true,
  uiTheme: (() => {
    const t = localStorage.getItem("kenny_ui_theme") || "dark";
    return t === "light" || t === "dark" || t === "amoled" ? t : "dark";
  })(),
  uiThemeRevision: 0,
  sidebarCollapsed: localStorage.getItem("kenny_sidebar_collapsed") === "true",
  favoriteModels: (() => {
    try {
      const parsed = JSON.parse(localStorage.getItem("kenny_favorite_models") || "{}");
      return normalizeFavoriteModelsMap(parsed);
    } catch (err) {
      console.warn("[Kenny] Could not read kenny_favorite_models from localStorage:", err);
      return emptyFavoriteModelsMap();
    }
  })(),
};

const $ = (id) => document.getElementById(id);

/* ---------- Live Debug Mode & Error Visibility (zero silent catches) ---------- */
function pushDebugEntry(level, category, message, details = null) {
  const entry = {
    ts: new Date().toISOString().slice(11, 23),
    level: String(level || "DEBUG").toUpperCase(),
    category: String(category || "ui"),
    message: String(message || ""),
    details: details && Object.keys(details).length ? details : null,
  };
  state.debugEntries.push(entry);
  if (state.debugEntries.length > 400) {
    state.debugEntries = state.debugEntries.slice(-400);
  }
  if (entry.level === "ERROR") {
    console.error(`[Kenny:${entry.category}] ${entry.message}`, entry.details || "");
  } else if (state.debugMode) {
    console.debug(`[Kenny:${entry.category}] ${entry.message}`, entry.details || "");
  }
  renderDebugLogs();
}

function reportError(source, err, extra = null) {
  const msg = err instanceof Error ? err.message : String(err || "Unknown error");
  const details = { ...(extra || {}) };
  if (err instanceof Error && err.stack) {
    details.stack = err.stack;
  }
  pushDebugEntry("ERROR", source, msg, details);
}

function renderDebugLogs() {
  const panel = $("debugPanel");
  const list = $("debugLogList");
  const countBadge = $("debugCountBadge");
  const errBadge = $("debugErrorBadge");
  if (!panel || !list) return;

  panel.classList.toggle("hidden", !state.debugMode);
  const total = state.debugEntries.length;
  const errCount = state.debugEntries.filter((e) => e.level === "ERROR").length;
  if (countBadge) countBadge.textContent = String(total);
  if (errBadge) {
    errBadge.textContent = `${errCount} err`;
    errBadge.classList.toggle("hidden", errCount === 0);
  }
  if (!state.debugMode) return;

  const filter = $("debugLevelFilter") ? $("debugLevelFilter").value : "ALL";
  const visible = state.debugEntries.filter((e) => filter === "ALL" || e.level === filter);

  list.innerHTML = "";
  for (const e of visible.slice(-150)) {
    const div = document.createElement("div");
    div.className = `debug-entry lvl-${e.level.toLowerCase()}`;
    const detailsHtml = e.details
      ? `<pre class="debug-details">${escapeHtml(JSON.stringify(e.details, null, 2))}</pre>`
      : "";
    div.innerHTML = `
      <div class="debug-entry-head">
        <span class="debug-ts">${escapeHtml(e.ts)}</span>
        <span class="debug-lvl">${escapeHtml(e.level)}</span>
        <span class="debug-cat">[${escapeHtml(e.category)}]</span>
        <span class="debug-msg">${escapeHtml(e.message)}</span>
      </div>
      ${detailsHtml}
    `;
    list.appendChild(div);
  }
  list.scrollTop = list.scrollHeight;
}

async function fetchBackendDebugLogs() {
  try {
    const res = await fetch(
      `/api/debug/logs?limit=150&since_id=${encodeURIComponent(state.lastBackendDebugId)}`
    );
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} fetching /api/debug/logs`);
    }
    const data = await res.json();
    for (const log of data.logs || []) {
      if (log.id > state.lastBackendDebugId) {
        state.lastBackendDebugId = log.id;
      }
      state.debugEntries.push({
        ts: (log.ts || "").slice(11, 23),
        level: log.level || "INFO",
        category: `srv:${log.category || "server"}`,
        message: log.message || "",
        details: log.details && Object.keys(log.details).length ? log.details : null,
      });
    }
    if (state.debugEntries.length > 400) {
      state.debugEntries = state.debugEntries.slice(-400);
    }
    renderDebugLogs();
  } catch (err) {
    reportError("debug-fetch", err);
  }
}

async function setDebugMode(enabled, persist = true) {
  state.debugMode = Boolean(enabled);
  localStorage.setItem("kenny_debug_mode", String(state.debugMode));
  const toggle = $("debugModeToggle");
  if (toggle) toggle.checked = state.debugMode;
  renderDebugLogs();
  if (persist) {
    try {
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ debug_mode: state.debugMode }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status} saving debug_mode`);
    } catch (err) {
      reportError("debug-toggle", err);
    }
  }
  if (state.debugMode) {
    pushDebugEntry("INFO", "debug", "Debug Mode enabled — capturing all LLM, HTTP, SSE & UI errors.");
    await fetchBackendDebugLogs();
  }
}

window.addEventListener("error", (ev) => {
  reportError("window.onerror", ev.error || ev.message, {
    filename: ev.filename,
    lineno: ev.lineno,
    colno: ev.colno,
  });
});

window.addEventListener("unhandledrejection", (ev) => {
  reportError("unhandledrejection", ev.reason);
});

function t(key) {
  const dict = (window.KENNY_I18N && window.KENNY_I18N[state.lang]) || window.KENNY_I18N.en;
  return dict[key] || window.KENNY_I18N.en[key] || key;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const UI_ICON_MAP = {
  agent: { dark: "/icons/agent-black_theme.png", light: "/icons/agent-White_theme.png" },
  chat: { dark: "/icons/Chat-black_theme.png", light: "/icons/Chat-White_theme.png" },
  components: { single: "/icons/Components-All-themes.png" },
  done: { single: "/icons/Done-all-themes.png" },
  error: { single: "/icons/Error-All-Themes.png" },
  ethernet: { single: "/icons/Ethernet-Alll-Themes.png" },
  file: { single: "/icons/File-All-themes.png" },
  folder: { single: "/icons/Folder-all-themes.png" },
  pinFile: { dark: "/icons/Pin-File-Black-Theme.png", light: "/icons/Pin-File-White-Theme.png" },
  protection: { dark: "/icons/Protection-Black-theme.png", light: "/icons/Protection-White-theme.png" },
  sync: { dark: "/icons/Reload_or_Sync_Black-theme.png", light: "/icons/Reload_or_Sync_White-theme.png" },
  settings: { dark: "/icons/Settings-Black-Theme.png", light: "/icons/Settings-White-Theme.png" },
  thinking: { dark: "/icons/Thinkin-black-theme.png", light: "/icons/Thinkin-white-theme.png" },
  warning: { single: "/icons/Warning-All-Themes.png" },
};

function uiIconHtml(name, sizeClass = "ui-icon-sm") {
  const entry = UI_ICON_MAP[name];
  if (!entry) return "";
  const sz = sizeClass ? ` ${sizeClass}` : "";
  if (entry.single) {
    return `<span class="ui-icon${sz}" aria-hidden="true"><img class="ui-icon-img" src="${entry.single}" alt="" /></span>`;
  }
  return (
    `<span class="ui-icon${sz} ui-icon-dual" aria-hidden="true">` +
    `<img class="ui-icon-img ui-icon-dark" src="${entry.dark}" alt="" />` +
    `<img class="ui-icon-img ui-icon-light" src="${entry.light}" alt="" />` +
    `</span>`
  );
}

function injectHexSwatches(html) {
  // Insert subtle inline color swatches next to valid 3/4/6/8-digit HEX codes in prose & inline code,
  // skipping HTML tags, HTML entities, and URLs with #anchors (and leaving raw text copy/paste untouched).
  const tokenRe = /(https?:\/\/[^\s<>"'`]+|&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);)|((?<![A-Za-z0-9_&/])#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{4}|[0-9a-fA-F]{3})(?![0-9a-fA-F]))/g;
  return html
    .split(/(<[^>]+>)/g)
    .map((segment) => {
      if (!segment || segment.startsWith("<")) return segment;
      return segment.replace(tokenRe, (full, skipToken, hexCode) => {
        if (skipToken || !hexCode) return full;
        return `${hexCode}<span class="hex-swatch" style="background-color:${hexCode}" aria-hidden="true" title="${hexCode}"></span>`;
      });
    })
    .join("");
}

function renderMarkdown(text, opts = {}) {
  // Never display raw XML tool-call blocks (<kenny_tool>, <tool_call>, <write_workspace_file path="...">, etc.)
  const cleaned = String(text || "")
    .replace(
      /<(kenny_tool|tool_call|function_call|run_windows_terminal|list_workspace_files|read_workspace_file|edit_workspace_file|write_workspace_file|calculate|get_datetime)(?:\s+[^>]*)?>[\s\S]*?<\/\1>/gi,
      ""
    )
    .trim();

  // Extract fenced code blocks before escaping prose so syntax highlighter & raw copy stay lossless
  const placeholders = [];
  const withPlaceholders = cleaned.replace(
    /```([A-Za-z0-9_.+-]*)[ \t]*\r?\n([\s\S]*?)```/g,
    (_, lang, rawCode) => {
      const idx = placeholders.length;
      if (window.KennyCodeBlocks && typeof window.KennyCodeBlocks.renderCodeBlockHtml === "function") {
        placeholders.push(
          window.KennyCodeBlocks.renderCodeBlockHtml(rawCode, lang, {
            applyTargetPath: opts.applyTargetPath || "",
            copyLabel: t("copyCodeBtn"),
            applyLabel: t("applyToFileBtn"),
          })
        );
      } else {
        placeholders.push(`<pre><code class="lang-${escapeHtml(lang)}">${escapeHtml(rawCode)}</code></pre>`);
      }
      return `@@KENNY_CODE_BLOCK_${idx}@@`;
    }
  );

  let html = escapeHtml(withPlaceholders);
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\n/g, "<br>");
  html = injectHexSwatches(html);

  placeholders.forEach((blockHtml, idx) => {
    const token = `@@KENNY_CODE_BLOCK_${idx}@@`;
    html = html.replace(new RegExp(`(?:<br>)?${token}(?:<br>)?`, "g"), blockHtml);
  });
  return html;
}

const AUTO_SAVE_DELAY_MS = 2000;
const _autoSaveTimers = new Map();

function scheduleAutoSave(key, fn, delayMs = AUTO_SAVE_DELAY_MS) {
  if (_autoSaveTimers.has(key)) {
    clearTimeout(_autoSaveTimers.get(key));
  }
  const timerId = setTimeout(async () => {
    _autoSaveTimers.delete(key);
    try {
      await fn();
    } catch (err) {
      reportError(`autosave-${key}`, err);
    }
  }, delayMs);
  _autoSaveTimers.set(key, timerId);
}

let _persistControlsTimer = null;
function persistInferenceControls(immediate = false) {
  localStorage.setItem("kenny_agent_mode", String(state.agentMode));
  localStorage.setItem("kenny_local_temperature", String(state.localTemperature));
  localStorage.setItem("kenny_local_top_p", String(state.localTopP));
  localStorage.setItem("kenny_local_min_p", String(state.localMinP));
  localStorage.setItem("kenny_local_top_k", String(state.localTopK));
  localStorage.setItem("kenny_local_disable_thinking", String(state.localDisableThinking));
  localStorage.setItem("kenny_local_auto_continue", String(state.localAutoContinue));
  localStorage.setItem("kenny_local_max_tokens", String(state.localMaxTokens));
  localStorage.setItem("kenny_chat_history_limit", String(state.chatHistoryLimit));

  const send = async () => {
    try {
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          agent_mode: state.agentMode,
          local_temperature: state.localTemperature,
          local_top_p: state.localTopP,
          local_min_p: state.localMinP,
          local_top_k: state.localTopK,
          local_disable_thinking: state.localDisableThinking,
          local_auto_continue: state.localAutoContinue,
          local_max_tokens: state.localMaxTokens,
          chat_history_limit: state.chatHistoryLimit,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status} saving inference controls`);
      const msgEl = $("localBarSaveMsg");
      if (msgEl) {
        msgEl.textContent = t("savedMsg");
        setTimeout(() => {
          if (msgEl.textContent === t("savedMsg")) msgEl.textContent = "";
        }, 2000);
      }
    } catch (err) {
      reportError("inference-controls", err);
    }
  };

  clearTimeout(_persistControlsTimer);
  if (immediate) {
    return send();
  }
  _persistControlsTimer = setTimeout(send, AUTO_SAVE_DELAY_MS);
  return undefined;
}

function syncInferenceControls() {
  const activeProv = $("providerSelect") ? $("providerSelect").value : state.provider;
  const isLocal = activeProv === "local";

  const localBar = $("localSettingsBar");
  if (localBar) {
    localBar.classList.toggle("hidden", !isLocal);
  }

  const modeAgentBtn = $("modeAgentBtn");
  const modeChatBtn = $("modeChatBtn");
  const modeHint = $("modeHintText");
  if (modeAgentBtn) modeAgentBtn.classList.toggle("active", state.agentMode);
  if (modeChatBtn) modeChatBtn.classList.toggle("active", !state.agentMode);
  if ($("turboModeIndicator")) {
    $("turboModeIndicator").classList.toggle("hidden", !state.terminalTurboMode || !state.agentMode);
  }

  const thinkToggle = $("localThinkingToggle");
  const thinkState = $("localThinkingState");
  const thinkingOn = !state.localDisableThinking;
  if (thinkToggle) thinkToggle.checked = thinkingOn;
  if (thinkState) {
    thinkState.textContent = thinkingOn ? t("thinkingOn") : t("thinkingOff");
    thinkState.classList.toggle("is-on", thinkingOn);
  }

  const autoContToggle = $("localAutoContinueToggle");
  const autoContState = $("localAutoContinueState");
  if (autoContToggle) autoContToggle.checked = Boolean(state.localAutoContinue);
  if (autoContState) {
    autoContState.textContent = state.localAutoContinue ? t("thinkingOn") : t("thinkingOff");
    autoContState.classList.toggle("is-on", Boolean(state.localAutoContinue));
  }

  if ($("localTempRange")) $("localTempRange").value = String(state.localTemperature);
  if ($("localTempVal")) $("localTempVal").textContent = Number(state.localTemperature).toFixed(2);
  if ($("localTopPRange")) $("localTopPRange").value = String(state.localTopP);
  if ($("localTopPVal")) $("localTopPVal").textContent = Number(state.localTopP).toFixed(2);
  if ($("localMinPRange")) $("localMinPRange").value = String(state.localMinP);
  if ($("localMinPVal")) $("localMinPVal").textContent = Number(state.localMinP).toFixed(2);
  if ($("localTopKRange")) $("localTopKRange").value = String(state.localTopK);
  if ($("localTopKVal")) $("localTopKVal").textContent = String(state.localTopK);

  const maxTokRange = $("maxTokensRange");
  const maxTokVal = $("maxTokensVal");
  const maxTokWarn = $("maxTokensWarn");
  if (maxTokRange) maxTokRange.value = String(state.localMaxTokens);
  if (maxTokVal) maxTokVal.textContent = String(state.localMaxTokens);
  if (maxTokWarn) {
    const showWarn = isLocal && state.localMaxTokens >= 5632;
    maxTokWarn.textContent = t("maxTokensCtxWarn");
    maxTokWarn.classList.toggle("hidden", !showWarn);
  }

  const histRange = $("historyLimitRange");
  const histVal = $("historyLimitVal");
  if (histRange) histRange.value = String(state.chatHistoryLimit);
  if (histVal) histVal.textContent = `${state.chatHistoryLimit} ${t("historyMsgsUnit")}`;
}

function setAgentMode(enabled, persist = true) {
  state.agentMode = Boolean(enabled);
  syncInferenceControls();
  if (persist) persistInferenceControls(true);
}

async function copyTextToClipboard(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_ignored) {
      // Fall through to execCommand fallback
    }
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } finally {
    ta.remove();
  }
  return ok;
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(2)} ${units[idx]}`;
}

/* ---------- Localization ---------- */
function applyTranslations() {
  document.documentElement.lang = state.lang;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (key) el.textContent = t(key);
  });

  $("languageSelect").value = state.lang;
  $("chatInput").placeholder = t("chatPlaceholder");
  if ($("attachFileBtn")) $("attachFileBtn").title = t("attachBtnTitle");
  if ($("removeProjectBtn")) $("removeProjectBtn").title = t("removeProjectBtnTitle");
  $("terminalCmdInput").placeholder = t("termPlaceholder");
  $("geminiKeyInput").placeholder = t("keyPlaceholder");
  if ($("openrouterKeyInput")) $("openrouterKeyInput").placeholder = t("keyPlaceholder");
  if ($("groqKeyInput")) $("groqKeyInput").placeholder = t("keyPlaceholder");
  if ($("mistralKeyInput")) $("mistralKeyInput").placeholder = t("keyPlaceholder");
  if ($("cerebrasKeyInput")) $("cerebrasKeyInput").placeholder = t("keyPlaceholder");
  if ($("cloudflareTokenInput")) $("cloudflareTokenInput").placeholder = t("keyPlaceholder");
  if ($("zaiKeyInput")) $("zaiKeyInput").placeholder = t("keyPlaceholder");
  renderGeminiKeysList();
  $("modalProjectName").placeholder = t("modalProjectNamePlaceholder");
  $("modalProjectPath").placeholder = t("modalProjectPathPlaceholder");
  $("modelSearch").placeholder =
    state.provider === "gemini" || state.provider === "local"
      ? t("modelFilterPlaceholder")
      : t("modelFilterCustomPlaceholder");

  renderChatMessages();
  renderLocalRuntimeStatus();
  renderModelOptions($("modelSearch").value);
  syncInferenceControls();
  updateVisionWarning();
  loadProvidersStatus().catch((err) => reportError("providers-status", err));
}

async function setLanguage(lang) {
  state.lang = lang === "en" ? "en" : "uk";
  localStorage.setItem("kenny_lang", state.lang);
  applyTranslations();
  try {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ language: state.lang }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status} saving language`);
  } catch (err) {
    reportError("language", err);
  }
  if ($("view-local-models").classList.contains("active")) {
    loadLocalModels();
  }
}

/* ---------- Navigation & Split Panes ---------- */
function switchView(viewName) {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  document.querySelectorAll(".view").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${viewName}`);
  });
  if (viewName === "local-models") {
    loadLocalModels();
  } else if (viewName === "settings") {
    loadSettings();
    loadMegaStatus().catch((err) => reportError("mega-status", err));
    loadBootstrapStatus().catch((err) => reportError("bootstrap-status", err));
  }
}

function getStoredSessionKey(projectId) {
  return `kenny_active_session_${projectId || "default"}`;
}

function rememberActiveSession(sessionId) {
  const pid = state.activeProject ? state.activeProject.id : "default";
  if (sessionId) {
    localStorage.setItem(getStoredSessionKey(pid), sessionId);
  } else {
    localStorage.setItem(getStoredSessionKey(pid), "__new__");
  }
}

/* ---------- Projects & File Explorer (Antigravity-style) ---------- */
async function loadProjects() {
  const res = await fetch("/api/projects");
  const data = await res.json();
  state.projects = data.projects || [];
  state.activeProject = data.active_project || state.projects[0] || null;

  const sel = $("projectSelect");
  const removeBtn = $("removeProjectBtn");
  sel.innerHTML = "";
  if (!state.projects.length) {
    const emptyOpt = document.createElement("option");
    emptyOpt.value = "";
    emptyOpt.textContent = t("noActiveProjectLabel");
    sel.appendChild(emptyOpt);
    sel.disabled = true;
    if (removeBtn) removeBtn.disabled = true;
    $("activeProjectPath").textContent = t("noActiveProjectHint");
    $("activeProjectPath").title = "";
    $("fileExplorerList").innerHTML = "";
    $("explorerPathHint").textContent = "—";
    state.currentSessionId = null;
    state.messages = [];
    renderChatMessages();
    await Promise.all([loadTerminalInfo(), loadSessions()]);
    return;
  }

  sel.disabled = false;
  if (removeBtn) removeBtn.disabled = false;
  for (const p of state.projects) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.name;
    sel.appendChild(opt);
  }
  if (state.activeProject) {
    sel.value = state.activeProject.id;
    $("activeProjectPath").textContent = state.activeProject.path;
    $("activeProjectPath").title = state.activeProject.path;
  }
  state.explorerRelPath = ".";
  const [, , sessions] = await Promise.all([
    loadExplorer("."),
    loadTerminalInfo(),
    loadSessions(),
  ]);

  // Auto-restore the saved conversation for this project on page load / refresh
  const pid = state.activeProject ? state.activeProject.id : "default";
  const savedSid = localStorage.getItem(getStoredSessionKey(pid));
  let sidToRestore = null;
  if (savedSid && savedSid !== "__new__" && sessions.some((s) => s.id === savedSid)) {
    sidToRestore = savedSid;
  } else if (!savedSid && sessions.length) {
    const latestNonEmpty = sessions.find((s) => (s.message_count || 0) > 0);
    if (latestNonEmpty) sidToRestore = latestNonEmpty.id;
  }

  if (sidToRestore) {
    await openSession(sidToRestore, { switchToWorkspace: false });
  } else {
    renderChatMessages();
  }
}

async function activateProject(projectId) {
  const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}/activate`, {
    method: "POST",
  });
  if (!res.ok) return;
  state.currentSessionId = null;
  state.previousInteractionId = null;
  state.messages = [];
  state.openFilePath = null;
  $("editorTextarea").classList.add("hidden");
  $("editorEmptyState").classList.remove("hidden");
  $("editorFilePath").textContent = "—";
  await loadProjects();
}

async function loadExplorer(relPath = ".") {
  if (!state.activeProject) return;
  const pid = state.activeProject.id;
  const res = await fetch(
    `/api/projects/${encodeURIComponent(pid)}/files?path=${encodeURIComponent(relPath)}`
  );
  if (!res.ok) return;
  const data = await res.json();
  state.explorerRelPath = data.current_path;
  state.explorerParentPath = data.parent_path;
  $("explorerPathHint").textContent = data.current_path === "." ? "/" : `/${data.current_path}`;
  $("explorerUpBtn").disabled = !data.parent_path;

  const list = $("fileExplorerList");
  list.innerHTML = "";
  for (const entry of data.entries || []) {
    const div = document.createElement("div");
    div.className = "file-item" + (entry.path === state.openFilePath ? " active" : "");
    const iconHtml = entry.type === "dir" ? uiIconHtml("folder") : uiIconHtml("file");
    div.innerHTML = `<span class="file-name" title="${escapeHtml(entry.path)}">${iconHtml}<span>${escapeHtml(entry.name)}</span></span>`;
    div.addEventListener("click", () => {
      if (entry.type === "dir") {
        loadExplorer(entry.path);
      } else {
        openProjectFile(entry.path);
      }
    });
    list.appendChild(div);
  }
}

async function openProjectFile(relPath) {
  if (!state.activeProject) return;
  const pid = state.activeProject.id;
  const res = await fetch(
    `/api/projects/${encodeURIComponent(pid)}/file?path=${encodeURIComponent(relPath)}`
  );
  if (!res.ok) return;
  const data = await res.json();
  state.openFilePath = data.path;
  $("editorPane").classList.remove("hidden");
  $("toggleEditorBtn").classList.add("active-toggle");
  $("editorEmptyState").classList.add("hidden");
  $("editorTextarea").classList.remove("hidden");
  $("editorFilePath").textContent = data.path;
  $("editorTextarea").value = data.content || "";
  switchView("workspace");
  loadExplorer(state.explorerRelPath);
}

async function saveOpenProjectFile() {
  if (!state.activeProject || !state.openFilePath) return;
  const pid = state.activeProject.id;
  const res = await fetch(`/api/projects/${encodeURIComponent(pid)}/file`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path: state.openFilePath, content: $("editorTextarea").value }),
  });
  if (res.ok) {
    $("editorSaveStatus").textContent = t("fileSaved");
    setTimeout(() => ($("editorSaveStatus").textContent = ""), 2000);
  }
}

/* ---------- Inline Run Changes Footer Bar & Diff Review Modal ---------- */
let _activeDiffRunData = null;
let _activeDiffFilter = "all";
let _activeDiffToastTimer = null;

function _diffIconSvg() {
  return `<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M9.5 2H4.2A1.2 1.2 0 0 0 3 3.2v9.6A1.2 1.2 0 0 0 4.2 14h7.6a1.2 1.2 0 0 0 1.2-1.2V5.5L9.5 2z"></path>
    <path d="M9.5 2v3.5H13"></path>
    <path d="M6 8.5h4"></path>
    <path d="M8 6.5v4"></path>
    <path d="M6 12h4"></path>
  </svg>`;
}

function formatChangedFilesLabel(count) {
  const n = Number(count) || 0;
  return n === 1 ? t("changedOneFile") : t("changedNFiles").replace("{count}", String(n));
}

function formatFilesCountShort(count) {
  const n = Number(count) || 0;
  return n === 1 ? t("diffOneFileShort") : t("diffNFilesShort").replace("{count}", String(n));
}

function attachRunChangesBar(msgEl, runSummary) {
  if (!msgEl || !runSummary || !(Number(runSummary.files_count) > 0)) return;
  const existing = msgEl.querySelector(".run-changes-bar");
  if (existing) existing.remove();

  const runId = String(runSummary.run_key || runSummary.run_id || "").trim();
  if (!runId) return;

  const isReverted = Boolean(runSummary.reverted);
  const adds = Number(runSummary.additions) || 0;
  const dels = Number(runSummary.deletions) || 0;

  const bar = document.createElement("div");
  bar.className = "run-changes-bar" + (isReverted ? " is-reverted" : "");
  bar.dataset.runId = String(runSummary.run_id || "");
  bar.dataset.runKey = String(runSummary.run_key || "");
  bar.setAttribute("role", "button");
  bar.setAttribute("tabindex", "0");

  bar.innerHTML = `
    <div class="run-changes-left">
      <span class="run-changes-label">${escapeHtml(formatChangedFilesLabel(runSummary.files_count))}</span>
      <span class="diff-stat-add">+${adds}</span>
      <span class="diff-stat-del">-${dels}</span>
      ${isReverted ? `<span class="run-reverted-badge">${escapeHtml(t("diffRevertedBadge"))}</span>` : ""}
      <span class="run-changes-chevron" aria-hidden="true">›</span>
    </div>
    <button type="button" class="run-review-btn">
      ${_diffIconSvg()}
      <span>${escapeHtml(t("diffReviewBtn"))}</span>
    </button>
  `;

  const openFn = (ev) => {
    ev.stopPropagation();
    openDiffReviewModal(runId);
  };
  bar.addEventListener("click", openFn);
  bar.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      openDiffReviewModal(runId);
    }
  });
  const reviewBtn = bar.querySelector(".run-review-btn");
  if (reviewBtn) reviewBtn.addEventListener("click", openFn);

  msgEl.appendChild(bar);
}

function showDiffReviewToast(message, isError = false) {
  const el = $("diffReviewToast");
  if (!el) return;
  clearTimeout(_activeDiffToastTimer);
  el.textContent = message;
  el.classList.toggle("is-error", Boolean(isError));
  el.classList.remove("hidden");
  _activeDiffToastTimer = setTimeout(() => {
    el.classList.add("hidden");
    el.textContent = "";
    el.classList.remove("is-error");
  }, 5000);
}

function closeDiffReviewModal() {
  const modal = $("diffReviewModal");
  if (modal) modal.classList.add("hidden");
  const toast = $("diffReviewToast");
  if (toast) {
    toast.classList.add("hidden");
    toast.textContent = "";
  }
}

function updateDiffFilterTabs(data) {
  const bar = $("diffReviewFilterBar");
  if (!bar) return;
  const counts = {
    all: data ? Number(data.files_count) || 0 : 0,
    created: data ? Number(data.created_count) || 0 : 0,
    changed: data ? Number(data.changed_count) || 0 : 0,
    deleted: data ? Number(data.deleted_count) || 0 : 0,
  };
  const labels = {
    all: t("diffFilterAll"),
    created: t("diffFilterCreated"),
    changed: t("diffFilterChanged"),
    deleted: t("diffFilterDeleted"),
  };
  bar.querySelectorAll(".diff-filter-tab").forEach((tab) => {
    const f = tab.dataset.filter || "all";
    tab.textContent = `${labels[f] || f} (${counts[f] ?? 0})`;
    tab.classList.toggle("is-active", f === _activeDiffFilter);
  });
}

function renderDiffLineRow(line) {
  const cls =
    line.type === "add"
      ? "diff-row-add"
      : line.type === "del"
      ? "diff-row-del"
      : "diff-row-ctx";
  const sigil = line.type === "add" ? "+" : line.type === "del" ? "-" : " ";
  const oldNo = line.old_no != null ? String(line.old_no) : "";
  const newNo = line.new_no != null ? String(line.new_no) : "";
  return `<tr class="${cls}">
    <td class="diff-line-num">${escapeHtml(oldNo)}</td>
    <td class="diff-line-num">${escapeHtml(newNo)}</td>
    <td class="diff-line-sigil">${sigil}</td>
    <td class="diff-line-code">${escapeHtml(String(line.text ?? ""))}</td>
  </tr>`;
}

function renderDiffReviewBody() {
  const body = $("diffReviewBody");
  if (!body || !_activeDiffRunData) return;
  const data = _activeDiffRunData;
  updateDiffFilterTabs(data);

  const allFiles = Array.isArray(data.files) ? data.files : [];
  const files =
    _activeDiffFilter === "all"
      ? allFiles
      : allFiles.filter((f) => f.status === _activeDiffFilter);

  if (!files.length) {
    body.innerHTML = `<div class="diff-empty-note">${escapeHtml(t("diffEmptyFilter"))}</div>`;
    return;
  }

  const statusLabels = {
    created: t("diffStatusCreated"),
    changed: t("diffStatusChanged"),
    deleted: t("diffStatusDeleted"),
  };

  body.innerHTML = "";
  for (const file of files) {
    const card = document.createElement("div");
    card.className = "diff-file-card";

    const header = document.createElement("div");
    header.className = "diff-file-header";
    const statusCls = `is-${escapeHtml(file.status || "changed")}`;
    const statusLbl = statusLabels[file.status] || file.status;
    const folderHtml = file.folder
      ? `<span class="diff-file-folder" title="${escapeHtml(file.path)}">${escapeHtml(file.folder)}/</span>`
      : "";
    header.innerHTML = `
      <div class="diff-file-title">
        <span class="diff-file-chevron" aria-hidden="true">▾</span>
        <span class="diff-file-name">${escapeHtml(file.filename || file.path)}</span>
        ${folderHtml}
      </div>
      <div class="diff-file-meta">
        <span class="diff-status-pill ${statusCls}">${escapeHtml(statusLbl)}</span>
        <span class="diff-stat-add">+${Number(file.additions) || 0}</span>
        <span class="diff-stat-del">-${Number(file.deletions) || 0}</span>
      </div>
    `;
    header.addEventListener("click", () => {
      card.classList.toggle("is-collapsed");
    });

    const fBody = document.createElement("div");
    fBody.className = "diff-file-body";

    const blocks = Array.isArray(file.blocks) ? file.blocks : [];
    if (file.is_binary) {
      fBody.innerHTML = `<div class="diff-file-notice">${escapeHtml(t("diffBinaryNotice"))}</div>`;
    } else if (!blocks.length) {
      const note = file.note
        ? (data.reverted ? t("diffRevertedNotice") : String(file.note))
        : (data.reverted ? t("diffRevertedNotice") : "");
      fBody.innerHTML = `<div class="diff-file-notice">${escapeHtml(note || t("diffEmptyFilter"))}</div>`;
    } else {
      const table = document.createElement("table");
      table.className = "diff-table";
      const tbody = document.createElement("tbody");

      for (const blk of blocks) {
        if (blk.type === "gap") {
          const gapLines = Array.isArray(blk.lines) ? blk.lines : [];
          const gapTr = document.createElement("tr");
          gapTr.className = "diff-gap-row";
          const gapTd = document.createElement("td");
          gapTd.colSpan = 4;
          const gapBtn = document.createElement("button");
          gapBtn.type = "button";
          gapBtn.className = "diff-gap-btn";
          gapBtn.textContent = t("diffMoreLines").replace("{count}", String(blk.count || gapLines.length));
          gapBtn.addEventListener("click", () => {
            const frag = document.createElement("tbody");
            frag.innerHTML = gapLines.map(renderDiffLineRow).join("");
            const rows = Array.from(frag.children);
            for (const r of rows) {
              tbody.insertBefore(r, gapTr);
            }
            gapTr.remove();
          });
          gapTd.appendChild(gapBtn);
          gapTr.appendChild(gapTd);
          tbody.appendChild(gapTr);
        } else if (blk.type === "hunk" && Array.isArray(blk.lines)) {
          const tmp = document.createElement("tbody");
          tmp.innerHTML = blk.lines.map(renderDiffLineRow).join("");
          for (const r of Array.from(tmp.children)) {
            tbody.appendChild(r);
          }
        }
      }
      table.appendChild(tbody);
      fBody.appendChild(table);
    }

    card.appendChild(header);
    card.appendChild(fBody);
    body.appendChild(card);
  }
}

function updateDiffReviewHeader(data) {
  const titleEl = $("diffReviewTitle");
  const metaEl = $("diffReviewSummaryMeta");
  const revertBtn = $("diffReviewRevertBtn");
  if (titleEl) {
    titleEl.textContent = t("diffModalTitle").replace(
      "{files}",
      formatFilesCountShort(data.files_count)
    );
  }
  if (metaEl) {
    metaEl.innerHTML = `
      <span class="diff-stat-add">+${Number(data.additions) || 0}</span>
      <span class="diff-stat-del">-${Number(data.deletions) || 0}</span>
      ${data.reverted ? `<span class="run-reverted-badge">${escapeHtml(t("diffRevertedBadge"))}</span>` : ""}
    `;
  }
  if (revertBtn) {
    if (data.reverted) {
      revertBtn.disabled = true;
      revertBtn.textContent = t("diffRevertedBadge");
    } else {
      revertBtn.disabled = false;
      revertBtn.textContent = t("diffRevertChangesBtn");
    }
  }
}

async function openDiffReviewModal(runIdOrKey) {
  const modal = $("diffReviewModal");
  const body = $("diffReviewBody");
  const revertBtn = $("diffReviewRevertBtn");
  if (!modal || !body) return;

  _activeDiffFilter = "all";
  _activeDiffRunData = null;
  modal.classList.remove("hidden");
  body.innerHTML = `<div class="diff-empty-note">${escapeHtml(t("diffLoading"))}</div>`;
  if (revertBtn) {
    revertBtn.disabled = true;
    revertBtn.textContent = t("diffRevertChangesBtn");
  }
  updateDiffFilterTabs(null);

  const pidQuery = state.activeProject
    ? `?project_id=${encodeURIComponent(state.activeProject.id)}`
    : "";
  try {
    const res = await fetch(`/api/runs/${encodeURIComponent(runIdOrKey)}/diff${pidQuery}`);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || data.error || `HTTP ${res.status}`);
    }
    _activeDiffRunData = data;
    updateDiffReviewHeader(data);
    renderDiffReviewBody();
  } catch (err) {
    reportError("diff-review-load", err);
    body.innerHTML = `<div class="diff-empty-note">${escapeHtml(
      t("diffLoadError").replace("{error}", err.message || String(err))
    )}</div>`;
  }
}

function syncMessageRunRevertedState(runId, runKey) {
  for (const m of state.messages) {
    if (!m.run_summary) continue;
    if (
      (runKey && m.run_summary.run_key === runKey) ||
      (runId && m.run_summary.run_id === runId)
    ) {
      m.run_summary.reverted = true;
    }
  }
  document.querySelectorAll(".run-changes-bar").forEach((bar) => {
    const matches =
      (runKey && bar.dataset.runKey === runKey) ||
      (runId && bar.dataset.runId === runId);
    if (!matches) return;
    bar.classList.add("is-reverted");
    const left = bar.querySelector(".run-changes-left");
    if (left && !left.querySelector(".run-reverted-badge")) {
      const chev = left.querySelector(".run-changes-chevron");
      const badge = document.createElement("span");
      badge.className = "run-reverted-badge";
      badge.textContent = t("diffRevertedBadge");
      if (chev) left.insertBefore(badge, chev);
      else left.appendChild(badge);
    }
  });
}

async function revertActiveDiffRun() {
  if (!_activeDiffRunData || _activeDiffRunData.reverted) return;
  const data = _activeDiffRunData;
  const allFiles = Array.isArray(data.files) ? data.files : [];
  const created = allFiles.filter((f) => f.status === "created").map((f) => f.path);
  const changed = allFiles.filter((f) => f.status === "changed").map((f) => f.path);
  const deleted = allFiles.filter((f) => f.status === "deleted").map((f) => f.path);
  const total = created.length + changed.length + deleted.length;
  const fmtList = (items) => {
    const shown = items.slice(0, 5).join(", ");
    return items.length > 5 ? `${shown} (+${items.length - 5})` : shown;
  };
  const promptParts = [t("diffRevertConfirm").replace("{count}", String(total))];
  if (created.length) {
    promptParts.push(
      t("revertCreatedLine")
        .replace("{count}", String(created.length))
        .replace("{files}", fmtList(created))
    );
  }
  if (changed.length) {
    promptParts.push(
      t("revertModifiedLine")
        .replace("{count}", String(changed.length))
        .replace("{files}", fmtList(changed))
    );
  }
  if (deleted.length) {
    promptParts.push(
      t("revertDeletedLine")
        .replace("{count}", String(deleted.length))
        .replace("{files}", fmtList(deleted))
    );
  }
  if (!confirm(promptParts.join("\n"))) return;

  const revertBtn = $("diffReviewRevertBtn");
  if (revertBtn) {
    revertBtn.disabled = true;
    revertBtn.textContent = t("diffRevertingBtn");
  }

  const runTarget = data.run_key || data.run_id;
  const pidQuery = state.activeProject
    ? `?project_id=${encodeURIComponent(state.activeProject.id)}`
    : "";
  try {
    const res = await fetch(`/api/runs/${encodeURIComponent(runTarget)}/revert${pidQuery}`, {
      method: "POST",
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(body.detail || body.error || `HTTP ${res.status}`);
    }

    const deletedCreated = Array.isArray(body.deleted_created) ? body.deleted_created : [];
    const restoredChanged = Array.isArray(body.restored_changed) ? body.restored_changed : [];
    const restoredDeleted = Array.isArray(body.restored_deleted) ? body.restored_deleted : [];
    const skippedMissing = Array.isArray(body.skipped_missing) ? body.skipped_missing : [];

    _activeDiffRunData.reverted = true;
    _activeDiffRunData.status = "reverted";
    syncMessageRunRevertedState(String(body.run_id || data.run_id || ""), String(body.run_key || data.run_key || ""));
    updateDiffReviewHeader(_activeDiffRunData);
    await loadExplorer(state.explorerRelPath);

    if (state.openFilePath) {
      if (deletedCreated.includes(state.openFilePath)) {
        state.openFilePath = null;
        $("editorTextarea").classList.add("hidden");
        $("editorEmptyState").classList.remove("hidden");
        $("editorFilePath").textContent = "—";
      } else if (
        restoredChanged.includes(state.openFilePath) ||
        restoredDeleted.includes(state.openFilePath)
      ) {
        await openProjectFile(state.openFilePath);
      }
    }

    const detailParts = [];
    if (deletedCreated.length) detailParts.push(`-${deletedCreated.length}`);
    if (restoredChanged.length) detailParts.push(`~${restoredChanged.length}`);
    if (restoredDeleted.length) detailParts.push(`+${restoredDeleted.length}`);
    let detail = detailParts.join(" ") || "0";
    if (skippedMissing.length) {
      detail += t("revertSkippedNote").replace("{count}", String(skippedMissing.length));
    }
    showDiffReviewToast(t("revertSuccessMsg").replace("{detail}", detail), false);
  } catch (err) {
    reportError("diff-revert-run", err);
    showDiffReviewToast(
      t("revertFailedMsg").replace("{error}", err.message || String(err)),
      true
    );
    if (revertBtn) {
      revertBtn.disabled = false;
      revertBtn.textContent = t("diffRevertChangesBtn");
    }
  }
}

/* ---------- Providers & Models ---------- */
function isProviderConfigured(providerId) {
  if (!providerId) return false;
  if (providerId === "local" || providerId === "dual" || providerId === "switch_models") {
    return true;
  }
  return Boolean(state.providerConfigured && state.providerConfigured[providerId]);
}

function updateMainProviderDropdownStates() {
  const sel = $("providerSelect");
  if (!sel) return;
  Array.from(sel.options).forEach((opt) => {
    const pid = opt.value;
    if (!CLOUD_PROVIDERS.includes(pid)) {
      opt.disabled = false;
      opt.title = "";
      return;
    }
    const configured = isProviderConfigured(pid);
    const baseLabel = formatProviderDisplayName(pid);
    opt.disabled = !configured;
    opt.textContent = configured ? baseLabel : `${baseLabel} (${t("noApiKeyBadge")})`;
    opt.title = configured ? "" : t("configureKeyInSettings");
  });
}

async function loadProvidersStatus() {
  const res = await fetch("/api/providers");
  const data = await res.json();
  const container = $("providerStatusPills");
  container.innerHTML = "";
  const cfgMap = {};
  for (const p of data.providers || []) {
    cfgMap[p.id] = Boolean(p.configured);
    const span = document.createElement("span");
    span.className = "pill " + (p.configured ? "ok" : "unconfigured");
    span.textContent = `${p.id}: ${p.configured ? t("statusReady") : t("statusNoKey")}`;
    container.appendChild(span);
  }
  state.providerConfigured = cfgMap;
  updateMainProviderDropdownStates();
  renderProviderCatalogBars();
}

async function loadModelsForProvider(provider) {
  state.provider = provider;
  const isVirtual = provider === "dual" || provider === "switch_models";
  if ($("modelSearch")) {
    $("modelSearch").disabled = isVirtual;
    $("modelSearch").placeholder = isVirtual
      ? provider === "dual"
        ? "Planners → Executors"
        : "Fallback Chain"
      : provider === "gemini" || provider === "local"
      ? t("modelFilterPlaceholder")
      : t("modelFilterCustomPlaceholder");
  }

  const select = $("modelSelect");
  select.innerHTML = `<option value="">...</option>`;
  try {
    const res = await fetch(`/api/providers/${encodeURIComponent(provider)}/models`);
    if (!res.ok) throw new Error(`HTTP ${res.status} loading models for ${provider}`);
    const data = await res.json();
    state.models = data.models || [];
    if (isVirtual) {
      select.innerHTML = "";
      for (const m of state.models) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.name || m.id;
        select.appendChild(opt);
      }
      select.title = state.models[0] ? (state.models[0].name || state.models[0].id) : "";
    } else {
      select.title = "";
      renderModelOptions($("modelSearch").value);
    }
    syncInferenceControls();
    updateFavoriteButton();
    updateVisionWarning();
  } catch (err) {
    reportError("models", err, { provider });
    select.innerHTML = `<option value="">Error</option>`;
  }
}

function isFavoriteCapableProvider(provider) {
  return FAVORITE_PROVIDERS.includes(provider);
}

function getProviderFavorites(provider) {
  if (!isFavoriteCapableProvider(provider)) return [];
  const list = state.favoriteModels && state.favoriteModels[provider];
  return Array.isArray(list) ? list : [];
}

function updateFavoriteButton() {
  const btn = $("favoriteModelBtn");
  if (!btn) return;
  const prov = $("providerSelect") ? $("providerSelect").value : state.provider;
  if (!isFavoriteCapableProvider(prov)) {
    btn.classList.add("hidden");
    return;
  }
  btn.classList.remove("hidden");
  const modelId = ($("modelSelect") ? $("modelSelect").value : "").trim();
  const isFav = Boolean(modelId && getProviderFavorites(prov).includes(modelId));
  btn.textContent = isFav ? "★" : "☆";
  btn.classList.toggle("is-fav", isFav);
  btn.title = isFav ? t("unpinModelTitle") : t("pinModelTitle");
}

async function toggleCurrentModelFavorite() {
  const prov = $("providerSelect").value;
  if (!isFavoriteCapableProvider(prov)) return;
  const modelId = ($("modelSelect").value || $("modelSearch").value || "").trim();
  if (!modelId) return;

  const list = getProviderFavorites(prov).slice();
  const idx = list.indexOf(modelId);
  if (idx >= 0) {
    list.splice(idx, 1);
  } else {
    list.unshift(modelId);
  }
  state.favoriteModels[prov] = list;
  localStorage.setItem("kenny_favorite_models", JSON.stringify(state.favoriteModels));
  renderModelOptions($("modelSearch").value, modelId);

  try {
    const res = await fetch("/api/favorites/toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider: prov, model_id: modelId }),
    });
    if (res.ok) {
      const data = await res.json();
      if (data.favorite_models) {
        state.favoriteModels = normalizeFavoriteModelsMap(data.favorite_models);
        localStorage.setItem("kenny_favorite_models", JSON.stringify(state.favoriteModels));
        renderModelOptions($("modelSearch").value, modelId);
      }
    }
  } catch (err) {
    reportError("favorites-toggle", err, { provider: prov, model_id: modelId });
  }
}

function renderModelOptions(filterText = "", preserveSelection = null) {
  const select = $("modelSelect");
  const prevValue = preserveSelection !== null ? preserveSelection : select.value;
  const q = filterText.trim().toLowerCase();
  const filtered = state.models.filter(
    (m) =>
      !q ||
      m.id.toLowerCase().includes(q) ||
      (m.name && m.name.toLowerCase().includes(q))
  );

  select.innerHTML = "";
  const makeOption = (m, isFav = false) => {
    const opt = document.createElement("option");
    opt.value = m.id;
    const baseLabel = m.name && m.name !== m.id ? `${m.name} (${m.id})` : m.id;
    opt.textContent = isFav ? `★ ${baseLabel}` : baseLabel;
    return opt;
  };

  if (isFavoriteCapableProvider(state.provider)) {
    const favIds = getProviderFavorites(state.provider);
    const favSet = new Set(favIds);
    const byId = new Map(state.models.map((m) => [m.id, m]));

    // Build ordered favorite models matching current search filter (including pinned custom IDs)
    const favItems = [];
    for (const fid of favIds) {
      const item = byId.get(fid) || { id: fid, name: fid };
      if (!q || item.id.toLowerCase().includes(q) || (item.name && item.name.toLowerCase().includes(q))) {
        favItems.push(item);
      }
    }

    const otherItems = filtered.filter((m) => !favSet.has(m.id)).slice(0, 250);

    if (favItems.length > 0) {
      const favGroup = document.createElement("optgroup");
      favGroup.label = t("favoritesGroupLabel");
      for (const m of favItems) favGroup.appendChild(makeOption(m, true));
      select.appendChild(favGroup);

      const allGroup = document.createElement("optgroup");
      allGroup.label = t("allModelsGroupLabel");
      for (const m of otherItems) allGroup.appendChild(makeOption(m, false));
      select.appendChild(allGroup);
    } else {
      for (const m of otherItems) select.appendChild(makeOption(m, false));
    }
  } else {
    for (const m of filtered.slice(0, 250)) {
      select.appendChild(makeOption(m, false));
    }
  }

  // Only allow arbitrary custom model IDs for OpenAI-compatible cloud catalogs (Gemini is strictly free-tier list)
  if (
    q &&
    isFavoriteCapableProvider(state.provider) &&
    !Array.from(select.options).some((o) => o.value.toLowerCase() === q)
  ) {
    const customOpt = document.createElement("option");
    customOpt.value = filterText.trim();
    customOpt.textContent = `Custom ID: ${filterText.trim()}`;
    select.prepend(customOpt);
    select.value = filterText.trim();
  } else if (prevValue && Array.from(select.options).some((o) => o.value === prevValue)) {
    select.value = prevValue;
  }
  updateFavoriteButton();
  updateSelectSuffixLogo($("modelSelect"), $("modelSelectLogo"));
  syncGlobalThinkingUI();
}

/* ---------- Sessions ---------- */
async function loadSessions() {
  const pid = state.activeProject ? state.activeProject.id : "";
  const url = pid ? `/api/sessions?project_id=${encodeURIComponent(pid)}` : "/api/sessions";
  const res = await fetch(url);
  const data = await res.json();
  const sessions = data.sessions || [];
  const list = $("sessionList");
  list.innerHTML = "";
  for (const s of sessions) {
    const div = document.createElement("div");
    div.className = "session-item" + (s.id === state.currentSessionId ? " active" : "");
    div.innerHTML = `
      <span class="session-title" title="${escapeHtml(s.title)}">${escapeHtml(s.title)}</span>
      <button type="button" class="session-del" title="Delete">×</button>
    `;
    div.addEventListener("click", (ev) => {
      if (ev.target.classList.contains("session-del")) return;
      openSession(s.id);
    });
    div.querySelector(".session-del").addEventListener("click", async (ev) => {
      ev.stopPropagation();
      await fetch(`/api/sessions/${encodeURIComponent(s.id)}`, { method: "DELETE" });
      if (state.currentSessionId === s.id) startNewChat();
      loadSessions();
    });
    list.appendChild(div);
  }
  return sessions;
}

async function openSession(sessionId, opts = {}) {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
  if (!res.ok) return;
  const sess = await res.json();
  state.currentSessionId = sess.id;
  rememberActiveSession(sess.id);
  state.previousInteractionId = sess.previous_interaction_id || null;
  state.messages = sess.messages || [];
  const prov = sess.provider && VALID_PROVIDERS.includes(sess.provider)
    ? sess.provider
    : "gemini";
  $("providerSelect").value = prov;
  await loadModelsForProvider(prov);
  if (sess.model) $("modelSelect").value = sess.model;
  renderChatMessages();
  if (opts.switchToWorkspace !== false) {
    switchView("workspace");
  }
  loadSessions();
}

function startNewChat() {
  state.currentSessionId = null;
  rememberActiveSession(null);
  state.previousInteractionId = null;
  state.messages = [];
  renderChatMessages();
  switchView("workspace");
  loadSessions();
}

/* ---------- File, Image & Archive Attachments ---------- */
function selectedModelSupportsVision() {
  const provider = $("providerSelect") ? $("providerSelect").value : state.provider;
  const modelId = $("modelSelect") ? $("modelSelect").value : "";
  if (provider === "local") return false;
  if (provider === "gemini") return true;
  const found = (state.models || []).find((m) => m.id === modelId);
  if (found && typeof found.supports_vision === "boolean") {
    return found.supports_vision;
  }
  return false;
}

function updateVisionWarning() {
  const bar = $("visionNoticeBar");
  if (!bar) return;
  const hasImage = state.pendingAttachments.some((a) => a.kind === "image");
  const show = hasImage && !selectedModelSupportsVision();
  bar.innerHTML = show ? `${uiIconHtml("warning")} <span>${escapeHtml(t("visionWarning"))}</span>` : "";
  bar.classList.toggle("hidden", !show);
}

function updateSendButtonVisibility() {
  const sendBtn = $("sendBtn");
  const input = $("chatInput");
  if (!sendBtn || !input) return;
  const isStreaming = Boolean(state.abortController);
  sendBtn.classList.toggle("hidden", isStreaming);
  const hasContent =
    input.value.trim().length > 0 ||
    (Array.isArray(state.pendingAttachments) && state.pendingAttachments.length > 0);
  const shouldShow = hasContent && !isStreaming;
  sendBtn.classList.toggle("is-hidden", !shouldShow);
  sendBtn.setAttribute("aria-hidden", String(!shouldShow));
}

function renderPendingAttachments() {
  const bar = $("pendingAttachmentsBar");
  if (!bar) return;
  if (!state.pendingAttachments.length) {
    bar.innerHTML = "";
    bar.classList.add("hidden");
    updateVisionWarning();
    updateSendButtonVisibility();
    return;
  }
  bar.classList.remove("hidden");
  bar.innerHTML = "";

  state.pendingAttachments.forEach((att, idx) => {
    const chip = document.createElement("div");
    chip.className = "att-chip" + (att.notice ? " att-warn" : "");
    const previewHtml =
      att.kind === "image" && att.url
        ? `<img class="att-thumb" src="${escapeHtml(att.url)}" alt="${escapeHtml(att.filename)}" />`
        : `<span style="font-size:18px;">${att.kind === "archive" ? "🗜️" : "📄"}</span>`;
    const subInfo =
      att.kind === "archive" && att.archive_file_count != null
        ? `${formatBytes(att.size_bytes)} · ${att.archive_file_count} files`
        : formatBytes(att.size_bytes);
    chip.innerHTML = `
      ${previewHtml}
      <div class="att-meta">
        <span class="att-name" title="${escapeHtml(att.filename)}">${escapeHtml(att.filename)}</span>
        <span class="att-size">${escapeHtml(subInfo)}${att.notice ? " · ⚠️" : ""}</span>
      </div>
      <button type="button" class="att-remove" title="Remove">×</button>
    `;
    chip.querySelector(".att-remove").addEventListener("click", () => {
      state.pendingAttachments.splice(idx, 1);
      renderPendingAttachments();
    });
    bar.appendChild(chip);
  });
  updateVisionWarning();
}

async function openFileOnDesktop(opts, btnEl = null, errorTargetEl = null) {
  const payload = {};
  if (opts && opts.sessionId && opts.attachmentId) {
    payload.session_id = opts.sessionId;
    payload.attachment_id = opts.attachmentId;
  } else {
    payload.path = (opts && opts.path) || "";
    if (opts && opts.scope) payload.scope = opts.scope;
    if (opts && opts.projectId) payload.project_id = opts.projectId;
  }
  if (btnEl) btnEl.disabled = true;
  if (errorTargetEl) {
    errorTargetEl.textContent = "";
    errorTargetEl.classList.add("hidden");
  }
  try {
    const resp = await fetch("/api/files/open", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let data = {};
    try {
      data = await resp.json();
    } catch (_e) {
      data = {};
    }
    if (!resp.ok || !data.ok) {
      throw new Error(data.error || data.detail || `HTTP ${resp.status}`);
    }
    return true;
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    reportError("open-file", err);
    if (errorTargetEl) {
      errorTargetEl.textContent = `⚠️ ${msg}`;
      errorTargetEl.classList.remove("hidden");
    }
    return false;
  } finally {
    if (btnEl) btnEl.disabled = false;
  }
}

function renderMessageAttachments(container, attachments) {
  container.innerHTML = "";
  if (!attachments || !attachments.length) return;
  for (const att of attachments) {
    const card = document.createElement("div");
    card.className = "msg-att-card";
    const errEl = document.createElement("div");
    errEl.className = "render-open-error hidden";

    if (att.kind === "image" && att.url) {
      const img = document.createElement("img");
      img.className = "msg-att-img";
      img.src = att.url;
      img.alt = att.filename || "image";
      img.addEventListener("click", () => {
        openFileOnDesktop(
          { sessionId: att.session_id, attachmentId: att.id },
          null,
          errEl
        );
      });
      card.appendChild(img);
    }
    const title = document.createElement("div");
    const icon = att.kind === "image" ? "🖼️" : att.kind === "archive" ? "🗜️" : "📄";
    const meta =
      att.kind === "archive" && att.archive_file_count != null
        ? `${formatBytes(att.size_bytes)} · ${att.archive_file_count} files`
        : formatBytes(att.size_bytes);
    title.innerHTML = `<strong>${icon} ${escapeHtml(att.filename)}</strong> <span class="muted">(${escapeHtml(meta)})</span>`;
    card.appendChild(title);

    if (att.session_id && att.id) {
      const actions = document.createElement("div");
      actions.className = "msg-att-actions";
      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "render-action-btn primary";
      openBtn.textContent = t("openMediaBtn");
      openBtn.addEventListener("click", () => {
        openFileOnDesktop(
          { sessionId: att.session_id, attachmentId: att.id },
          openBtn,
          errEl
        );
      });
      actions.appendChild(openBtn);
      if (att.url) {
        const dlLink = document.createElement("a");
        dlLink.className = "render-action-btn";
        dlLink.href = att.url;
        dlLink.download = att.filename || "file";
        dlLink.textContent = t("downloadMediaBtn");
        actions.appendChild(dlLink);
      }
      card.appendChild(actions);
    }

    if (att.ocr_status === "ocr_ok") {
      const badge = document.createElement("span");
      badge.className = "att-badge-ocr";
      badge.textContent = `🔎 ${t("ocrExtractedBadge")}`;
      card.appendChild(badge);
    } else if (att.ocr_status === "skipped" || att.notice) {
      const badge = document.createElement("span");
      badge.className = "att-badge-skip";
      badge.textContent = `⚠️ ${att.notice || "Image skipped"}`;
      card.appendChild(badge);
    }

    if (att.kind === "archive" && att.archive_tree) {
      const det = document.createElement("details");
      det.className = "archive-tree-details";
      det.innerHTML = `<summary>📂 ${escapeHtml(t("archiveTreeLabel"))}</summary><pre>${escapeHtml(att.archive_tree)}</pre>`;
      card.appendChild(det);
    }
    card.appendChild(errEl);
    container.appendChild(card);
  }
}

async function stageFiles(fileList) {
  const files = Array.from(fileList || []).filter(Boolean);
  if (!files.length) return;
  const form = new FormData();
  for (const f of files) {
    form.append("files", f, f.name || `pasted-${Date.now()}.png`);
  }
  if (state.currentSessionId) {
    form.append("session_id", state.currentSessionId);
  }
  try {
    const res = await fetch("/api/attachments/upload", {
      method: "POST",
      body: form,
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
      throw new Error(errBody.detail || `Upload failed (HTTP ${res.status})`);
    }
    const data = await res.json();
    if (!state.currentSessionId && data.session_id) {
      state.currentSessionId = data.session_id;
      rememberActiveSession(data.session_id);
    }
    for (const att of data.attachments || []) {
      state.pendingAttachments.push(att);
    }
    renderPendingAttachments();
    if (state.debugMode) {
      pushDebugEntry("INFO", "attach", `Uploaded ${files.length} file(s)`, {
        attachments: (data.attachments || []).map((a) => ({
          filename: a.filename,
          kind: a.kind,
          size: a.size_bytes,
          archive_files: a.archive_file_count,
          notice: a.notice,
        })),
      });
    }
  } catch (err) {
    reportError("attach-upload", err);
    appendMessageElement("error", `Attachment upload failed: ${err.message}`);
  }
}

/* ---------- Chat & Agent Streaming ---------- */
function renderChatMessages() {
  const box = $("chatMessages");
  if (!box) return;
  if (!state.messages.length) {
    const folder = state.activeProject ? state.activeProject.path : t("noActiveProjectLabel");
    box.innerHTML = `
      <div class="welcome-card">
        <h1>${escapeHtml(t("welcomeTitle"))}</h1>
        <div class="active-folder-pill">${escapeHtml(t("activeFolderPrefix"))} ${escapeHtml(folder)}</div>
        <p>${escapeHtml(t("welcomeDesc"))}</p>
        <div class="quick-prompts">
          <button type="button" class="chip" data-prompt="${escapeHtml(t("chipInspectFilesPrompt"))}">${escapeHtml(t("chipInspectFiles"))}</button>
          <button type="button" class="chip chip-accent" data-action="what-kenny-can-do">${escapeHtml(t("chipWhatKennyCanDo"))}</button>
        </div>
      </div>
    `;
    box.querySelectorAll(".chip[data-prompt]").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("chatInput").value = chip.dataset.prompt || "";
        handleSendChat();
      });
    });
    const capBtn = box.querySelector('[data-action="what-kenny-can-do"]');
    if (capBtn) {
      capBtn.addEventListener("click", openCapabilitiesModal);
    }
    return;
  }

  box.innerHTML = "";
  for (const m of state.messages) {
    const label = m.role === "user" ? t("youLabel") : m.role === "error" ? "Error" : "Kenny";
    const el = appendMessageElement(
      m.role,
      m.content,
      m.tool_events || [],
      label,
      m.attachments || [],
      { applyTargetPath: m.apply_target_path || null, blocks: m.blocks || null }
    );
    if (m.thinking) {
      const toolBox = el.querySelector(".tool-events");
      const th = document.createElement("details");
      th.className = "thinking-box";
      th.innerHTML = `<summary><span>${escapeHtml(t("thinkingLabel"))}</span></summary><pre>${escapeHtml(m.thinking)}</pre>`;
      toolBox.prepend(th);
    }
    if (m.role === "assistant" && m.run_summary && Number(m.run_summary.files_count) > 0) {
      attachRunChangesBar(el, m.run_summary);
    }
  }
  scrollChatToBottomIfSticky(box, true);
}

const CHAT_SCROLL_BOTTOM_THRESHOLD_PX = 100;

function isChatNearBottom(box) {
  if (!box) return true;
  return box.scrollHeight - box.scrollTop - box.clientHeight <= CHAT_SCROLL_BOTTOM_THRESHOLD_PX;
}

function scrollChatToBottomIfSticky(box, force = false) {
  if (!box) return;
  if (force) {
    state.chatAutoScroll = true;
    box.scrollTop = box.scrollHeight;
    state.chatLastScrollTop = box.scrollTop;
    return;
  }
  if (state.chatAutoScroll) {
    box.scrollTop = box.scrollHeight;
    state.chatLastScrollTop = box.scrollTop;
  }
}

function createBlockTimeline(blocksContainer, initialStatusText = "") {
  let seq = 0;
  let statusEl = null;
  let lastNoticeEl = null;
  const blocks = [];
  const pendingTools = new Map(); // "step:tool" -> [{ block, el }]

  const clearStatus = () => {
    if (statusEl) {
      statusEl.remove();
      statusEl = null;
    }
  };

  const setStatus = (text) => {
    if (blocks.length > 0) return;
    if (!statusEl) {
      statusEl = document.createElement("div");
      statusEl.className = "msg-body msg-status-placeholder";
      blocksContainer.appendChild(statusEl);
    }
    statusEl.textContent = text;
  };

  if (initialStatusText) setStatus(initialStatusText);

  return {
    blocks,
    get bodyEl() {
      for (let i = blocks.length - 1; i >= 0; i--) {
        if (blocks[i].type === "text" && blocks[i]._el) return blocks[i]._el;
      }
      return statusEl || blocksContainer;
    },
    setStatus,
    appendText(piece, opts = {}) {
      if (!piece) return;
      clearStatus();
      const last = blocks[blocks.length - 1];
      if (last && last.type === "text") {
        last.content += piece;
        last._el.innerHTML = renderMarkdown(last.content, opts);
      } else {
        const el = document.createElement("div");
        el.className = "msg-body";
        const blk = { type: "text", content: piece, _el: el };
        blocks.push(blk);
        el.innerHTML = renderMarkdown(piece, opts);
        blocksContainer.appendChild(el);
      }
    },
    reRenderLastText(opts = {}) {
      for (let i = blocks.length - 1; i >= 0; i--) {
        if (blocks[i].type === "text" && blocks[i]._el) {
          blocks[i]._el.innerHTML = renderMarkdown(blocks[i].content, opts);
          return;
        }
      }
    },
    upsertTool(ev) {
      clearStatus();
      const key = `${ev.step ?? ""}:${ev.tool ?? ""}`;
      if (ev.type === "tool_start") {
        seq += 1;
        const card = createToolCardElement(ev);
        const blk = {
          type: "tool",
          id: `tool-${seq}`,
          step: ev.step,
          tool: ev.tool,
          status: "running",
          start_ev: ev,
          result_ev: null,
          _el: card,
        };
        blocks.push(blk);
        blocksContainer.appendChild(card);
        if (!pendingTools.has(key)) pendingTools.set(key, []);
        pendingTools.get(key).push({ block: blk, el: card });
        return card;
      }
      if (ev.type === "tool_result") {
        const queue = pendingTools.get(key);
        const match = queue && queue.length ? queue.pop() : null;
        const outOk = Boolean((ev.output || {}).ok);
        if (match) {
          match.block.result_ev = ev;
          match.block.status = outOk ? "done" : "error";
          populateToolResultCard(match.el, ev, blocksContainer);
          return match.el;
        }
        seq += 1;
        const card = document.createElement("details");
        populateToolResultCard(card, ev, blocksContainer, true);
        const blk = {
          type: "tool",
          id: `tool-${seq}`,
          step: ev.step,
          tool: ev.tool,
          status: outOk ? "done" : "error",
          start_ev: null,
          result_ev: ev,
          _el: card,
        };
        blocks.push(blk);
        blocksContainer.appendChild(card);
        return card;
      }
      return null;
    },
    appendApproval(ev) {
      clearStatus();
      const card = buildTerminalConfirmCard(ev);
      const blk = {
        type: "approval",
        id: String(ev.approval_id || ""),
        event: ev,
        status: "pending",
        _el: card,
      };
      blocks.push(blk);
      blocksContainer.appendChild(card);
      return card;
    },
    appendNotice(ev) {
      clearStatus();
      const rawMsg = String(
        ev.message ||
          "Встановлена вами модель не відповідає або перевантажена — підбираємо підходящу..."
      );
      const formattedMsg = escapeHtml(rawMsg).replace(/`([^`]+)`/g, "<code>$1</code>");
      if (ev.status === "resolved" && lastNoticeEl) {
        lastNoticeEl.classList.add("is-resolved");
        lastNoticeEl.innerHTML = `<span class="fallback-warning-icon">${uiIconHtml("warning")}</span><span class="fallback-warning-text">${formattedMsg}</span>`;
        return lastNoticeEl;
      }
      const bannerEl = document.createElement("div");
      bannerEl.className = "fallback-warning-banner" + (ev.status === "resolved" ? " is-resolved" : "");
      bannerEl.innerHTML = `<span class="fallback-warning-icon">${uiIconHtml("warning")}</span><span class="fallback-warning-text">${formattedMsg}</span>`;
      blocks.push({ type: "notice", message: rawMsg, status: ev.status || "switching", _el: bannerEl });
      blocksContainer.appendChild(bannerEl);
      lastNoticeEl = bannerEl;
      return bannerEl;
    },
    appendError(errMsg) {
      clearStatus();
      const el = document.createElement("div");
      el.className = "msg-body";
      el.innerHTML = renderMarkdown(errMsg);
      blocks.push({ type: "text", content: errMsg, _el: el });
      blocksContainer.appendChild(el);
      return el;
    },
    serialize() {
      return blocks.map((b) => {
        const { _el, ...rest } = b;
        return rest;
      });
    },
  };
}

function appendMessageElement(role, content, toolEvents = [], label = "", attachments = [], opts = {}) {
  const box = $("chatMessages");
  const welcome = box.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.innerHTML = `
    <div class="msg-header"><span>${escapeHtml(label || role)}</span></div>
    <div class="msg-attachments"></div>
    <div class="tool-events"></div>
    <div class="msg-blocks"></div>
  `;

  const attBox = el.querySelector(".msg-attachments");
  renderMessageAttachments(attBox, attachments);
  const blocksBox = el.querySelector(".msg-blocks");
  const toolBox = el.querySelector(".tool-events");

  if (Array.isArray(opts.blocks) && opts.blocks.length > 0) {
    // Render interleaved chronological blocks strictly in saved order
    const tl = createBlockTimeline(blocksBox);
    for (const blk of opts.blocks) {
      if (!blk || typeof blk !== "object") continue;
      if (blk.type === "text" && blk.content) {
        tl.appendText(String(blk.content), opts);
      } else if (blk.type === "tool") {
        if (blk.start_ev) tl.upsertTool(blk.start_ev);
        if (blk.result_ev) tl.upsertTool(blk.result_ev);
      } else if (blk.type === "approval" && blk.event) {
        const card = tl.appendApproval(blk.event);
        if (blk.status === "approved" || blk.status === "denied") {
          card.classList.add(blk.status);
          const rb = card.querySelector(".term-confirm-run-btn");
          const db = card.querySelector(".term-confirm-deny-btn");
          if (rb) rb.remove();
          if (db) db.remove();
          const st = card.querySelector(".term-confirm-status");
          if (st) st.textContent = blk.status === "approved" ? `✅ ${t("termConfirmApproved")}` : `✖ ${t("termConfirmDenied")}`;
        }
      } else if (blk.type === "notice" && blk.message) {
        tl.appendNotice(blk);
      }
    }
  } else {
    // Legacy fallback for older saved messages (without blocks) or live initial placeholder
    for (const ev of toolEvents) addToolCard(toolBox, ev);
    if (content) {
      const bodyEl = document.createElement("div");
      bodyEl.className = "msg-body";
      bodyEl.innerHTML = renderMarkdown(content, opts);
      blocksBox.appendChild(bodyEl);
    }
  }
  box.appendChild(el);
  scrollChatToBottomIfSticky(box, Boolean(opts.forceScroll));
  return el;
}

function buildRenderPreviewCard(res, renderKey) {
  const card = document.createElement("div");
  card.className = "render-preview-card";
  card.dataset.renderKey = renderKey || "";

  const fmt = String(res.format || "").toLowerCase();
  const isImage = ["png", "jpg", "jpeg", "webp", "gif"].includes(fmt);
  const badgeClass =
    fmt === "pdf"
      ? "badge-pdf"
      : ["docx", "xlsx", "pptx", "vsdx"].includes(fmt)
      ? `badge-${fmt}`
      : "";
  const fmtUpper = (fmt || "FILE").toUpperCase();
  const filename = String(res.filename || res.relative_path || "output");
  const activePid = state.activeProject ? state.activeProject.id : "";
  const isOutputsScope = String(res.preview_url || "").includes("scope=outputs");
  const pidParam = activePid && !isOutputsScope ? `&project_id=${encodeURIComponent(activePid)}` : "";
  const previewUrl = `${res.preview_url}${pidParam}`;
  const downloadUrl = `${res.download_url || `${res.preview_url}&download=1`}${pidParam}`;
  const cacheUrl = `${previewUrl}&_t=${Date.now()}`;
  let openRelPath = String(res.relative_path || "").trim();
  if (!openRelPath && res.preview_url) {
    try {
      const parsed = new URL(res.preview_url, window.location.origin);
      openRelPath = String(parsed.searchParams.get("path") || "").trim();
    } catch (_e) {
      openRelPath = "";
    }
  }
  if (!openRelPath) openRelPath = filename;
  const openOpts = {
    path: openRelPath,
    scope: isOutputsScope ? "outputs" : "workspace",
    projectId: !isOutputsScope ? activePid : "",
  };

  const dimLabel = res.page_format
    ? String(res.page_format)
    : res.width && res.height
    ? `${res.width}×${res.height}`
    : "";
  const sizeVal = res.size_bytes != null ? res.size_bytes : (res.bytes_written || 0);
  const subParts = [dimLabel, formatBytes(sizeVal)].filter(Boolean).join(" · ");

  const imgHtml = !isImage
    ? ""
    : `<a class="render-preview-img-link" href="#" title="${escapeHtml(filename)}">
         <img class="render-preview-img" src="${escapeHtml(cacheUrl)}" alt="${escapeHtml(filename)}" loading="lazy" />
       </a>`;

  card.innerHTML = `
    ${imgHtml}
    <div class="render-preview-footer">
      <div class="render-preview-meta">
        <span class="render-preview-badge ${badgeClass}">${escapeHtml(fmtUpper)}</span>
        <div class="render-preview-info">
          <span class="render-preview-name" title="${escapeHtml(res.relative_path || filename)}">${escapeHtml(filename)}</span>
          <span class="render-preview-sub">${escapeHtml(subParts)}</span>
        </div>
      </div>
      <div class="render-preview-actions">
        <button type="button" class="render-action-btn primary render-open-btn">${escapeHtml(t("openMediaBtn"))}</button>
        <a class="render-action-btn" href="${escapeHtml(downloadUrl)}" download="${escapeHtml(filename)}">${escapeHtml(t("downloadMediaBtn"))}</a>
      </div>
    </div>
    <div class="render-open-error hidden"></div>
  `;

  const openBtn = card.querySelector(".render-open-btn");
  const errEl = card.querySelector(".render-open-error");
  if (openBtn) {
    openBtn.addEventListener("click", () => openFileOnDesktop(openOpts, openBtn, errEl));
  }
  const imgLink = card.querySelector(".render-preview-img-link");
  if (imgLink) {
    imgLink.addEventListener("click", (ev) => {
      ev.preventDefault();
      openFileOnDesktop(openOpts, null, errEl);
    });
  }
  return card;
}

function buildTerminalConfirmCard(ev) {
  const card = document.createElement("div");
  card.className = "term-confirm-card";
  const aid = String(ev.approval_id || "");
  card.dataset.approvalId = aid;

  const isBrowserConfirm = ev.shell === "browser";
  const isSshConfirm = ev.shell === "ssh";
  const confirmTitle = isBrowserConfirm
    ? t("browserConfirmTitle")
    : isSshConfirm
    ? t("sshConfirmTitle")
    : t("termConfirmTitle");
  const confirmIcon = isBrowserConfirm ? "🌐" : isSshConfirm ? "🖥️" : "🛡️";
  const metaLabel = isBrowserConfirm
    ? "Playwright"
    : isSshConfirm
    ? `${ev.host || "ssh"}${ev.remote_cwd || ev.cwd ? ` · ${ev.remote_cwd || ev.cwd}` : ""}`
    : `CWD: ${ev.cwd || ""}`;
  card.innerHTML = `
    <div class="term-confirm-header">
      <span class="term-confirm-title">${confirmIcon} ${escapeHtml(confirmTitle)}</span>
      <span class="term-confirm-cwd">${escapeHtml(metaLabel)}</span>
    </div>
    <pre class="term-confirm-cmd">${escapeHtml(ev.command || "")}</pre>
    <div class="term-confirm-actions">
      <button type="button" class="btn btn-primary btn-xs term-confirm-run-btn">${escapeHtml(t("termConfirmRunBtn"))}</button>
      <button type="button" class="btn btn-danger btn-xs term-confirm-deny-btn">${escapeHtml(t("termConfirmDenyBtn"))}</button>
      <span class="term-confirm-status"></span>
    </div>
  `;

  const runBtn = card.querySelector(".term-confirm-run-btn");
  const denyBtn = card.querySelector(".term-confirm-deny-btn");
  const statusEl = card.querySelector(".term-confirm-status");

  const submitDecision = async (approved) => {
    runBtn.disabled = true;
    denyBtn.disabled = true;
    try {
      const resp = await fetch("/api/terminal/confirm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approval_id: aid, approved: Boolean(approved) }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
      }
      card.classList.add(approved ? "approved" : "denied");
      runBtn.remove();
      denyBtn.remove();
      statusEl.textContent = approved ? `✅ ${t("termConfirmApproved")}` : `✖ ${t("termConfirmDenied")}`;
    } catch (err) {
      reportError("terminal-confirm", err);
      statusEl.textContent = `⚠️ ${err.message}`;
      runBtn.disabled = false;
      denyBtn.disabled = false;
    }
  };

  runBtn.addEventListener("click", () => submitDecision(true));
  denyBtn.addEventListener("click", () => submitDecision(false));
  return card;
}

function buildMegaDeleteConfirmCard(res, confirmKey) {
  const card = document.createElement("div");
  card.className = "mega-confirm-card";
  card.dataset.confirmKey = confirmKey || "";
  const cid = String(res.confirmation_id || "");
  const remotePath = String(res.remote_path || "");

  card.innerHTML = `
    <div class="mega-confirm-title">⚠️ ${escapeHtml(t("megaConfirmDeleteTitle"))}</div>
    <code class="mega-confirm-path">${escapeHtml(remotePath)}</code>
    <div class="mega-confirm-actions">
      <button type="button" class="btn btn-danger btn-xs mega-confirm-yes-btn">${escapeHtml(t("megaConfirmDeleteBtn"))}</button>
      <button type="button" class="btn btn-ghost btn-xs mega-confirm-no-btn">${escapeHtml(t("megaCancelDeleteBtn"))}</button>
      <span class="mega-confirm-status"></span>
    </div>
  `;

  const yesBtn = card.querySelector(".mega-confirm-yes-btn");
  const noBtn = card.querySelector(".mega-confirm-no-btn");
  const statusEl = card.querySelector(".mega-confirm-status");

  yesBtn.addEventListener("click", async () => {
    yesBtn.disabled = true;
    noBtn.disabled = true;
    statusEl.textContent = "⏳…";
    try {
      const resp = await fetch("/api/mega/delete/confirm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirmation_id: cid, remote_path: remotePath, cancel: false }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
      }
      card.classList.add("confirmed");
      yesBtn.remove();
      noBtn.remove();
      statusEl.textContent = `✅ ${t("megaDeletedDone")}`;
      loadMegaQuota().catch((err) => reportError("mega-quota", err));
    } catch (err) {
      reportError("mega-delete-confirm", err);
      statusEl.textContent = `⚠️ ${err.message}`;
      yesBtn.disabled = false;
      noBtn.disabled = false;
    }
  });

  noBtn.addEventListener("click", async () => {
    yesBtn.disabled = true;
    noBtn.disabled = true;
    try {
      await fetch("/api/mega/delete/confirm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirmation_id: cid, remote_path: remotePath, cancel: true }),
      });
    } catch (err) {
      reportError("mega-delete-cancel", err);
    }
    card.classList.add("cancelled");
    yesBtn.remove();
    noBtn.remove();
    statusEl.textContent = t("megaDeleteCancelled");
  });

  return card;
}

function wireToolCardCopyButton(card, fullOutput) {
  const btn = card.querySelector(".tool-copy-btn");
  if (!btn) return;
  card.dataset.rawOutput = String(fullOutput ?? "");
  btn.addEventListener("click", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    const ok = await copyTextToClipboard(String(card.dataset.rawOutput || ""));
    if (ok) {
      btn.classList.add("copied");
      btn.textContent = t("toolCopiedBtn");
      setTimeout(() => {
        btn.classList.remove("copied");
        btn.textContent = t("toolCopyBtn");
      }, 1800);
    }
  });
}

function createToolCardElement(ev) {
  const details = document.createElement("details");
  details.className = "tool-card";
  details.dataset.step = String(ev.step || "");
  details.dataset.tool = String(ev.tool || "");
  details.open = false;
  const cmdPreview =
    ev.tool === "run_windows_terminal" && ev.args && ev.args.command
      ? `: ${String(ev.args.command).slice(0, 60)}`
      : ev.tool === "ssh_run" && ev.args && ev.args.cmd
      ? ` (${ev.args.host || "ssh"}): ${String(ev.args.cmd).slice(0, 60)}`
      : "";
  const rawArgs =
    ev.tool === "ssh_run" && ev.args
      ? `Host: ${ev.args.host || ""}\nCWD: ${ev.args.cwd || "~"}\n> ${ev.args.cmd || ""}`
      : JSON.stringify(ev.args, null, 2);
  details.innerHTML = `
    <summary>
      <span class="tool-card-summary-main">⏳ ${escapeHtml(t("toolRunning"))} ${escapeHtml(ev.tool)}${escapeHtml(cmdPreview)}…</span>
      <button type="button" class="tool-copy-btn" title="Copy full output">${escapeHtml(t("toolCopyBtn"))}</button>
    </summary>
    <pre>${escapeHtml(rawArgs)}</pre>
  `;
  wireToolCardCopyButton(details, rawArgs);
  return details;
}

function populateToolResultCard(card, ev, container, shouldAppend = false) {
  const out = ev.output || {};
  const ok = Boolean(out.ok);
  const res = out.result || {};
  let iconHtml = ok ? uiIconHtml("done") : uiIconHtml("warning");
  let title = `${ev.tool}`;
  let detailText = "";

  if (ev.tool === "ssh_run" && res.command !== undefined) {
    const shortCmd = String(res.command).slice(0, 60) + (String(res.command).length > 60 ? "…" : "");
    iconHtml = ok ? uiIconHtml("done") : uiIconHtml("warning");
    title = `SSH ${res.host || ""}: ${shortCmd} (exit ${res.exit_code} · ${res.duration_ms}ms)`;
    detailText = `Host: ${res.host || ""}\nCWD: ${res.cwd || ""}\n> ${res.command}\n\n${res.stdout || ""}${res.stderr ? "\nSTDERR:\n" + res.stderr : ""}`.trim();
  } else if (ev.tool === "ssh_run" && (out.blocked || out.denied)) {
    iconHtml = uiIconHtml(out.blocked ? "error" : "warning");
    title = `ssh_run: ${String(out.error || "Blocked/Denied").slice(0, 90)}`;
    detailText = `${out.host ? `Host: ${out.host}\n` : ""}${out.cwd ? `CWD: ${out.cwd}\n` : ""}${out.command ? `> ${out.command}\n\n` : ""}${out.error || ""}`.trim();
  } else if (ev.tool === "run_windows_terminal" && res.command !== undefined) {
    const shortCmd = String(res.command).slice(0, 60) + (String(res.command).length > 60 ? "…" : "");
    iconHtml = ok ? uiIconHtml("done") : uiIconHtml("warning");
    title = `${res.shell === "cmd" ? "CMD" : "PowerShell"}: ${shortCmd} (exit ${res.exit_code} · ${res.duration_ms}ms)`;
    detailText = `CWD: ${res.cwd}\n> ${res.command}\n\n${res.stdout || ""}${res.stderr ? "\nSTDERR:\n" + res.stderr : ""}`.trim();
  } else if (ev.tool === "run_windows_terminal" && (out.blocked || out.denied)) {
    iconHtml = uiIconHtml(out.blocked ? "error" : "warning");
    title = `${ev.tool}: ${String(out.error || "Blocked/Denied").slice(0, 90)}`;
    detailText = `${out.command ? `> ${out.command}\n\n` : ""}${out.error || ""}`.trim();
  } else if (ev.tool === "read_office") {
    if (ok && res.filename) {
      iconHtml = uiIconHtml("file");
      title = `${ev.tool}: ${res.filename} (${String(res.format || "").toUpperCase()} · ${formatBytes(res.size_bytes || 0)})`;
      detailText = res.markdown || JSON.stringify(res, null, 2);
    } else {
      iconHtml = uiIconHtml("warning");
      title = `${ev.tool}: ${String(out.error || "Read failed").slice(0, 90)}`;
      detailText = out.error || JSON.stringify(res, null, 2);
    }
  } else if (ev.tool === "create_office") {
    if (ok && res.filename) {
      const fmtUpper = String(res.format || "").toUpperCase();
      iconHtml = uiIconHtml("file");
      title = `${ev.tool}: ${res.filename} (${fmtUpper} · ${formatBytes(res.size_bytes || 0)})`;
      detailText = JSON.stringify(res, null, 2);
    } else {
      iconHtml = uiIconHtml("warning");
      title = `${ev.tool}: ${String(out.error || "Create failed").split("\n")[0].slice(0, 95)}`;
      detailText = out.error || JSON.stringify(res, null, 2);
    }
  } else if (ev.tool === "read_workspace_file" && res.path) {
    iconHtml = ok ? uiIconHtml("file") : uiIconHtml("warning");
    title = `${ev.tool}: ${res.path}`;
    detailText = res.content || out.error || "";
  } else if (ev.tool === "edit_workspace_file") {
    if (ok && res.path) {
      const pc = res.patches_applied || 0;
      iconHtml = uiIconHtml("file");
      title = `${ev.tool}: ${res.path} (${pc} patch${pc === 1 ? "" : "es"} applied · ${res.bytes_written || 0} B)`;
      detailText = JSON.stringify(res, null, 2);
    } else {
      const shortErr = String(out.error || "Patch failed").split("\n")[0].slice(0, 90);
      iconHtml = uiIconHtml("warning");
      title = `${ev.tool}: ${shortErr}`;
      detailText = out.error || JSON.stringify(res, null, 2);
    }
  } else if (ev.tool === "write_workspace_file" && res.path) {
    iconHtml = ok ? uiIconHtml("file") : uiIconHtml("warning");
    title = `${ev.tool}: ${res.path} (${res.bytes_written || 0} B)`;
    detailText = JSON.stringify(res, null, 2);
  } else if (ev.tool === "render_html") {
    if (ok && res.filename) {
      const fmtUpper = String(res.format || "").toUpperCase();
      const dimLabel = res.page_format
        ? res.page_format
        : res.width && res.height
        ? `${res.width}×${res.height}`
        : "";
      const metaParts = [fmtUpper, dimLabel, formatBytes(res.bytes_written || 0), res.duration_ms ? `${res.duration_ms}ms` : ""]
        .filter(Boolean)
        .join(" · ");
      iconHtml = uiIconHtml("file");
      title = `${ev.tool}: ${res.filename} (${metaParts})`;
      detailText = JSON.stringify(res, null, 2);
    } else {
      const shortErr = String(out.error || "HTML render failed").split("\n")[0].slice(0, 95);
      iconHtml = uiIconHtml("warning");
      title = `${ev.tool}: ${shortErr}`;
      detailText = out.error || JSON.stringify(res, null, 2);
    }
  } else if (ev.tool === "mega_delete") {
    iconHtml = uiIconHtml("warning");
    if (ok && res.requires_confirmation && res.remote_path) {
      title = `${ev.tool}: ${res.remote_path} (awaiting manual confirmation)`;
      detailText = JSON.stringify(res, null, 2);
    } else {
      title = `${ev.tool}: ${out.error || "Delete proposal failed"}`;
      detailText = out.error || JSON.stringify(res, null, 2);
    }
  } else if (ev.tool === "mega_list" || ev.tool === "mega_get" || ev.tool === "mega_put") {
    const rp = res.remote_path || "";
    iconHtml = ok ? "" : uiIconHtml("warning");
    title = `${ok ? "☁️ " : ""}${ev.tool}${rp ? `: ${rp}` : ""}`;
    detailText = out.error ? out.error : JSON.stringify(res, null, 2);
  } else if (ev.tool === "list_workspace_files" && res.entries) {
    iconHtml = ok ? uiIconHtml("folder") : uiIconHtml("warning");
    title = `${ev.tool}: ${res.path} (${res.entries.length})`;
    detailText = res.entries.map((e) => `${e.type === "dir" ? "[DIR]" : "     "} ${e.name}`).join("\n");
  } else if (String(ev.tool || "").startsWith("browser_")) {
    iconHtml = ok ? uiIconHtml("ethernet") : uiIconHtml("warning");
    const urlShort = res.url ? String(res.url).slice(0, 60) : "";
    title = ok
      ? `${ev.tool}${urlShort ? `: ${urlShort}` : ""} (${res.element_count ?? 0} refs)`
      : `${ev.tool}: ${String(out.error || "Browser failed").split("\n")[0].slice(0, 90)}`;
    detailText = ok ? (res.snapshot || JSON.stringify(res, null, 2)) : (out.error || JSON.stringify(res, null, 2));
  } else {
    detailText = out.error ? out.error : JSON.stringify(res, null, 2);
  }

  card.className = "tool-card";
  card.dataset.step = String(ev.step || "");
  card.dataset.tool = String(ev.tool || "");
  card.open = false;
  card.innerHTML = `
    <summary>
      <span class="tool-card-summary-main">▸ ${iconHtml}<span>${escapeHtml(title)}</span></span>
      <button type="button" class="tool-copy-btn" title="Copy full output">${escapeHtml(t("toolCopyBtn"))}</button>
    </summary>
    <pre>${escapeHtml(detailText)}</pre>
  `;
  wireToolCardCopyButton(card, detailText);
  if (shouldAppend && container) container.appendChild(card);

  if ((ev.tool === "render_html" || ev.tool === "create_office") && ok && res.preview_url && container) {
    const renderKey = `${ev.step || ""}:${ev.tool}:${res.relative_path || res.filename || ""}`;
    const prevPreview = container.querySelector(`.render-preview-card[data-render-key="${CSS.escape(renderKey)}"]`);
    if (prevPreview) prevPreview.remove();
    const previewEl = buildRenderPreviewCard(res, renderKey);
    card.insertAdjacentElement("afterend", previewEl);
  } else if (ev.tool === "mega_delete" && ok && res.requires_confirmation && res.confirmation_id && container) {
    const confirmKey = `${ev.step || ""}:${res.confirmation_id}`;
    const prevConf = container.querySelector(`.mega-confirm-card[data-confirm-key="${CSS.escape(confirmKey)}"]`);
    if (prevConf) prevConf.remove();
    const confEl = buildMegaDeleteConfirmCard(res, confirmKey);
    card.insertAdjacentElement("afterend", confEl);
  }
}

function addToolCard(container, ev) {
  if (ev.type === "tool_result") {
    const searchRoot = container.closest(".msg") || container;
    const existing = searchRoot.querySelector(`.tool-card[data-step="${ev.step}"][data-tool="${ev.tool}"]`);
    const card = existing || document.createElement("details");
    populateToolResultCard(card, ev, container, !existing);
    return;
  }
  if (ev.type === "tool_start") {
    container.appendChild(createToolCardElement(ev));
  }
}

function deduplicateClientOverlap(accumulated, chunk) {
  if (!accumulated || !chunk) return chunk || "";
  const accLines = accumulated.split("\n");
  const chkLines = chunk.split("\n");
  const maxLines = Math.min(3, accLines.length, chkLines.length);
  for (let k = maxLines; k >= 1; k--) {
    const aTail = accLines.slice(-k).map((l) => l.trim());
    const cHead = chkLines.slice(0, k).map((l) => l.trim());
    if (aTail.some(Boolean) && aTail.every((v, i) => v === cHead[i])) {
      return chkLines.slice(k).join("\n");
    }
  }
  const maxChars = Math.min(200, accumulated.length, chunk.length);
  for (let len = maxChars; len >= 12; len--) {
    if (accumulated.endsWith(chunk.slice(0, len))) {
      return chunk.slice(len);
    }
  }
  return chunk;
}

function appendContinueButton(assistantEl, msgObj, provider, model) {
  if (!assistantEl || !msgObj) return;
  const existing = assistantEl.querySelector(".msg-continue-row");
  if (existing) existing.remove();
  const row = document.createElement("div");
  row.className = "msg-continue-row";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "continue-btn";
  btn.textContent = t("continueBtn");
  btn.addEventListener("click", () => handleManualContinue(assistantEl, msgObj, provider, model, row, btn));
  row.appendChild(btn);
  assistantEl.appendChild(row);
}

async function handleManualContinue(assistantEl, msgObj, provider, model, rowEl, btnEl) {
  if (state.abortController) return;
  const blocksBox = assistantEl.querySelector(".msg-blocks");
  const contTimeline = createBlockTimeline(blocksBox);
  const activePid = state.activeProject ? state.activeProject.id : null;
  const currentContent = String(msgObj.content || "");
  const tailLines = currentContent.split("\n").slice(-25).join("\n");
  const continueTail = tailLines.length > 550 ? tailLines.slice(-550) : tailLines;

  btnEl.disabled = true;
  btnEl.textContent = t("continuingBtn");
  state.abortController = new AbortController();
  $("sendBtn").disabled = true;
  $("stopStreamBtn").classList.remove("hidden");
  updateSendButtonVisibility();

  let appended = "";
  let dedupBuf = "";
  let dedupDone = false;
  let truncatedAgain = false;
  let applyTargetPath = msgObj.apply_target_path || null;

  try {
    const payload = {
      provider,
      model,
      messages: state.messages.filter((m) => m.role === "user" || m.role === "assistant" || m.role === "system"),
      session_id: state.currentSessionId,
      project_id: activePid,
      agent_mode: state.agentMode,
      thinking_enabled: Boolean(state.thinkingEnabled),
      history_limit: provider === "local" ? state.chatHistoryLimit : state.cloudHistoryLimit,
      debug: state.debugMode,
      continue_tail: continueTail,
    };
    if (provider === "local") {
      payload.max_tokens = state.localMaxTokens;
      payload.local_params = {
        quantization: getLocalModelQuantFromId(model) || state.cardQuantOverrides[model] || state.localQuantization,
        temperature: state.localTemperature,
        top_p: state.localTopP,
        min_p: state.localMinP,
        top_k: state.localTopK,
        disable_thinking: state.localDisableThinking,
        auto_continue: state.localAutoContinue,
        max_tokens: state.localMaxTokens,
      };
    }

    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.abortController.signal,
      body: JSON.stringify(payload),
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`HTTP ${resp.status} continuing response`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const flushPiece = (piece) => {
      if (!piece) return;
      appended += piece;
      msgObj.content = currentContent + appended;
      contTimeline.appendText(piece, { applyTargetPath });
      scrollChatToBottomIfSticky($("chatMessages"));
    };

    const handleContEvent = (ev) => {
      if (ev.type === "delta") {
        const txt = ev.text || "";
        if (!dedupDone) {
          dedupBuf += txt;
          if (dedupBuf.length < 200) return;
          const cleaned = deduplicateClientOverlap(currentContent, dedupBuf);
          dedupDone = true;
          dedupBuf = "";
          flushPiece(cleaned);
        } else {
          flushPiece(txt);
        }
      } else if (ev.type === "apply_suggestion" && ev.path) {
        applyTargetPath = String(ev.path);
        msgObj.apply_target_path = applyTargetPath;
        contTimeline.reRenderLastText({ applyTargetPath });
      } else if (ev.type === "terminal_confirm_request" && ev.approval_id) {
        contTimeline.appendApproval(ev);
        scrollChatToBottomIfSticky($("chatMessages"));
        maybeShowBrowserNotification(
          "Kenny чекає підтвердження",
          `Потрібен дозвіл для: ${String(ev.command || "").slice(0, 80)}`
        );
      } else if (ev.type === "tool_start" || ev.type === "tool_result") {
        msgObj.tool_events = msgObj.tool_events || [];
        msgObj.tool_events.push(ev);
        contTimeline.upsertTool(ev);
        scrollChatToBottomIfSticky($("chatMessages"));
        if (ev.type === "tool_result") {
          loadExplorer(state.explorerRelPath).catch((err) => reportError("explorer-refresh", err));
        }
      } else if (ev.type === "truncated") {
        truncatedAgain = true;
      } else if (ev.type === "debug") {
        pushDebugEntry("DEBUG", "llm-sse", ev.stage || "continue", ev);
      } else if (ev.type === "error") {
        pushDebugEntry("ERROR", "llm-continue", ev.message || "Continue error", ev);
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;
        try {
          handleContEvent(JSON.parse(jsonStr));
        } catch (parseErr) {
          reportError("continue-sse-parse", parseErr);
        }
      }
    }
    if (!dedupDone && dedupBuf) {
      flushPiece(deduplicateClientOverlap(currentContent, dedupBuf));
    }

    rowEl.remove();
    if (truncatedAgain) {
      appendContinueButton(assistantEl, msgObj, provider, model);
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      reportError("manual-continue", err);
    }
    btnEl.disabled = false;
    btnEl.textContent = t("continueBtn");
  } finally {
    state.abortController = null;
    $("sendBtn").disabled = false;
    $("stopStreamBtn").classList.add("hidden");
    updateSendButtonVisibility();
  }
}

async function handleSendChat() {
  if (state.abortController) return;
  const userText = $("chatInput").value.trim();
  const sentAttachments = state.pendingAttachments.slice();
  if (!userText && !sentAttachments.length) return;

  const provider = $("providerSelect").value;
  const model = $("modelSelect").value || $("modelSearch").value.trim();
  if (!model) {
    appendMessageElement("error", t("selectModelError"));
    return;
  }

  $("chatInput").value = "";
  state.pendingAttachments = [];
  renderPendingAttachments();
  updateSendButtonVisibility();
  const activePid = state.activeProject ? state.activeProject.id : null;

  if (!state.currentSessionId) {
    try {
      const sRes = await fetch("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider,
          model,
          title: (userText || (sentAttachments[0] ? sentAttachments[0].filename : "New Task")).slice(0, 48),
          project_id: activePid,
        }),
      });
      const created = await sRes.json();
      state.currentSessionId = created.id;
      rememberActiveSession(created.id);
    } catch (err) {
      reportError("session-create", err);
    }
  } else {
    rememberActiveSession(state.currentSessionId);
  }

  const userMsg = { role: "user", content: userText, attachments: sentAttachments };
  state.messages.push(userMsg);
  const userEl = appendMessageElement("user", userText, [], t("youLabel"), sentAttachments, { forceScroll: true });
  const userAttBox = userEl.querySelector(".msg-attachments");

  const thinkingDisabledForTurn = !state.thinkingEnabled || (provider === "local" && state.localDisableThinking);
  const waitingLabel = thinkingDisabledForTurn ? t("generatingLabel") : t("thinkingLabel");
  const providerHeaderLabel = provider === "dual" ? "Team Work" : provider;
  const assistantEl = appendMessageElement(
    "assistant",
    "",
    [],
    `Kenny · ${providerHeaderLabel}${provider === "dual" ? "" : ` / ${model}`}`,
    [],
    { forceScroll: true }
  );
  const blocksBox = assistantEl.querySelector(".msg-blocks");
  const toolBox = assistantEl.querySelector(".tool-events");
  const timeline = createBlockTimeline(blocksBox, waitingLabel);
  const metaEl = assistantEl.querySelector(".msg-meta");
  let thinkingDetails = null;
  let thinkingPre = null;
  let thinkingText = "";

  state.abortController = new AbortController();
  $("sendBtn").disabled = true;
  $("stopStreamBtn").classList.remove("hidden");
  updateSendButtonVisibility();

  let fullText = "";
  let applyTargetPath = null;
  let runSummary = null;
  let receivedTruncated = false;
  let receivedError = false;
  let receivedDone = false;
  const collectedTools = [];

  try {
    const payload = {
      provider,
      model,
      messages: state.messages.filter((m) => m.role === "user" || m.role === "assistant" || m.role === "system"),
      attachments: sentAttachments,
      session_id: state.currentSessionId,
      project_id: activePid,
      agent_mode: state.agentMode,
      thinking_enabled: Boolean(state.thinkingEnabled),
      history_limit: provider === "local" ? state.chatHistoryLimit : state.cloudHistoryLimit,
      debug: state.debugMode,
      previous_interaction_id:
        provider === "gemini" && !state.agentMode
          ? state.previousInteractionId
          : null,
    };
    if (provider === "local") {
      payload.max_tokens = state.localMaxTokens;
      payload.local_params = {
        quantization: getLocalModelQuantFromId(model) || state.cardQuantOverrides[model] || state.localQuantization,
        temperature: state.localTemperature,
        top_p: state.localTopP,
        min_p: state.localMinP,
        top_k: state.localTopK,
        disable_thinking: state.localDisableThinking,
        auto_continue: state.localAutoContinue,
        max_tokens: state.localMaxTokens,
      };
    }

    if (state.debugMode) {
      pushDebugEntry("INFO", "llm-req", `POST /api/chat/stream (${provider}/${model})`, {
        session_id: state.currentSessionId,
        project_id: activePid,
        agent_mode: payload.agent_mode,
        max_tokens: payload.max_tokens,
        history_limit: payload.history_limit,
        disable_thinking: provider === "local" ? state.localDisableThinking : undefined,
        temperature: provider === "local" ? state.localTemperature : undefined,
        top_p: provider === "local" ? state.localTopP : undefined,
        min_p: provider === "local" ? state.localMinP : undefined,
        top_k: provider === "local" ? state.localTopK : undefined,
        message_count: payload.messages.length,
      });
    }

    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.abortController.signal,
      body: JSON.stringify(payload),
    });

    if (!resp.ok || !resp.body) {
      const errBody = await resp.text().catch((e) => {
        reportError("chat-read-err-body", e);
        return "";
      });
      throw new Error(`HTTP ${resp.status}${errBody ? ": " + errBody.slice(0, 500) : ""}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const handleEvent = (ev) => {
      if (ev.type === "session" && ev.session_id) {
        state.currentSessionId = ev.session_id;
        rememberActiveSession(ev.session_id);
        loadSessions().catch((err) => reportError("sessions-refresh", err));
      } else if (ev.type === "attachment_meta") {
        if (Array.isArray(ev.attachments)) {
          userMsg.attachments = ev.attachments;
          renderMessageAttachments(userAttBox, ev.attachments);
        }
        if (state.debugMode && ev.notices && ev.notices.length) {
          pushDebugEntry("INFO", "attach-meta", ev.notices.join(" | "), ev);
        }
      } else if (ev.type === "debug") {
        const lvl = ev.stage === "error" || ev.stage === "http_error" ? "ERROR" : ev.stage === "sse_parse_error" ? "WARNING" : "DEBUG";
        const summary = ev.error || `${ev.stage || "event"}${ev.event_type ? ` (${ev.event_type})` : ""}${ev.elapsed_ms !== undefined ? ` · ${ev.elapsed_ms}ms` : ""}`;
        pushDebugEntry(lvl, "llm-sse", summary, ev);
      } else if (ev.type === "meta_role") {
        const hdrName = provider === "dual" ? "Team Work" : provider;
        if (metaEl && ev.label) {
          metaEl.innerHTML = `${escapeHtml(`Kenny · ${hdrName}`)} <span class="role-status-pill">${escapeHtml(ev.label)}</span>`;
        }
        if (state.debugMode) {
          pushDebugEntry("INFO", "meta-role", String(ev.label || ev.role || ""), ev);
        }
      } else if (ev.type === "fallback_notice") {
        const rawMsg = String(ev.message || "");
        timeline.appendNotice(ev);
        if (ev.status === "resolved" && metaEl && ev.to_provider && ev.to_model) {
          const hdrName = provider === "dual" ? "Team Work" : ev.to_provider;
          metaEl.textContent = provider === "dual" ? `Kenny · ${hdrName} (${ev.to_provider}/${ev.to_model})` : `Kenny · ${ev.to_provider} / ${ev.to_model}`;
        }
        if (state.debugMode) {
          pushDebugEntry("WARNING", "smart-fallback", rawMsg, ev);
        }
      } else if (ev.type === "status") {
        if (!fullText && !receivedError) {
          if (ev.phase === "rate_limit" && ev.message) {
            timeline.setStatus(`⏳ ${ev.message}`);
            if (state.debugMode) {
              pushDebugEntry("INFO", "rate-limit", ev.message, ev);
            }
          } else {
            const secs = ev.elapsed_s ? ` (${ev.elapsed_s}s)` : "";
            const prefix =
              ev.phase === "downloading_engine"
                ? `⏳ ${t("localEngineDownloading")}${ev.download_percent != null ? ` ${ev.download_percent}%` : ""}`
                : ev.phase === "loading_model"
                ? `⏳ ${t("localEngineStarting")}`
                : waitingLabel;
            timeline.setStatus(`${prefix}${secs}`);
          }
        }
      } else if (ev.type === "thinking_start") {
        if (!thinkingDisabledForTurn && !fullText && !receivedError) {
          timeline.setStatus(t("thinkingLabel"));
        }
      } else if (ev.type === "thinking") {
        if (thinkingDisabledForTurn) return;
        thinkingText += ev.text || "";
        if (!thinkingDetails) {
          thinkingDetails = document.createElement("details");
          thinkingDetails.className = "thinking-box";
          thinkingDetails.innerHTML = `<summary><span>${escapeHtml(t("thinkingLabel"))}</span></summary><pre></pre>`;
          thinkingPre = thinkingDetails.querySelector("pre");
          toolBox.prepend(thinkingDetails);
        }
        if (thinkingPre) thinkingPre.textContent = thinkingText;
      } else if (ev.type === "thinking_end") {
        if (thinkingDetails) thinkingDetails.open = false;
      } else if (ev.type === "delta") {
        const piece = ev.text || "";
        fullText += piece;
        timeline.appendText(piece, { applyTargetPath });
      } else if (ev.type === "apply_suggestion" && ev.path) {
        applyTargetPath = String(ev.path);
        if (fullText) {
          timeline.reRenderLastText({ applyTargetPath });
        }
      } else if (ev.type === "terminal_confirm_request" && ev.approval_id) {
        timeline.appendApproval(ev);
        maybeShowBrowserNotification(
          "Kenny чекає підтвердження",
          `Потрібен дозвіл для: ${String(ev.command || "").slice(0, 80)}`
        );
      } else if (ev.type === "tool_start" || ev.type === "tool_result") {
        collectedTools.push(ev);
        timeline.upsertTool(ev);
        if (ev.type === "tool_result") {
          loadExplorer(state.explorerRelPath).catch((err) => reportError("explorer-refresh", err));
        }
      } else if (ev.type === "run_summary" && ev.run_summary && Number(ev.run_summary.files_count) > 0) {
        runSummary = ev.run_summary;
        attachRunChangesBar(assistantEl, runSummary);
      } else if (ev.type === "meta" && ev.interaction_id) {
        state.previousInteractionId = ev.interaction_id;
      } else if (ev.type === "truncated") {
        receivedTruncated = true;
      } else if (ev.type === "error") {
        receivedError = true;
        assistantEl.classList.remove("assistant");
        assistantEl.classList.add("error");
        if (ev.quota_exceeded) {
          assistantEl.classList.add("is-quota");
        }
        const errMsg = ev.message || "Error";
        fullText = fullText ? `${fullText}\n\n${errMsg}` : errMsg;
        timeline.appendError(errMsg);
        pushDebugEntry(ev.quota_exceeded ? "WARNING" : "ERROR", ev.quota_exceeded ? "quota-exceeded" : "llm-error", errMsg, ev);
        if (ev.quota_exceeded) {
          maybeShowBrowserNotification("Kenny — Quota Exceeded", errMsg);
        }
      } else if (ev.type === "done") {
        receivedDone = true;
        if (fullText.trim()) {
          maybeShowBrowserNotification(
            "Kenny відповів",
            fullText.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim().slice(0, 100)
          );
        }
      }
      scrollChatToBottomIfSticky($("chatMessages"));
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;
        try {
          handleEvent(JSON.parse(jsonStr));
        } catch (parseErr) {
          reportError("sse-json-parse", parseErr, { raw_line: jsonStr.slice(0, 300) });
        }
      }
    }

    // Flush any final line without trailing newline
    if (buffer.trim().startsWith("data:")) {
      const tailStr = buffer.trim().slice(5).trim();
      try {
        handleEvent(JSON.parse(tailStr));
      } catch (parseErr) {
        reportError("sse-tail-parse", parseErr, { raw_line: tailStr.slice(0, 300) });
      }
    }

    if (receivedError) {
      state.messages.push({ role: "error", content: fullText, blocks: timeline.serialize() });
    } else if (fullText.trim()) {
      const savedAssistantMsg = {
        role: "assistant",
        content: fullText,
        thinking: thinkingText || null,
        tool_events: collectedTools,
        blocks: timeline.serialize(),
        apply_target_path: applyTargetPath,
        run_summary: runSummary,
      };
      state.messages.push(savedAssistantMsg);
      if (runSummary && Number(runSummary.files_count) > 0) {
        attachRunChangesBar(assistantEl, runSummary);
      }
      if (receivedTruncated) {
        appendContinueButton(assistantEl, savedAssistantMsg, provider, model);
      }
    } else if (receivedDone && !collectedTools.length) {
      if (thinkingText) {
        if (thinkingDetails) thinkingDetails.open = true;
        const fallbackNote = "_(Model returned reasoning only — final answer was empty or truncated.)_";
        timeline.appendText(fallbackNote);
        state.messages.push({
          role: "assistant",
          content: fallbackNote,
          thinking: thinkingText,
          tool_events: collectedTools,
          blocks: timeline.serialize(),
        });
      } else {
        assistantEl.classList.remove("assistant");
        assistantEl.classList.add("error");
        const emptyMsg = "No visible reply returned. Inspect finish_reason & usage in Live Debug.";
        timeline.appendError(emptyMsg);
        state.messages.push({ role: "error", content: emptyMsg });
        pushDebugEntry("WARNING", "llm-empty", emptyMsg, {
          provider,
          model,
          reasoning_content_length: 0,
          disable_thinking: provider === "local" ? state.localDisableThinking : undefined,
          max_tokens: state.localMaxTokens,
        });
      }
    } else if (!receivedDone) {
      assistantEl.classList.remove("assistant");
      assistantEl.classList.add("error");
      const closedMsg = "Stream closed unexpectedly before completion.";
      timeline.appendError(closedMsg);
      state.messages.push({ role: "error", content: closedMsg });
      pushDebugEntry("ERROR", "llm-truncated", closedMsg, { provider, model });
    }

    loadSessions().catch((err) => reportError("sessions-refresh", err));
    if (state.debugMode) {
      fetchBackendDebugLogs();
    }
  } catch (err) {
    if (err.name === "AbortError") {
      timeline.appendText(t("stoppedByUser"));
      pushDebugEntry("WARNING", "llm-abort", "Stream aborted by user");
    } else {
      assistantEl.classList.remove("assistant");
      assistantEl.classList.add("error");
      const errMsg = `Request failed: ${err.message}`;
      timeline.appendError(errMsg);
      state.messages.push({ role: "error", content: errMsg });
      reportError("chat-stream", err, { provider, model });
    }
  } finally {
    state.abortController = null;
    $("sendBtn").disabled = false;
    $("stopStreamBtn").classList.add("hidden");
    updateSendButtonVisibility();
  }
}

/* ---------- Integrated System Terminal ---------- */
function formatShellChevron(shell) {
  if (shell === "cmd") return "CMD>";
  if (shell === "powershell") return "PS>";
  return "$";
}

async function loadTerminalInfo() {
  const res = await fetch("/api/terminal/info");
  const data = await res.json();
  $("terminalCwd").textContent = data.cwd;
  const sel = $("terminalShellSelect");
  if (sel && Array.isArray(data.available_shells) && data.available_shells.length) {
    const prev = sel.value;
    const labels = { powershell: "PowerShell", cmd: "cmd.exe", bash: "bash", sh: "sh" };
    sel.innerHTML = "";
    for (const sh of data.available_shells) {
      const opt = document.createElement("option");
      opt.value = sh;
      opt.textContent = labels[sh] || sh;
      sel.appendChild(opt);
    }
    const chosen = data.available_shells.includes(prev) ? prev : data.default_shell || data.available_shells[0];
    sel.value = chosen;
    $("termPromptChevron").textContent = formatShellChevron(chosen);
  }
}

function appendTerminalOutput(entry) {
  state.lastTerminalEntry = entry;
  const box = $("terminalOutput");
  const div = document.createElement("div");
  div.className = "term-entry";
  const prefix =
    entry.shell === "cmd"
      ? `${entry.cwd}>`
      : entry.shell === "powershell"
      ? `PS ${entry.cwd}>`
      : `${entry.cwd} $`;
  div.innerHTML = `
    <div>
      <span class="term-cmd">${escapeHtml(prefix)} ${escapeHtml(entry.command)}</span>
      <span class="term-meta">exit=${entry.exit_code} · ${entry.duration_ms}ms</span>
    </div>
    ${entry.stdout ? `<pre class="term-stdout">${escapeHtml(entry.stdout)}</pre>` : ""}
    ${entry.stderr ? `<pre class="term-stderr">${escapeHtml(entry.stderr)}</pre>` : ""}
  `;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

async function runTerminalCommand() {
  const cmd = $("terminalCmdInput").value.trim();
  if (!cmd) return;
  const shell = $("terminalShellSelect").value;
  $("terminalCmdInput").value = "";
  state.terminalHistory.push(cmd);
  state.terminalHistoryIndex = state.terminalHistory.length;
  $("runTermBtn").disabled = true;

  try {
    const res = await fetch("/api/terminal/exec", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command: cmd, shell, timeout: 30 }),
    });
    const entry = await res.json();
    $("terminalCwd").textContent = entry.cwd;
    appendTerminalOutput(entry);
    loadExplorer(state.explorerRelPath).catch((err) => reportError("explorer-refresh", err));
  } catch (err) {
    reportError("terminal-exec", err);
    appendTerminalOutput({
      command: cmd,
      shell,
      cwd: $("terminalCwd").textContent,
      exit_code: -1,
      stdout: "",
      stderr: String(err),
      duration_ms: 0,
    });
  } finally {
    $("runTermBtn").disabled = false;
    $("terminalCmdInput").focus();
  }
}

/* ---------- Local Models (Quantization + Front-Panel Sampling + Strict Allowlist) ---------- */
function syncSamplingInputsFromState() {
  if ($("localQuantSelect")) $("localQuantSelect").value = state.localQuantization;
  syncInferenceControls();
}

function renderLocalRuntimeStatus() {
  const pill = $("localRuntimePill");
  const banner = $("localRuntimeBanner");
  const bannerText = $("localRuntimeBannerText");
  const rt = state.localRuntime;
  if (!rt) return;

  let text = "";
  let ok = false;
  if (rt.running && rt.port) {
    ok = true;
    const modelPart = rt.loaded_model ? ` · ${rt.loaded_model}` : "";
    const cudaPart = rt.cuda ? ` · ${rt.cuda}` : "";
    text = `● ${t("localEngineRunning")} :${rt.port}${cudaPart}${modelPart}`;
  } else if (rt.state === "downloading") {
    const pct = rt.download && rt.download.percent != null ? ` ${rt.download.percent}%` : "";
    text = `⏳ ${t("localEngineDownloading")}${pct}`;
  } else if (rt.state === "starting") {
    text = `⏳ ${t("localEngineStarting")}`;
  } else if (rt.binary_installed) {
    ok = true;
    const meta = [rt.cuda, rt.version, rt.n_ctx ? `ctx ${rt.n_ctx}` : ""].filter(Boolean).join(" · ");
    text = `● ${t("localEngineReady")}${meta ? ` (${meta})` : ""}`;
  } else if (rt.error) {
    text = `⚠ ${t("localEngineUnavailable")} — ${rt.error}`;
  } else {
    ok = true;
    text = `● ${t("localEngineAutoSetup")}`;
  }

  if (pill) {
    pill.textContent = text;
    pill.className = `runtime-badge ${ok ? "runtime-ok" : "runtime-off"}`;
    pill.title = rt.base_url ? `${text} (${rt.base_url})` : (rt.bin_dir ? `${text} · ${rt.bin_dir}` : text);
  }
  if (banner && bannerText) {
    bannerText.textContent = text;
    banner.className = `runtime-banner ${ok ? "runtime-ok" : "runtime-off"}`;
  }
}

async function loadLocalRuntimeStatus() {
  try {
    const res = await fetch("/api/local-runtime/status");
    if (!res.ok) throw new Error(`HTTP ${res.status} checking local runtime`);
    state.localRuntime = await res.json();
    renderLocalRuntimeStatus();
    if (state.debugMode) {
      const rt = state.localRuntime;
      const summary = rt.running
        ? `Managed llama-server.exe running on port ${rt.port} (${rt.loaded_model || rt.cuda})`
        : rt.binary_installed
        ? `Managed llama-server.exe installed (${rt.version || ""}, ${rt.cuda || ""})`
        : `Managed llama-server.exe state=${rt.state}${rt.error ? ` error=${rt.error}` : ""}`;
      pushDebugEntry(rt.error ? "WARNING" : "INFO", "local-runtime", summary, rt);
    }
  } catch (err) {
    reportError("local-runtime-status", err);
  }
}

async function saveLocalParams() {
  state.localQuantization = $("localQuantSelect").value;
  syncSamplingInputsFromState();

  await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      local_quantization: state.localQuantization,
      local_temperature: state.localTemperature,
      local_top_p: state.localTopP,
      local_min_p: state.localMinP,
      local_top_k: state.localTopK,
      local_auto_continue: state.localAutoContinue,
    }),
  });
  $("localParamsMsg").textContent = t("localParamsSaved");
  setTimeout(() => ($("localParamsMsg").textContent = ""), 2200);
  await loadLocalModels();
}

async function loadLocalModels() {
  const res = await fetch(
    `/api/local-models?quantization=${encodeURIComponent(state.localQuantization)}`
  );
  const data = await res.json();
  if (data.local_runtime) {
    state.localRuntime = data.local_runtime;
    renderLocalRuntimeStatus();
  }
  if (data.sampling) {
    state.localTemperature = data.sampling.temperature;
    state.localTopP = data.sampling.top_p;
    if (typeof data.sampling.min_p === "number") state.localMinP = data.sampling.min_p;
    if (typeof data.sampling.auto_continue === "boolean") {
      state.localAutoContinue = data.sampling.auto_continue;
      localStorage.setItem("kenny_local_auto_continue", String(state.localAutoContinue));
    }
    state.localTopK = data.sampling.top_k;
    syncSamplingInputsFromState();
  }

  const grid = $("localModelsGrid");
  grid.innerHTML = "";
  let anyActive = false;

  for (const m of data.models || []) {
    const selectedQuant = state.cardQuantOverrides[m.id] || m.quantization;
    const variant =
      (m.available_quantizations || []).find((v) => v.quantization === selectedQuant) ||
      (m.available_quantizations || [])[0];
    const isVariantDownloaded = variant ? variant.downloaded : m.downloaded;

    const dl =
      (variant && variant.download) ||
      (m.download && m.download.quantization === selectedQuant ? m.download : {});
    const isDownloading = dl.status === "downloading" || dl.status === "verifying";
    const anyQuantDownloading = (m.available_quantizations || []).some(
      (v) => v.download && (v.download.status === "downloading" || v.download.status === "verifying")
    );
    if (isDownloading || anyQuantDownloading) anyActive = true;
    const progressPercent = isVariantDownloaded
      ? 100
      : isDownloading
      ? Math.max(0, Math.min(100, Number(dl.percent) || 0))
      : 0;

    const quantOptions = (m.available_quantizations || [])
      .map(
        (v) =>
          `<option value="${v.quantization}" ${
            v.quantization === selectedQuant ? "selected" : ""
          }>${v.quantization} (${formatBytes(v.expected_bytes)})${v.downloaded ? " ✓" : ""}</option>`
      )
      .join("");

    const statusText = isVariantDownloaded
      ? `${t("downloadedStatus")} (${selectedQuant})`
      : isDownloading
      ? `${dl.status} (${dl.quantization || selectedQuant} · ${dl.percent || 0}% · ${formatBytes(
          dl.speed_bps || 0
        )}/s)`
      : dl.status === "error"
      ? `Error: ${dl.error}`
      : t("readyToDownload");

    const downloadedVariants = Array.isArray(m.downloaded_variants) ? m.downloaded_variants : [];
    const variantsHtml = downloadedVariants.length
      ? `<div class="downloaded-variants-list">
           <div class="downloaded-variants-title">${escapeHtml(t("downloadedVariantsTitle"))}</div>
           ${downloadedVariants
             .map(
               (dv) => `
             <div class="downloaded-variant-row">
               <div class="downloaded-variant-meta">
                 <span class="badge">${escapeHtml(dv.quantization)}</span>
                 <span class="muted">${formatBytes(dv.file_size || 0)}</span>
               </div>
               <div class="downloaded-variant-actions">
                 <button type="button" class="btn btn-primary btn-xs use-local-btn" data-id="${escapeHtml(dv.id)}" data-base-id="${escapeHtml(m.id)}" data-quant="${escapeHtml(dv.quantization)}">${escapeHtml(t("useInChatBtn"))}</button>
                 <button type="button" class="btn btn-danger btn-xs del-local-btn" data-id="${escapeHtml(m.id)}" data-quant="${escapeHtml(dv.quantization)}">${escapeHtml(t("deleteBtn"))}</button>
               </div>
             </div>`
             )
             .join("")}
         </div>`
      : "";

    const card = document.createElement("div");
    card.className = "card model-card";
    const localLogoInfo = getModelLogoInfo(m.id, m.display_name);
    const localLogoHtml = localLogoInfo
      ? `<img class="model-card-logo" src="${escapeHtml(localLogoInfo.icon)}" alt="${escapeHtml(localLogoInfo.label)}" title="${escapeHtml(localLogoInfo.label)}" />`
      : "";
    const modelTagsHtml = (Array.isArray(m.tags) ? m.tags : [])
      .map((tag) => {
        const nameKey = `tag${tag.name}`;
        const descKey = `tag${tag.name}Desc`;
        const tagLabel = t(nameKey) !== nameKey ? t(nameKey) : tag.name;
        const tagDesc = t(descKey) !== descKey ? t(descKey) : tag.description;
        return `<span class="badge model-cap-tag" style="--tag-color:${escapeHtml(tag.color)}" tabindex="0" aria-label="${escapeHtml(tagLabel)}: ${escapeHtml(tagDesc)}">${escapeHtml(tagLabel)}<span class="model-cap-tooltip" role="tooltip">${escapeHtml(tagDesc)}</span></span>`;
      })
      .join("");
    card.innerHTML = `
      <h3 class="model-card-title-row">${localLogoHtml}<span>${escapeHtml(m.display_name)}</span></h3>
      <div class="model-tags">
        ${modelTagsHtml}
      </div>
      <p class="muted" style="font-size:12px;">${escapeHtml(m.description)}</p>
      ${variantsHtml}
      <div class="quant-row">
        <label style="font-size:11.5px;color:var(--muted);">Quant:</label>
        <select class="select-input select-xs card-quant-select" data-id="${m.id}">
          ${quantOptions}
        </select>
      </div>
      <div style="font-size:11px;color:var(--muted);word-break:break-all;">
        <code>${escapeHtml(variant ? variant.filename : m.filename)}</code>
      </div>
      <div class="progress-track">
        <div class="progress-fill" style="width:${progressPercent}%"></div>
      </div>
      <div style="font-size:11.5px;margin-bottom:10px;color:${isVariantDownloaded ? "#86efac" : dl.status === "error" ? "var(--danger-text)" : "var(--muted)"}">
        ${escapeHtml(statusText)}
      </div>
      <div class="row-actions">
        ${
          isVariantDownloaded
            ? `<button type="button" class="btn btn-primary btn-sm use-local-btn" data-id="${escapeHtml(m.id)}:${escapeHtml(selectedQuant)}" data-base-id="${escapeHtml(m.id)}" data-quant="${escapeHtml(selectedQuant)}">${escapeHtml(t("useInChatBtn"))}</button>
               <button type="button" class="btn btn-danger btn-sm del-local-btn" data-id="${escapeHtml(m.id)}" data-quant="${escapeHtml(selectedQuant)}">${escapeHtml(t("deleteBtn"))}</button>`
            : isDownloading
            ? `<button type="button" class="btn btn-danger btn-sm cancel-local-btn" data-id="${escapeHtml(m.id)}" data-quant="${escapeHtml(selectedQuant)}">${escapeHtml(t("cancelDownloadBtn"))}</button>`
            : `<button type="button" class="btn btn-primary btn-sm dl-local-btn" data-id="${escapeHtml(m.id)}" data-quant="${escapeHtml(selectedQuant)}">${escapeHtml(t("downloadBtn"))}</button>`
        }
      </div>
    `;
    grid.appendChild(card);
  }

  grid.querySelectorAll(".card-quant-select").forEach((sel) => {
    sel.addEventListener("change", () => {
      state.cardQuantOverrides[sel.dataset.id] = sel.value;
      loadLocalModels();
    });
  });

  grid.querySelectorAll(".dl-local-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await fetch(`/api/local-models/${encodeURIComponent(btn.dataset.id)}/download`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ quantization: btn.dataset.quant }),
      });
      loadLocalModels();
    });
  });

  grid.querySelectorAll(".cancel-local-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await fetch(`/api/local-models/${encodeURIComponent(btn.dataset.id)}/cancel`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ quantization: btn.dataset.quant }),
      });
      loadLocalModels();
    });
  });

  grid.querySelectorAll(".del-local-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      try {
        const res = await fetch(
          `/api/local-models/${encodeURIComponent(btn.dataset.id)}?quantization=${encodeURIComponent(
            btn.dataset.quant
          )}`,
          { method: "DELETE" }
        );
        if (!res.ok) {
          const errBody = await res.json().catch(() => ({}));
          throw new Error(errBody.detail || `HTTP ${res.status}`);
        }
      } catch (err) {
        reportError("delete-local-model", err);
      } finally {
        btn.disabled = false;
      }
      await loadLocalModels();
      await loadLocalRuntimeStatus();
      if ($("providerSelect") && $("providerSelect").value === "local") {
        await loadModelsForProvider("local");
      }
    });
  });

  grid.querySelectorAll(".use-local-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const baseId = btn.dataset.baseId || btn.dataset.id;
      const quant = btn.dataset.quant || state.localQuantization;
      state.cardQuantOverrides[baseId] = quant;
      $("providerSelect").value = "local";
      await loadModelsForProvider("local");
      const targetId = btn.dataset.id.includes(":") ? btn.dataset.id : `${baseId}:${quant}`;
      if (Array.from($("modelSelect").options).some((o) => o.value === targetId)) {
        $("modelSelect").value = targetId;
      } else {
        $("modelSelect").value = btn.dataset.id;
      }
      switchView("workspace");
    });
  });

  clearTimeout(state.localPollTimer);
  if (anyActive) {
    state.localPollTimer = setTimeout(loadLocalModels, 1200);
  }
}

function setSidebarCollapsed(collapsed, persist = true) {
  state.sidebarCollapsed = Boolean(collapsed);
  if (persist) {
    localStorage.setItem("kenny_sidebar_collapsed", String(state.sidebarCollapsed));
  }
  document.documentElement.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
  const shell = $("appShell");
  if (shell) {
    shell.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
  }
  const handle = $("sidebarBorderHandle");
  if (handle) {
    handle.title = state.sidebarCollapsed
      ? t("expandSidebarTitle")
      : t("collapseSidebarTitle");
    handle.setAttribute("aria-expanded", String(!state.sidebarCollapsed));
  }
}

function applyUiTheme(theme, persistBackend = false) {
  const valid = theme === "light" || theme === "dark" || theme === "amoled" ? theme : "dark";
  if (persistBackend) {
    state.uiThemeRevision += 1;
  }
  state.uiTheme = valid;
  localStorage.setItem("kenny_ui_theme", valid);
  document.documentElement.setAttribute("data-theme", valid);
  if (document.body) {
    document.body.setAttribute("data-theme", valid);
  }
  if ($("uiThemeSelect")) {
    $("uiThemeSelect").value = valid;
  }
  if (persistBackend) {
    fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ui_theme: valid }),
    }).catch((err) => reportError("ui-theme-save", err));
  }
}

function reportWindowFocusState() {
  const focused = document.visibilityState === "visible" && document.hasFocus();
  fetch("/api/ui/focus", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ focused }),
    keepalive: true,
  }).catch((err) => pushDebugEntry("DEBUG", "ui-focus", String(err)));
}

function maybeShowBrowserNotification(title, body) {
  if (!state.desktopNotificationsEnabled || !document.hidden) return;
  if (typeof Notification === "undefined" || Notification.permission !== "granted") return;
  try {
    new Notification(title, { body: String(body || "").slice(0, 100) });
  } catch (err) {
    pushDebugEntry("DEBUG", "browser-notify", String(err));
  }
}

/* ---------- Settings & Google API Key Rotation ---------- */
function syncGeminiRotationUI() {
  const on = Boolean(state.geminiRotationEnabled);
  if ($("geminiRotationToggle")) $("geminiRotationToggle").checked = on;
  if ($("geminiRotationWarning")) $("geminiRotationWarning").classList.toggle("hidden", !on);
  if ($("geminiKeysManager")) $("geminiKeysManager").classList.toggle("hidden", !on);
}

function renderGeminiKeysList() {
  const listEl = $("geminiKeysList");
  if (!listEl) return;
  listEl.innerHTML = "";
  const items = Array.isArray(state.geminiApiKeys) ? state.geminiApiKeys : [];
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.style.fontSize = "11.5px";
    empty.textContent =
      state.lang === "en"
        ? "No additional keys added yet. Click '+ Add Key' to rotate across multiple keys."
        : "Додаткових ключів ще немає. Натисніть «+ Додати ключ», щоб увімкнути ротацію між кількома ключами.";
    listEl.appendChild(empty);
    return;
  }

  items.forEach((entry, idx) => {
    const row = document.createElement("div");
    row.className = "gemini-key-row";
    const keyInputId = `geminiRotKey_${idx}`;
    row.innerHTML = `
      <input type="text" class="text-input gemini-key-label-input" placeholder="${escapeHtml(t("geminiKeyLabelPlaceholder"))}" value="${escapeHtml(entry.label || "")}" />
      <input id="${keyInputId}" type="password" class="text-input gemini-key-value-input" placeholder="${escapeHtml(t("geminiKeyValuePlaceholder"))}" value="${escapeHtml(entry.key || "")}" autocomplete="off" />
      <button type="button" class="btn btn-secondary btn-xs key-reveal-btn" title="Show/Hide" aria-label="Show or hide key">👁</button>
      <button type="button" class="btn btn-danger btn-xs gemini-key-remove-btn" title="Remove" aria-label="Remove key">×</button>
    `;
    const labelInput = row.querySelector(".gemini-key-label-input");
    const valInput = row.querySelector(".gemini-key-value-input");
    const revealBtn = row.querySelector(".key-reveal-btn");
    const removeBtn = row.querySelector(".gemini-key-remove-btn");

    labelInput.addEventListener("input", () => {
      state.geminiApiKeys[idx].label = labelInput.value;
    });
    valInput.addEventListener("input", () => {
      state.geminiApiKeys[idx].key = valInput.value;
    });
    revealBtn.addEventListener("click", () => {
      const showing = valInput.type === "text";
      valInput.type = showing ? "password" : "text";
      revealBtn.textContent = showing ? "👁" : "🙈";
    });
    removeBtn.addEventListener("click", () => {
      state.geminiApiKeys.splice(idx, 1);
      renderGeminiKeysList();
      scheduleAutoSave("settings", saveSettings);
    });
    listEl.appendChild(row);
  });
}

function setProviderKeyHint(hintId, configured, masked) {
  const el = $(hintId);
  if (!el) return;
  el.textContent = configured ? `${t("configured")} (${masked || "••••"})` : t("notSet");
}

async function loadSettings() {
  const themeRevBefore = state.uiThemeRevision;
  const res = await fetch("/api/settings");
  const s = await res.json();
  setProviderKeyHint("geminiKeyHint", s.gemini_configured, s.gemini_key_masked);
  setProviderKeyHint("openrouterKeyHint", s.openrouter_configured, s.openrouter_key_masked);
  setProviderKeyHint("groqKeyHint", s.groq_configured, s.groq_key_masked);
  setProviderKeyHint("mistralKeyHint", s.mistral_configured, s.mistral_key_masked);
  setProviderKeyHint("cerebrasKeyHint", s.cerebras_configured, s.cerebras_key_masked);
  setProviderKeyHint("cloudflareKeyHint", s.cloudflare_configured, s.cloudflare_token_masked);
  if ($("cloudflareAccountIdInput")) {
    $("cloudflareAccountIdInput").value = s.cloudflare_account_id || "";
  }
  setProviderKeyHint("zaiKeyHint", s.zai_configured, s.zai_key_masked);

  state.geminiRotationEnabled = Boolean(s.gemini_key_rotation_enabled);
  state.geminiApiKeys = Array.isArray(s.gemini_api_keys)
    ? s.gemini_api_keys.map((e) => ({
        id: String(e.id || ""),
        label: String(e.label || ""),
        key: String(e.key || ""),
      }))
    : [];
  syncGeminiRotationUI();
  renderGeminiKeysList();

  state.browserToolEnabled = Boolean(s.browser_tool_enabled);
  state.browserHeadless = Boolean(s.browser_headless);
  if ($("browserToolToggle")) $("browserToolToggle").checked = state.browserToolEnabled;
  if ($("browserHeadlessToggle")) $("browserHeadlessToggle").checked = state.browserHeadless;

  if (s.provider_free_only && typeof s.provider_free_only === "object") {
    for (const p of CLOUD_PROVIDERS) {
      if (p in s.provider_free_only) state.providerFreeOnly[p] = Boolean(s.provider_free_only[p]);
    }
  }
  state.pricingReported = s.pricing_reported && typeof s.pricing_reported === "object" ? s.pricing_reported : {};
  state.modelsCacheSummary = s.models_cache_summary && typeof s.models_cache_summary === "object" ? s.models_cache_summary : {};
  if (Array.isArray(s.team_planners)) {
    state.teamPlanners = s.team_planners;
  } else if (s.dual_planner && s.dual_planner.model) {
    state.teamPlanners = [s.dual_planner];
  }
  if (Array.isArray(s.team_executors)) {
    state.teamExecutors = s.team_executors;
  } else if (s.dual_executor && s.dual_executor.model) {
    state.teamExecutors = [s.dual_executor];
  }
  if (s.dual_planner && s.dual_planner.provider) state.dualPlanner = s.dual_planner;
  if (s.dual_executor && s.dual_executor.provider) state.dualExecutor = s.dual_executor;
  state.switchModelsChain = Array.isArray(s.switch_models_chain) ? s.switch_models_chain : [];

  state.providerConfigured = {
    ...state.providerConfigured,
    gemini: Boolean(s.gemini_configured),
    openrouter: Boolean(s.openrouter_configured),
    groq: Boolean(s.groq_configured),
    mistral: Boolean(s.mistral_configured),
    cerebras: Boolean(s.cerebras_configured),
    cloudflare: Boolean(s.cloudflare_configured),
    zai: Boolean(s.zai_configured),
    local: true,
    dual: true,
    switch_models: true,
  };
  updateMainProviderDropdownStates();
  renderProviderCatalogBars();
  await initMetaProviderPickers();
  renderTeamRoleLists();
  renderSwitchChainList();

  $("systemPromptInput").value = s.system_prompt || "";
  if (typeof s.agent_mode === "boolean") {
    state.agentMode = s.agent_mode;
    localStorage.setItem("kenny_agent_mode", String(state.agentMode));
  }

  const serverDebug = Boolean(s.debug_mode || s.env_debug);
  if (serverDebug !== state.debugMode) {
    state.debugMode = serverDebug;
    localStorage.setItem("kenny_debug_mode", String(state.debugMode));
  }
  if ($("debugModeToggle")) {
    $("debugModeToggle").checked = state.debugMode;
  }
  renderDebugLogs();

  state.localQuantization = s.local_quantization || "Q4_K_M";
  state.localTemperature = s.local_temperature ?? 0.25;
  const rawTopP = s.local_top_p ?? 0.9;
  state.localTopP = Number(rawTopP) <= 0.04 ? 0.9 : rawTopP;
  state.localMinP = s.local_min_p ?? 0.05;
  state.localTopK = s.local_top_k ?? 40;
  localStorage.setItem("kenny_local_temperature", String(state.localTemperature));
  localStorage.setItem("kenny_local_top_p", String(state.localTopP));
  localStorage.setItem("kenny_local_min_p", String(state.localMinP));
  localStorage.setItem("kenny_local_top_k", String(state.localTopK));
  if (typeof s.thinking_enabled === "boolean") {
    state.thinkingEnabled = s.thinking_enabled;
    localStorage.setItem("kenny_thinking_enabled", String(state.thinkingEnabled));
  }
  syncGlobalThinkingUI();
  if (typeof s.local_disable_thinking === "boolean") {
    state.localDisableThinking = s.local_disable_thinking;
    localStorage.setItem("kenny_local_disable_thinking", String(state.localDisableThinking));
  }
  if (typeof s.local_auto_continue === "boolean") {
    state.localAutoContinue = s.local_auto_continue;
    localStorage.setItem("kenny_local_auto_continue", String(state.localAutoContinue));
  }
  if (typeof s.local_max_tokens === "number") {
    state.localMaxTokens = Math.max(512, Math.min(6144, Math.round(s.local_max_tokens)));
    localStorage.setItem("kenny_local_max_tokens", String(state.localMaxTokens));
  }
  if (typeof s.chat_history_limit === "number") {
    state.chatHistoryLimit = Math.max(2, Math.min(30, Math.round(s.chat_history_limit)));
    localStorage.setItem("kenny_chat_history_limit", String(state.chatHistoryLimit));
  }
  if (typeof s.cloud_history_limit === "number") {
    state.cloudHistoryLimit = Math.max(2, Math.min(200, Math.round(s.cloud_history_limit)));
    localStorage.setItem("kenny_cloud_history_limit", String(state.cloudHistoryLimit));
  }
  if ($("cloudHistoryLimitInput")) {
    $("cloudHistoryLimitInput").value = String(state.cloudHistoryLimit);
  }
  if (s.favorite_models) {
    state.favoriteModels = normalizeFavoriteModelsMap(s.favorite_models);
    localStorage.setItem("kenny_favorite_models", JSON.stringify(state.favoriteModels));
  }
  state.terminalTurboMode = Boolean(s.terminal_turbo_mode);
  state.terminalBlacklist = Array.isArray(s.terminal_blacklist) ? s.terminal_blacklist : [];
  state.terminalWhitelistEnabled = Boolean(s.terminal_whitelist_enabled);
  state.terminalWhitelist = Array.isArray(s.terminal_whitelist) ? s.terminal_whitelist : [];
  state.desktopNotificationsEnabled = s.desktop_notifications_enabled !== false;
  if ($("desktopNotificationsToggle")) {
    $("desktopNotificationsToggle").checked = state.desktopNotificationsEnabled;
  }
  if (state.uiThemeRevision === themeRevBefore) {
    if (s.ui_theme === "light" || s.ui_theme === "dark" || s.ui_theme === "amoled") {
      applyUiTheme(s.ui_theme, false);
    } else {
      applyUiTheme(state.uiTheme, false);
    }
  }
  syncTerminalSecurityUI();
  syncSamplingInputsFromState();
  syncInferenceControls();

  if (s.language && !localStorage.getItem("kenny_lang")) {
    state.lang = s.language;
  }
}

function formatProviderDisplayName(pid) {
  const map = {
    gemini: "Google Gemini",
    openrouter: "OpenRouter",
    groq: "Groq",
    mistral: "Mistral",
    cerebras: "Cerebras",
    cloudflare: "Cloudflare Workers AI",
    zai: "Z.ai (Zhipu)",
    local: "Local Models",
  };
  return map[pid] || pid;
}

function renderProviderCatalogBars() {
  document.querySelectorAll(".provider-block[data-provider-block]").forEach((block) => {
    const prov = block.getAttribute("data-provider-block");
    if (!prov || !CLOUD_PROVIDERS.includes(prov)) return;
    let bar = block.querySelector(".provider-catalog-bar");
    if (!bar) {
      bar = document.createElement("div");
      bar.className = "provider-catalog-bar";
      const helpEl = block.querySelector(".api-help-details");
      if (helpEl) {
        block.insertBefore(bar, helpEl);
      } else {
        block.appendChild(bar);
      }
    }
    const configured = isProviderConfigured(prov);
    block.classList.toggle("is-unconfigured", !configured);
    const isFreeOnly = Boolean(state.providerFreeOnly[prov]);
    const cacheInfo = state.modelsCacheSummary[prov] || {};
    const pricingOk = state.pricingReported[prov] === true;
    const countLabel = !configured
      ? `(${t("noApiKeyBadge")})`
      : cacheInfo.total_count > 0
      ? `${cacheInfo.total_count} cached`
      : "not cached";
    const metaNote = !configured
      ? countLabel
      : pricingOk
      ? countLabel
      : `${countLabel} · ${t("pricingNotReportedHint")}`;
    bar.innerHTML = `
      <span class="provider-cache-meta">${escapeHtml(metaNote)}</span>
      <div class="provider-catalog-controls">
        <select class="select-input select-xs provider-filter-select" data-provider="${escapeHtml(prov)}" title="Model filter">
          <option value="free" ${isFreeOnly ? "selected" : ""}>${escapeHtml(t("freeOnlyOption"))}</option>
          <option value="all" ${!isFreeOnly ? "selected" : ""}>${escapeHtml(t("allModelsOption"))}</option>
        </select>
        <button type="button" class="btn btn-secondary btn-xs provider-refresh-btn" data-provider="${escapeHtml(prov)}" ${configured ? "" : "disabled"} title="${escapeHtml(configured ? t("refreshModelsBtnTitle") : t("configureKeyInSettings"))}">↻</button>
      </div>
    `;
    const filterSel = bar.querySelector(".provider-filter-select");
    const refreshBtn = bar.querySelector(".provider-refresh-btn");

    filterSel.addEventListener("change", async () => {
      state.providerFreeOnly[prov] = filterSel.value === "free";
      try {
        await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ provider_free_only: { [prov]: state.providerFreeOnly[prov] } }),
        });
        if ($("providerSelect").value === prov) {
          await loadModelsForProvider(prov);
        }
        await refreshMetaPickerIfMatching(prov);
      } catch (err) {
        reportError("provider-filter-save", err, { provider: prov });
      }
    });

    refreshBtn.addEventListener("click", async () => {
      refreshBtn.disabled = true;
      refreshBtn.textContent = "…";
      try {
        const res = await fetch(`/api/providers/${encodeURIComponent(prov)}/models/refresh`, { method: "POST" });
        if (!res.ok) throw new Error(`HTTP ${res.status} refreshing ${prov}`);
        const data = await res.json();
        state.modelsCacheSummary[prov] = {
          total_count: data.total_cached ?? (data.models ? data.models.length : 0),
          fetched_at: data.fetched_at,
          source: data.source,
          pricing_reported: data.pricing_reported,
        };
        if ($("providerSelect").value === prov) {
          await loadModelsForProvider(prov);
        }
        await refreshMetaPickerIfMatching(prov);
        renderProviderCatalogBars();
      } catch (err) {
        reportError("provider-models-refresh", err, { provider: prov });
      } finally {
        refreshBtn.disabled = false;
        refreshBtn.textContent = "↻";
      }
    });
  });
}

async function populateModelSelectForPicker(provider, selectEl, preferredModel = "") {
  if (!selectEl) return;
  selectEl.innerHTML = `<option value="">...</option>`;
  try {
    const res = await fetch(`/api/providers/${encodeURIComponent(provider)}/models`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const items = data.models || [];
    selectEl.innerHTML = "";
    for (const m of items) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.name && m.name !== m.id ? `${m.name} (${m.id})` : m.id;
      selectEl.appendChild(opt);
    }
    if (preferredModel && !items.some((m) => m.id === preferredModel)) {
      const kept = document.createElement("option");
      kept.value = preferredModel;
      kept.textContent = preferredModel;
      selectEl.prepend(kept);
    }
    if (preferredModel) selectEl.value = preferredModel;
    refreshAllModelSuffixLogos();
  } catch (err) {
    selectEl.innerHTML = `<option value="${escapeHtml(preferredModel || "")}">${escapeHtml(preferredModel || "Error")}</option>`;
    pushDebugEntry("WARNING", "picker-models", `${provider}: ${err.message}`);
    refreshAllModelSuffixLogos();
  }
}

async function refreshMetaPickerIfMatching(provider) {
  if ($("dualPlannerProvider") && $("dualPlannerProvider").value === provider) {
    await populateModelSelectForPicker(provider, $("dualPlannerModel"), $("dualPlannerModel").value);
  }
  if ($("dualExecutorProvider") && $("dualExecutorProvider").value === provider) {
    await populateModelSelectForPicker(provider, $("dualExecutorModel"), $("dualExecutorModel").value);
  }
  if ($("switchAddProvider") && $("switchAddProvider").value === provider) {
    await populateModelSelectForPicker(provider, $("switchAddModel"), $("switchAddModel").value);
  }
}

function fillBaseProviderOptions(selectEl, selectedValue) {
  if (!selectEl) return;
  selectEl.innerHTML = "";
  for (const pid of BASE_SELECTABLE_PROVIDERS) {
    const opt = document.createElement("option");
    const configured = isProviderConfigured(pid);
    const label = formatProviderDisplayName(pid);
    opt.value = pid;
    opt.textContent = configured ? label : `${label} (${t("noApiKeyBadge")})`;
    opt.disabled = !configured && pid !== selectedValue;
    opt.title = configured ? "" : t("configureKeyInSettings");
    selectEl.appendChild(opt);
  }
  selectEl.value = BASE_SELECTABLE_PROVIDERS.includes(selectedValue) ? selectedValue : "gemini";
}

async function initMetaProviderPickers() {
  const plP = $("dualPlannerProvider");
  const plM = $("dualPlannerModel");
  const exP = $("dualExecutorProvider");
  const exM = $("dualExecutorModel");
  const swP = $("switchAddProvider");
  const swM = $("switchAddModel");

  fillBaseProviderOptions(plP, state.dualPlanner.provider);
  fillBaseProviderOptions(exP, state.dualExecutor.provider);
  fillBaseProviderOptions(swP, swP && swP.value ? swP.value : "gemini");

  await Promise.all([
    populateModelSelectForPicker(plP ? plP.value : "gemini", plM, state.dualPlanner.model),
    populateModelSelectForPicker(exP ? exP.value : "gemini", exM, state.dualExecutor.model),
    populateModelSelectForPicker(swP ? swP.value : "gemini", swM, ""),
  ]);
}

function renderOrderedModelList(listEl, items, emptyText, onMutate) {
  if (!listEl) return;
  listEl.innerHTML = "";
  const chain = Array.isArray(items) ? items : [];
  if (!chain.length) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.style.fontSize = "12px";
    empty.textContent = emptyText;
    listEl.appendChild(empty);
    return;
  }
  chain.forEach((entry, idx) => {
    const row = document.createElement("div");
    row.className = "switch-chain-row";
    row.innerHTML = `
      <div class="switch-chain-label">
        <span class="switch-chain-index">${idx + 1}.</span>
        <code>${escapeHtml(entry.provider)}/${escapeHtml(entry.model)}</code>
      </div>
      <div class="switch-chain-actions">
        <button type="button" class="btn btn-ghost btn-xs sw-up-btn" ${idx === 0 ? "disabled" : ""} title="Move up">↑</button>
        <button type="button" class="btn btn-ghost btn-xs sw-down-btn" ${idx === chain.length - 1 ? "disabled" : ""} title="Move down">↓</button>
        <button type="button" class="btn btn-danger btn-xs sw-del-btn" title="Remove">×</button>
      </div>
    `;
    row.querySelector(".sw-up-btn").addEventListener("click", () => {
      if (idx === 0) return;
      const tmp = items[idx - 1];
      items[idx - 1] = items[idx];
      items[idx] = tmp;
      onMutate();
    });
    row.querySelector(".sw-down-btn").addEventListener("click", () => {
      if (idx >= items.length - 1) return;
      const tmp = items[idx + 1];
      items[idx + 1] = items[idx];
      items[idx] = tmp;
      onMutate();
    });
    row.querySelector(".sw-del-btn").addEventListener("click", () => {
      items.splice(idx, 1);
      onMutate();
    });
    listEl.appendChild(row);
  });
}

function renderTeamRoleLists() {
  renderOrderedModelList($("teamPlannersList"), state.teamPlanners, t("teamPlannersEmpty"), () => {
    renderTeamRoleLists();
    scheduleAutoSave("team-work", saveDualModeSettings);
  });
  renderOrderedModelList($("teamExecutorsList"), state.teamExecutors, t("teamExecutorsEmpty"), () => {
    renderTeamRoleLists();
    scheduleAutoSave("team-work", saveDualModeSettings);
  });
}

function renderSwitchChainList() {
  renderOrderedModelList($("switchChainList"), state.switchModelsChain, t("switchChainEmpty"), () => {
    renderSwitchChainList();
    scheduleAutoSave("switch-chain", saveSwitchChainSettings);
  });
}

async function saveDualModeSettings() {
  const planners = Array.isArray(state.teamPlanners) ? state.teamPlanners : [];
  const executors = Array.isArray(state.teamExecutors) ? state.teamExecutors : [];
  const res = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      team_planners: planners,
      team_executors: executors,
    }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status} saving Team Work`);
  const data = await res.json();
  state.teamPlanners = Array.isArray(data.team_planners) ? data.team_planners : planners;
  state.teamExecutors = Array.isArray(data.team_executors) ? data.team_executors : executors;
  if (state.teamPlanners[0]) state.dualPlanner = state.teamPlanners[0];
  if (state.teamExecutors[0]) state.dualExecutor = state.teamExecutors[0];
  renderTeamRoleLists();
  $("dualSaveMsg").textContent = t("savedMsg");
  setTimeout(() => ($("dualSaveMsg").textContent = ""), 2200);
  if ($("providerSelect").value === "dual") await loadModelsForProvider("dual");
}

async function saveSwitchChainSettings() {
  const res = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ switch_models_chain: state.switchModelsChain }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status} saving Switch Models chain`);
  const data = await res.json();
  state.switchModelsChain = Array.isArray(data.switch_models_chain) ? data.switch_models_chain : [];
  renderSwitchChainList();
  $("switchSaveMsg").textContent = t("savedMsg");
  setTimeout(() => ($("switchSaveMsg").textContent = ""), 2200);
  if ($("providerSelect").value === "switch_models") await loadModelsForProvider("switch_models");
}

function selectedModelSupportsReasoning() {
  const select = $("modelSelect");
  const modelId = select ? String(select.value || "").trim() : "";
  if (!modelId) return true;
  if (state.provider === "dual" || state.provider === "switch_models") return true;
  const found = (state.models || []).find((m) => m.id === modelId);
  if (found && found.metadata && typeof found.metadata.supports_reasoning === "boolean") {
    return found.metadata.supports_reasoning;
  }
  const low = modelId.toLowerCase();
  if (/(qwen3|deepseek-r1|deepseek-v3\.2|thinking|reason|\bo1\b|\bo3\b|\bo4\b|gemini-2\.5|gemini-3|gemma-4)/i.test(low)) {
    return true;
  }
  if (state.provider === "local") return false;
  return true;
}

function syncGlobalThinkingUI() {
  const pill = $("globalThinkingControl");
  const chk = $("globalThinkingToggle");
  const badge = $("globalThinkingState");
  const supported = selectedModelSupportsReasoning();
  if (pill) pill.classList.toggle("hidden", !supported);
  if (chk) {
    chk.disabled = !supported;
    chk.checked = supported && Boolean(state.thinkingEnabled);
  }
  if (badge) {
    const on = supported && Boolean(state.thinkingEnabled);
    badge.textContent = on ? t("thinkingOn") : t("thinkingOff");
    badge.classList.toggle("is-on", on);
  }
}

async function saveSettings() {
  if ($("cloudHistoryLimitInput")) {
    const rawCloud = parseInt($("cloudHistoryLimitInput").value, 10);
    state.cloudHistoryLimit = Number.isFinite(rawCloud)
      ? Math.max(2, Math.min(200, rawCloud))
      : 47;
    $("cloudHistoryLimitInput").value = String(state.cloudHistoryLimit);
    localStorage.setItem("kenny_cloud_history_limit", String(state.cloudHistoryLimit));
  }
  const payload = {
    system_prompt: $("systemPromptInput").value,
    agent_mode: state.agentMode,
    thinking_enabled: Boolean(state.thinkingEnabled),
    language: $("languageSelect").value,
    local_disable_thinking: state.localDisableThinking,
    local_max_tokens: state.localMaxTokens,
    chat_history_limit: state.chatHistoryLimit,
    cloud_history_limit: state.cloudHistoryLimit,
    gemini_key_rotation_enabled: Boolean(state.geminiRotationEnabled),
    gemini_api_keys: (state.geminiApiKeys || [])
      .map((e) => ({
        id: String(e.id || "").trim(),
        label: String(e.label || "").trim(),
        key: String(e.key || "").trim(),
      }))
      .filter((e) => e.key),
    browser_tool_enabled: Boolean($("browserToolToggle") ? $("browserToolToggle").checked : state.browserToolEnabled),
    browser_headless: Boolean($("browserHeadlessToggle") ? $("browserHeadlessToggle").checked : state.browserHeadless),
    provider_free_only: { ...state.providerFreeOnly },
    team_planners: state.teamPlanners,
    team_executors: state.teamExecutors,
    switch_models_chain: state.switchModelsChain,
    terminal_turbo_mode: Boolean($("terminalTurboToggle") ? $("terminalTurboToggle").checked : state.terminalTurboMode),
    terminal_blacklist: parseRuleLines($("terminalBlacklistInput") ? $("terminalBlacklistInput").value : (state.terminalBlacklist || []).join("\n")),
    terminal_whitelist_enabled: Boolean($("terminalWhitelistToggle") ? $("terminalWhitelistToggle").checked : state.terminalWhitelistEnabled),
    terminal_whitelist: parseRuleLines($("terminalWhitelistInput") ? $("terminalWhitelistInput").value : (state.terminalWhitelist || []).join("\n")),
    desktop_notifications_enabled: Boolean($("desktopNotificationsToggle") ? $("desktopNotificationsToggle").checked : state.desktopNotificationsEnabled),
    ui_theme: $("uiThemeSelect") ? $("uiThemeSelect").value : state.uiTheme,
  };
  if ($("geminiKeyInput").value.trim()) payload.gemini_api_key = $("geminiKeyInput").value.trim();
  else if (state.clearedKeys.has("gemini_api_key")) payload.gemini_api_key = "";
  if ($("openrouterKeyInput") && $("openrouterKeyInput").value.trim())
    payload.openrouter_api_key = $("openrouterKeyInput").value.trim();
  else if (state.clearedKeys.has("openrouter_api_key")) payload.openrouter_api_key = "";
  if ($("groqKeyInput") && $("groqKeyInput").value.trim())
    payload.groq_api_key = $("groqKeyInput").value.trim();
  else if (state.clearedKeys.has("groq_api_key")) payload.groq_api_key = "";
  if ($("mistralKeyInput") && $("mistralKeyInput").value.trim())
    payload.mistral_api_key = $("mistralKeyInput").value.trim();
  else if (state.clearedKeys.has("mistral_api_key")) payload.mistral_api_key = "";
  if ($("cerebrasKeyInput") && $("cerebrasKeyInput").value.trim())
    payload.cerebras_api_key = $("cerebrasKeyInput").value.trim();
  else if (state.clearedKeys.has("cerebras_api_key")) payload.cerebras_api_key = "";
  if ($("cloudflareAccountIdInput"))
    payload.cloudflare_account_id = $("cloudflareAccountIdInput").value.trim();
  if ($("cloudflareTokenInput") && $("cloudflareTokenInput").value.trim())
    payload.cloudflare_api_token = $("cloudflareTokenInput").value.trim();
  else if (state.clearedKeys.has("cloudflare_api_token")) payload.cloudflare_api_token = "";
  if ($("zaiKeyInput") && $("zaiKeyInput").value.trim())
    payload.zai_api_key = $("zaiKeyInput").value.trim();
  else if (state.clearedKeys.has("zai_api_key")) payload.zai_api_key = "";

  const prevConfigured = { ...(state.providerConfigured || {}) };
  await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  state.clearedKeys.clear();
  [
    "geminiKeyInput",
    "openrouterKeyInput",
    "groqKeyInput",
    "mistralKeyInput",
    "cerebrasKeyInput",
    "cloudflareTokenInput",
    "zaiKeyInput",
  ].forEach((id) => {
    if ($(id)) $(id).value = "";
  });
  $("settingsSaveMsg").textContent = t("savedMsg");
  setTimeout(() => ($("settingsSaveMsg").textContent = ""), 2200);
  await setLanguage($("languageSelect").value);
  await loadSettings();
  await loadProvidersStatus();

  // Immediately fetch /models for any cloud provider that just became configured
  const newlyConfigured = CLOUD_PROVIDERS.filter(
    (p) => !prevConfigured[p] && isProviderConfigured(p)
  );
  if (newlyConfigured.length) {
    await Promise.all(
      newlyConfigured.map(async (prov) => {
        try {
          const r = await fetch(`/api/providers/${encodeURIComponent(prov)}/models/refresh`, {
            method: "POST",
          });
          if (r.ok) {
            const d = await r.json();
            state.modelsCacheSummary[prov] = {
              total_count: d.total_cached ?? (d.models ? d.models.length : 0),
              fetched_at: d.fetched_at,
              source: d.source,
              pricing_reported: d.pricing_reported,
            };
          }
        } catch (err) {
          pushDebugEntry("WARNING", "auto-refresh", `${prov}: ${err.message}`);
        }
      })
    );
    renderProviderCatalogBars();
  }
  await loadModelsForProvider($("providerSelect").value);
  if (
    CLOUD_PROVIDERS.includes($("providerSelect").value) &&
    !isProviderConfigured($("providerSelect").value)
  ) {
    const fallbackProv = CLOUD_PROVIDERS.find((p) => isProviderConfigured(p)) || "local";
    $("providerSelect").value = fallbackProv;
    state.provider = fallbackProv;
    await loadModelsForProvider(fallbackProv);
  }
}

/* ---------- Wire All UI Listeners Safely ---------- */
function bindEvents() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetView = btn.dataset.view;
      if (btn.id === "sidebarSettingsBtn" && $("view-settings").classList.contains("active")) {
        switchView("workspace");
      } else {
        switchView(targetView);
      }
    });
  });
  if ($("brandHomeBtn")) {
    $("brandHomeBtn").addEventListener("click", () => switchView("workspace"));
  }

  $("sidebarBorderHandle").addEventListener("click", () => {
    setSidebarCollapsed(!state.sidebarCollapsed, true);
  });
  $("sidebarBorderHandle").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      setSidebarCollapsed(!state.sidebarCollapsed, true);
    }
  });

  $("languageSelect").addEventListener("change", (e) => {
    setLanguage(e.target.value);
  });
  $("uiThemeSelect").addEventListener("change", (e) => {
    applyUiTheme(e.target.value, true);
  });

  // Projects
  $("projectSelect").addEventListener("change", (e) => {
    activateProject(e.target.value);
  });

  $("openNewProjectBtn").addEventListener("click", () => {
    $("modalProjectError").classList.add("hidden");
    $("modalProjectName").value = "";
    $("modalProjectPath").value = "";
    $("projectModal").classList.remove("hidden");
    $("modalProjectName").focus();
  });

  $("cancelProjectModalBtn").addEventListener("click", () => {
    $("projectModal").classList.add("hidden");
  });

  $("browseProjectFolderBtn").addEventListener("click", async () => {
    const btn = $("browseProjectFolderBtn");
    btn.disabled = true;
    try {
      const res = await fetch("/api/projects/pick-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          initial_dir: $("modalProjectPath").value.trim() || (state.activeProject ? state.activeProject.path : ""),
          title: t("modalProjectTitle"),
        }),
      });
      const data = await res.json();
      if (data.selected && data.path) {
        $("modalProjectPath").value = data.path;
        if (!$("modalProjectName").value.trim()) {
          const parts = data.path.replace(/[\\/]+$/, "").split(/[\\/]/);
          $("modalProjectName").value = parts[parts.length - 1] || "";
        }
      }
    } catch (err) {
      reportError("folder-picker", err);
    } finally {
      btn.disabled = false;
    }
  });

  $("confirmCreateProjectBtn").addEventListener("click", async () => {
    const name = $("modalProjectName").value.trim();
    const path = $("modalProjectPath").value.trim();
    const create_if_missing = $("modalCreateMissing").checked;
    const errEl = $("modalProjectError");
    errEl.classList.add("hidden");

    const res = await fetch("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, path, create_if_missing }),
    });
    const body = await res.json();
    if (!res.ok) {
      errEl.textContent = body.detail || "Failed to create project";
      errEl.classList.remove("hidden");
      return;
    }
    $("projectModal").classList.add("hidden");
    state.currentSessionId = null;
    state.messages = [];
    await loadProjects();
    switchView("workspace");
  });

  // File Explorer & Editor
  $("explorerUpBtn").addEventListener("click", () => {
    if (state.explorerParentPath) loadExplorer(state.explorerParentPath);
  });
  $("refreshExplorerBtn").addEventListener("click", () => loadExplorer(state.explorerRelPath));
  $("newFileBtn").addEventListener("click", async () => {
    if (!state.activeProject) return;
    const rel = prompt(t("promptNewFile"));
    if (!rel || !rel.trim()) return;
    await fetch(`/api/projects/${encodeURIComponent(state.activeProject.id)}/file`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: rel.trim(), content: "" }),
    });
    await loadExplorer(state.explorerRelPath);
    openProjectFile(rel.trim());
  });
  $("newFolderBtn").addEventListener("click", async () => {
    if (!state.activeProject) return;
    const rel = prompt(t("promptNewFolder"));
    if (!rel || !rel.trim()) return;
    await fetch(`/api/projects/${encodeURIComponent(state.activeProject.id)}/folder`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: rel.trim() }),
    });
    await loadExplorer(state.explorerRelPath);
  });

  $("saveFileBtn").addEventListener("click", saveOpenProjectFile);
  $("closeEditorBtn").addEventListener("click", () => {
    $("editorPane").classList.add("hidden");
    $("toggleEditorBtn").classList.remove("active-toggle");
  });
  $("askAboutFileBtn").addEventListener("click", () => {
    if (!state.openFilePath) return;
    $("chatInput").value = `Review and help me with file \`${state.openFilePath}\` in the active project.`;
    $("chatInput").focus();
  });

  $("toggleEditorBtn").addEventListener("click", () => {
    const hidden = $("editorPane").classList.toggle("hidden");
    $("toggleEditorBtn").classList.toggle("active-toggle", !hidden);
  });
  $("toggleTerminalBtn").addEventListener("click", () => {
    const hidden = $("terminalDrawer").classList.toggle("hidden");
    $("toggleTerminalBtn").classList.toggle("active-toggle", !hidden);
  });

  // Providers & Models
  $("providerSelect").addEventListener("change", (e) => {
    $("modelSearch").value = "";
    state.provider = e.target.value;
    state.previousInteractionId = null;
    syncInferenceControls();
    loadModelsForProvider(e.target.value);
  });
  $("modelSelect").addEventListener("change", () => {
    updateVisionWarning();
    updateFavoriteButton();
    updateSelectSuffixLogo($("modelSelect"), $("modelSelectLogo"));
    syncGlobalThinkingUI();
  });
  enhanceModelSelect($("modelSelect"));
  enhanceModelSelect($("dualPlannerModel"));
  enhanceModelSelect($("dualExecutorModel"));
  enhanceModelSelect($("switchAddModel"));
  $("favoriteModelBtn").addEventListener("click", () => {
    toggleCurrentModelFavorite();
  });
  $("modelSearch").addEventListener("input", (e) => {
    renderModelOptions(e.target.value);
    updateVisionWarning();
  });
  $("refreshModelsBtn").addEventListener("click", () =>
    loadModelsForProvider($("providerSelect").value)
  );

  // File / Image / Archive Attachments (picker, drag-and-drop, clipboard paste)
  $("attachFileBtn").addEventListener("click", () => {
    $("chatFileInput").click();
  });
  $("chatFileInput").addEventListener("change", async (e) => {
    if (e.target.files && e.target.files.length) {
      await stageFiles(e.target.files);
      e.target.value = "";
    }
  });
  $("chatInput").addEventListener("paste", async (e) => {
    const items = e.clipboardData && e.clipboardData.items ? Array.from(e.clipboardData.items) : [];
    const pastedFiles = items
      .filter((it) => it.kind === "file")
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (pastedFiles.length) {
      e.preventDefault();
      await stageFiles(pastedFiles);
    }
  });

  const agentPane = $("agentPane");
  const dropOverlay = $("dropOverlay");
  agentPane.addEventListener("dragenter", (e) => {
    e.preventDefault();
    state.dragDepth += 1;
    dropOverlay.classList.remove("hidden");
  });
  agentPane.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
  });
  agentPane.addEventListener("dragleave", (e) => {
    e.preventDefault();
    state.dragDepth = Math.max(0, state.dragDepth - 1);
    if (state.dragDepth === 0) dropOverlay.classList.add("hidden");
  });
  agentPane.addEventListener("drop", async (e) => {
    e.preventDefault();
    state.dragDepth = 0;
    dropOverlay.classList.add("hidden");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
      await stageFiles(e.dataTransfer.files);
    }
  });

  // Chat / Agent Send (NO form submission -> impossible to reload page!)
  $("newChatBtn").addEventListener("click", startNewChat);
  $("sendBtn").addEventListener("click", (e) => {
    e.preventDefault();
    handleSendChat();
  });
  // Slash-command autocomplete popover (live case-insensitive prefix filter)
  const SLASH_COMMANDS = [
    { name: "planner", command: "/planner", descKey: "slashPlannerDesc" },
    { name: "executor", command: "/executor", descKey: "slashExecutorDesc" },
  ];
  const slashPopup = $("slashAutocomplete");
  const chatInputEl = $("chatInput");
  let slashMatches = [];
  let slashActiveIdx = 0;

  const hideSlashPopup = () => {
    slashMatches = [];
    slashActiveIdx = 0;
    if (slashPopup) {
      slashPopup.classList.add("hidden");
      slashPopup.innerHTML = "";
    }
  };

  const acceptSlashCommand = (cmdObj) => {
    if (!cmdObj || !chatInputEl) return;
    chatInputEl.value = `${cmdObj.command} `;
    hideSlashPopup();
    chatInputEl.focus();
    const len = chatInputEl.value.length;
    chatInputEl.setSelectionRange(len, len);
    updateSendButtonVisibility();
  };

  const renderSlashPopup = () => {
    if (!slashPopup) return;
    if (!slashMatches.length) {
      hideSlashPopup();
      return;
    }
    slashPopup.innerHTML = "";
    slashMatches.forEach((cmd, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "slash-item" + (idx === slashActiveIdx ? " active" : "");
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", idx === slashActiveIdx ? "true" : "false");
      btn.innerHTML = `<span class="slash-item-cmd">${escapeHtml(cmd.command)}</span><span class="slash-item-desc">${escapeHtml(t(cmd.descKey))}</span>`;
      btn.addEventListener("mousedown", (ev) => {
        ev.preventDefault();
        acceptSlashCommand(cmd);
      });
      slashPopup.appendChild(btn);
    });
    slashPopup.classList.remove("hidden");
  };

  const refreshSlashPopup = () => {
    if (!chatInputEl || !slashPopup) return;
    const val = chatInputEl.value;
    const m = /^\/([^\s]*)$/.exec(val);
    if (!m) {
      hideSlashPopup();
      return;
    }
    const query = m[1].toLowerCase();
    slashMatches = SLASH_COMMANDS.filter((c) => c.name.toLowerCase().startsWith(query));
    slashActiveIdx = 0;
    renderSlashPopup();
  };

  chatInputEl.addEventListener("input", () => {
    updateSendButtonVisibility();
    refreshSlashPopup();
  });
  chatInputEl.addEventListener("keydown", (e) => {
    const popupOpen = slashPopup && !slashPopup.classList.contains("hidden") && slashMatches.length > 0;
    if (popupOpen) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        slashActiveIdx = (slashActiveIdx + 1) % slashMatches.length;
        renderSlashPopup();
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        slashActiveIdx = (slashActiveIdx - 1 + slashMatches.length) % slashMatches.length;
        renderSlashPopup();
        return;
      }
      if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey)) {
        e.preventDefault();
        acceptSlashCommand(slashMatches[slashActiveIdx] || slashMatches[0]);
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        hideSlashPopup();
        return;
      }
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      hideSlashPopup();
      handleSendChat();
    }
  });
  chatInputEl.addEventListener("blur", () => {
    setTimeout(hideSlashPopup, 120);
  });
  updateSendButtonVisibility();
  $("stopStreamBtn").addEventListener("click", () => {
    if (state.abortController) state.abortController.abort();
  });

  // Windows Terminal
  $("runTermBtn").addEventListener("click", (e) => {
    e.preventDefault();
    runTerminalCommand();
  });
  $("terminalCmdInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      runTerminalCommand();
    } else if (e.key === "ArrowUp" && state.terminalHistory.length) {
      e.preventDefault();
      state.terminalHistoryIndex = Math.max(0, state.terminalHistoryIndex - 1);
      $("terminalCmdInput").value = state.terminalHistory[state.terminalHistoryIndex] || "";
    } else if (e.key === "ArrowDown" && state.terminalHistory.length) {
      e.preventDefault();
      state.terminalHistoryIndex = Math.min(
        state.terminalHistory.length,
        state.terminalHistoryIndex + 1
      );
      $("terminalCmdInput").value = state.terminalHistory[state.terminalHistoryIndex] || "";
    }
  });
  $("terminalShellSelect").addEventListener("change", (e) => {
    $("termPromptChevron").textContent = formatShellChevron(e.target.value);
  });
  $("clearTermBtn").addEventListener("click", () => {
    $("terminalOutput").innerHTML = "";
  });
  $("sendTermToChatBtn").addEventListener("click", () => {
    if (!state.lastTerminalEntry) return;
    const e = state.lastTerminalEntry;
    $("chatInput").value = `Analyze this Windows ${e.shell} output:\nCommand: \`${e.command}\`\nCWD: \`${e.cwd}\`\nExit: ${e.exit_code}\nSTDOUT:\n\`\`\`\n${e.stdout}\n\`\`\`\nSTDERR:\n\`\`\`\n${e.stderr}\n\`\`\``;
    $("chatInput").focus();
  });

  // Front-panel Local AI Sampling Sliders (Temperature, Top-P, Min-P, Top-K)
  $("localTempRange").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    if (!Number.isNaN(v)) {
      state.localTemperature = Math.max(0, Math.min(2, v));
      syncInferenceControls();
      persistInferenceControls(false);
    }
  });
  $("localTopPRange").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    if (!Number.isNaN(v)) {
      state.localTopP = Math.max(0, Math.min(1, v));
      syncInferenceControls();
      persistInferenceControls(false);
    }
  });
  $("localMinPRange").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    if (!Number.isNaN(v)) {
      state.localMinP = Math.max(0, Math.min(1, v));
      syncInferenceControls();
      persistInferenceControls(false);
    }
  });
  $("localTopKRange").addEventListener("input", (e) => {
    const v = parseInt(e.target.value, 10);
    if (!Number.isNaN(v)) {
      state.localTopK = Math.max(1, Math.min(500, v));
      syncInferenceControls();
      persistInferenceControls(false);
    }
  });
  ["localTempRange", "localTopPRange", "localMinPRange", "localTopKRange", "maxTokensRange", "historyLimitRange"].forEach((id) => {
    const el = $(id);
    if (el) el.addEventListener("change", () => persistInferenceControls(false));
  });

  $("localQuantSelect").addEventListener("change", (e) => {
    state.localQuantization = e.target.value;
    loadLocalModels();
    scheduleAutoSave("local-params", saveLocalParams);
  });
  if ($("localAutoContinueToggle")) {
    $("localAutoContinueToggle").addEventListener("change", () => {
      scheduleAutoSave("local-params", saveLocalParams);
    });
  }
  if ($("saveLocalParamsBtn")) $("saveLocalParamsBtn").addEventListener("click", saveLocalParams);
  if ($("refreshLocalModelsBtn")) $("refreshLocalModelsBtn").addEventListener("click", loadLocalModels);
  if ($("redetectRuntimeBtn")) $("redetectRuntimeBtn").addEventListener("click", loadLocalRuntimeStatus);
  $("localRuntimePill").addEventListener("click", async () => {
    await loadLocalRuntimeStatus();
    if ($("providerSelect").value === "local") {
      await loadModelsForProvider("local");
    }
  });

  // Settings & Debug Mode controls (auto-save after 2s idle — no manual Save buttons needed)
  if ($("saveSettingsBtn")) $("saveSettingsBtn").addEventListener("click", saveSettings);
  const settingsView = $("view-settings");
  if (settingsView) {
    const onSettingsAutoInput = (ev) => {
      const target = ev.target;
      if (!target || target.id === "debugModeToggle" || target.id === "megaEmailInput" || target.id === "megaPasswordInput") return;
      if (target.closest("#dualModeCard") || target.closest("#switchModelsCard") || target.closest("#terminalSecurityCard") || target.closest("#megaSettingsCard") || target.closest("#bootstrapCard")) {
        return;
      }
      if (target.matches("input, textarea, select")) {
        scheduleAutoSave("settings", saveSettings);
      }
    };
    settingsView.addEventListener("input", onSettingsAutoInput);
    settingsView.addEventListener("change", onSettingsAutoInput);
  }
  $("debugModeToggle").addEventListener("change", (e) => {
    setDebugMode(e.target.checked, true);
  });
  document.querySelectorAll(".key-reveal-btn[data-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const inp = $(btn.dataset.target);
      if (!inp) return;
      const showing = inp.type === "text";
      inp.type = showing ? "password" : "text";
      btn.textContent = showing ? "👁" : "🙈";
    });
  });
  document.querySelectorAll(".key-clear-btn[data-field]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const field = btn.dataset.field;
      const targetId = btn.dataset.target;
      const prov = btn.dataset.provider;
      if (targetId && $(targetId)) $(targetId).value = "";
      state.clearedKeys.add(field);
      btn.disabled = true;
      try {
        const res = await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ [field]: "" }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status} clearing ${field}`);
        state.clearedKeys.delete(field);
        await loadSettings();
        await loadProvidersStatus();
        if (prov && $("providerSelect").value === prov && !isProviderConfigured(prov)) {
          const fallbackProv = CLOUD_PROVIDERS.find((p) => isProviderConfigured(p)) || "local";
          $("providerSelect").value = fallbackProv;
          state.provider = fallbackProv;
          await loadModelsForProvider(fallbackProv);
        }
      } catch (err) {
        reportError("key-clear", err, { field });
      } finally {
        btn.disabled = false;
      }
    });
  });
  if ($("geminiRotationToggle")) {
    $("geminiRotationToggle").addEventListener("change", async (e) => {
      state.geminiRotationEnabled = Boolean(e.target.checked);
      syncGeminiRotationUI();
      try {
        await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ gemini_key_rotation_enabled: state.geminiRotationEnabled }),
        });
      } catch (err) {
        reportError("gemini-rotation-save", err);
      }
    });
  }
  if ($("addGeminiKeyBtn")) {
    $("addGeminiKeyBtn").addEventListener("click", () => {
      state.geminiApiKeys.push({ id: "", label: "", key: "" });
      renderGeminiKeysList();
    });
  }
  if ($("browserToolToggle")) {
    $("browserToolToggle").addEventListener("change", async (e) => {
      state.browserToolEnabled = Boolean(e.target.checked);
      try {
        await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ browser_tool_enabled: state.browserToolEnabled }),
        });
      } catch (err) {
        reportError("browser-tool-save", err);
      }
    });
  }
  if ($("browserHeadlessToggle")) {
    $("browserHeadlessToggle").addEventListener("change", async (e) => {
      state.browserHeadless = Boolean(e.target.checked);
      try {
        await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ browser_headless: state.browserHeadless }),
        });
      } catch (err) {
        reportError("browser-headless-save", err);
      }
    });
  }
  if ($("dualPlannerProvider")) {
    $("dualPlannerProvider").addEventListener("change", (e) => {
      populateModelSelectForPicker(e.target.value, $("dualPlannerModel"), "");
    });
  }
  if ($("dualPlannerModel")) {
    $("dualPlannerModel").addEventListener("change", () => {
      updateSelectSuffixLogo($("dualPlannerModel"), $("dualPlannerModelLogo"));
    });
  }
  if ($("dualExecutorProvider")) {
    $("dualExecutorProvider").addEventListener("change", (e) => {
      populateModelSelectForPicker(e.target.value, $("dualExecutorModel"), "");
    });
  }
  if ($("dualExecutorModel")) {
    $("dualExecutorModel").addEventListener("change", () => {
      updateSelectSuffixLogo($("dualExecutorModel"), $("dualExecutorModelLogo"));
    });
  }
  if ($("switchAddProvider")) {
    $("switchAddProvider").addEventListener("change", (e) => {
      populateModelSelectForPicker(e.target.value, $("switchAddModel"), "");
    });
  }
  if ($("switchAddModel")) {
    $("switchAddModel").addEventListener("change", () => {
      updateSelectSuffixLogo($("switchAddModel"), $("switchAddModelLogo"));
    });
  }
  if ($("switchAddBtn")) {
    $("switchAddBtn").addEventListener("click", () => {
      const prov = $("switchAddProvider").value;
      const mod = $("switchAddModel").value;
      if (!prov || !mod) return;
      if (!state.switchModelsChain.some((x) => x.provider === prov && x.model === mod)) {
        state.switchModelsChain.push({ provider: prov, model: mod });
        renderSwitchChainList();
        scheduleAutoSave("switch-chain", saveSwitchChainSettings);
      }
    });
  }
  if ($("teamPlannerAddBtn")) {
    $("teamPlannerAddBtn").addEventListener("click", () => {
      const p = $("dualPlannerProvider").value;
      const m = $("dualPlannerModel").value;
      if (!p || !m) return;
      if (!state.teamPlanners.some((e) => e.provider === p && e.model === m)) {
        state.teamPlanners.push({ provider: p, model: m });
        renderTeamRoleLists();
        scheduleAutoSave("team-work", saveDualModeSettings);
      }
    });
  }
  if ($("teamExecutorAddBtn")) {
    $("teamExecutorAddBtn").addEventListener("click", () => {
      const p = $("dualExecutorProvider").value;
      const m = $("dualExecutorModel").value;
      if (!p || !m) return;
      if (!state.teamExecutors.some((e) => e.provider === p && e.model === m)) {
        state.teamExecutors.push({ provider: p, model: m });
        renderTeamRoleLists();
        scheduleAutoSave("team-work", saveDualModeSettings);
      }
    });
  }
  if ($("saveDualBtn")) {
    $("saveDualBtn").addEventListener("click", () =>
      saveDualModeSettings().catch((err) => reportError("dual-save", err))
    );
  }
  if ($("saveSwitchChainBtn")) {
    $("saveSwitchChainBtn").addEventListener("click", () =>
      saveSwitchChainSettings().catch((err) => reportError("switch-save", err))
    );
  }
  $("desktopNotificationsToggle").addEventListener("change", async (e) => {
    state.desktopNotificationsEnabled = Boolean(e.target.checked);
    if (
      state.desktopNotificationsEnabled &&
      typeof Notification !== "undefined" &&
      Notification.permission === "default"
    ) {
      Notification.requestPermission().catch((err) =>
        pushDebugEntry("DEBUG", "browser-notify-perm", String(err))
      );
    }
    try {
      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          desktop_notifications_enabled: state.desktopNotificationsEnabled,
        }),
      });
    } catch (err) {
      reportError("desktop-notifications-save", err);
    }
  });

  // Agent / Chat segmented mode toggle & persisted local inference/memory controls
  $("modeAgentBtn").addEventListener("click", () => setAgentMode(true, true));
  $("modeChatBtn").addEventListener("click", () => setAgentMode(false, true));
  if ($("globalThinkingToggle")) {
    syncGlobalThinkingUI();
    $("globalThinkingToggle").addEventListener("change", async (e) => {
      state.thinkingEnabled = Boolean(e.target.checked);
      state.localDisableThinking = !state.thinkingEnabled;
      localStorage.setItem("kenny_thinking_enabled", String(state.thinkingEnabled));
      localStorage.setItem("kenny_local_disable_thinking", String(state.localDisableThinking));
      syncGlobalThinkingUI();
      try {
        await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            thinking_enabled: state.thinkingEnabled,
            local_disable_thinking: state.localDisableThinking,
          }),
        });
      } catch (err) {
        reportError("thinking-toggle-save", err);
      }
    });
  }
  if ($("localThinkingToggle")) {
    $("localThinkingToggle").addEventListener("change", (e) => {
      // Checkbox checked = Thinking ON (disable_thinking = false); unchecked = Thinking OFF (disable_thinking = true)
      state.localDisableThinking = !e.target.checked;
      syncInferenceControls();
      persistInferenceControls(true);
    });
  }
  $("localAutoContinueToggle").addEventListener("change", (e) => {
    state.localAutoContinue = Boolean(e.target.checked);
    syncInferenceControls();
    persistInferenceControls(true);
  });
  $("maxTokensRange").addEventListener("input", (e) => {
    const val = parseInt(e.target.value, 10);
    if (!Number.isNaN(val)) {
      state.localMaxTokens = Math.max(512, Math.min(6144, val));
      syncInferenceControls();
      persistInferenceControls(false);
    }
  });
  $("historyLimitRange").addEventListener("input", (e) => {
    const val = parseInt(e.target.value, 10);
    if (!Number.isNaN(val)) {
      state.chatHistoryLimit = Math.max(2, Math.min(30, val));
      syncInferenceControls();
      persistInferenceControls(false);
    }
  });

  // Smart sticky auto-scroll: disengage immediately when user scrolls up during streaming,
  // re-engage automatically only when user scrolls back near the bottom.
  const chatScrollEl = $("chatMessages");
  state.chatLastScrollTop = chatScrollEl.scrollTop;
  chatScrollEl.addEventListener(
    "scroll",
    () => {
      const curTop = chatScrollEl.scrollTop;
      const scrolledUp = curTop < state.chatLastScrollTop - 2;
      state.chatLastScrollTop = curTop;
      if (scrolledUp) {
        state.chatAutoScroll = false;
      } else if (isChatNearBottom(chatScrollEl)) {
        state.chatAutoScroll = true;
      }
    },
    { passive: true }
  );
  chatScrollEl.addEventListener(
    "wheel",
    (e) => {
      if (e.deltaY < 0) {
        state.chatAutoScroll = false;
      }
    },
    { passive: true }
  );

  // Delegated Copy & One-Click "Apply to <filename>" actions on chat code blocks
  chatScrollEl.addEventListener("click", async (e) => {
    const copyBtn = e.target.closest(".code-copy-btn");
    if (copyBtn) {
      const codeId = copyBtn.dataset.codeId;
      const raw = window.KennyCodeBlocks ? window.KennyCodeBlocks.getRawCode(codeId) : null;
      if (raw !== null) {
        await copyTextToClipboard(raw);
        copyBtn.classList.add("copied");
        copyBtn.textContent = `✓ ${t("copiedCodeBtn")}`;
        setTimeout(() => {
          copyBtn.classList.remove("copied");
          copyBtn.textContent = `📋 ${t("copyCodeBtn")}`;
        }, 1800);
      }
      return;
    }

    const applyBtn = e.target.closest(".code-apply-btn");
    if (applyBtn) {
      const codeId = applyBtn.dataset.codeId;
      const targetPath = applyBtn.dataset.applyPath;
      const raw = window.KennyCodeBlocks ? window.KennyCodeBlocks.getRawCode(codeId) : null;
      if (!state.activeProject || !targetPath || raw === null) return;
      applyBtn.disabled = true;
      try {
        const res = await fetch(
          `/api/projects/${encodeURIComponent(state.activeProject.id)}/file`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: targetPath, content: raw }),
          }
        );
        if (!res.ok) {
          const errBody = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
          throw new Error(errBody.detail || `HTTP ${res.status}`);
        }
        applyBtn.classList.add("applied");
        applyBtn.textContent = `✓ ${t("appliedToFileBtn")} (${targetPath})`;
        if (state.openFilePath === targetPath) {
          $("editorTextarea").value = raw;
        }
        await loadExplorer(state.explorerRelPath);
      } catch (err) {
        reportError("code-apply", err, { path: targetPath });
        applyBtn.textContent = `⚠️ ${t("applyFailedBtn")}`;
      } finally {
        setTimeout(() => {
          applyBtn.disabled = false;
        }, 1200);
      }
    }
  });
  $("debugLevelFilter").addEventListener("change", renderDebugLogs);
  $("refreshDebugLogsBtn").addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    fetchBackendDebugLogs();
  });
  $("clearDebugLogsBtn").addEventListener("click", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    state.debugEntries = [];
    renderDebugLogs();
    try {
      await fetch("/api/debug/clear", { method: "POST" });
    } catch (err) {
      reportError("debug-clear", err);
    }
  });
}

function initTerminalResize() {
  const drawer = $("terminalDrawer");
  const handle = $("terminalResizeHandle");
  if (!drawer || !handle) return;

  const DEFAULT_HEIGHT = 230;
  const COLLAPSE_BODY_THRESHOLD = 60;
  const getHeaderHeight = () => {
    const hdr = drawer.querySelector(".terminal-drawer-header");
    return hdr ? Math.max(32, Math.round(hdr.getBoundingClientRect().height)) : 38;
  };
  const getMaxHeight = () => Math.max(200, Math.min(560, Math.floor(window.innerHeight * 0.65)));

  let savedHeight = (() => {
    const parsed = parseInt(localStorage.getItem("kenny_terminal_height") || String(DEFAULT_HEIGHT), 10);
    return Number.isFinite(parsed) && parsed >= 100 ? parsed : DEFAULT_HEIGHT;
  })();
  let isCollapsed = localStorage.getItem("kenny_terminal_collapsed") === "true";

  const persistTerminalLayout = () => {
    localStorage.setItem("kenny_terminal_height", String(Math.round(savedHeight)));
    localStorage.setItem("kenny_terminal_collapsed", String(Boolean(isCollapsed)));
  };

  const applyTerminalLayout = () => {
    if (isCollapsed) {
      drawer.classList.add("collapsed");
      drawer.style.height = "";
    } else {
      const minH = getHeaderHeight() + COLLAPSE_BODY_THRESHOLD;
      const clamped = Math.max(minH, Math.min(getMaxHeight(), savedHeight));
      savedHeight = clamped;
      drawer.classList.remove("collapsed");
      drawer.style.height = `${clamped}px`;
    }
  };

  applyTerminalLayout();

  let dragging = false;
  let startY = 0;
  let startHeight = DEFAULT_HEIGHT;

  const onPointerMove = (ev) => {
    if (!dragging) return;
    const headerH = getHeaderHeight();
    const proposed = startHeight + (startY - ev.clientY);
    const bodyHeight = proposed - headerH;
    if (bodyHeight < COLLAPSE_BODY_THRESHOLD) {
      isCollapsed = true;
      drawer.classList.add("collapsed");
      drawer.style.height = "";
    } else {
      isCollapsed = false;
      const clamped = Math.max(headerH + COLLAPSE_BODY_THRESHOLD, Math.min(getMaxHeight(), Math.round(proposed)));
      savedHeight = clamped;
      drawer.classList.remove("collapsed");
      drawer.style.height = `${clamped}px`;
    }
  };

  const stopDrag = () => {
    if (!dragging) return;
    dragging = false;
    handle.classList.remove("dragging");
    document.body.classList.remove("resizing-terminal");
    window.removeEventListener("pointermove", onPointerMove);
    window.removeEventListener("pointerup", stopDrag);
    window.removeEventListener("pointercancel", stopDrag);
    persistTerminalLayout();
  };

  handle.addEventListener("pointerdown", (ev) => {
    if (ev.button !== undefined && ev.button !== 0) return;
    ev.preventDefault();
    dragging = true;
    startY = ev.clientY;
    startHeight = isCollapsed ? getHeaderHeight() : drawer.getBoundingClientRect().height;
    handle.classList.add("dragging");
    document.body.classList.add("resizing-terminal");
    if (typeof handle.setPointerCapture === "function" && ev.pointerId !== undefined) {
      try {
        handle.setPointerCapture(ev.pointerId);
      } catch (_ignored) {
        // Fallback to window listeners
      }
    }
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", stopDrag);
    window.addEventListener("pointercancel", stopDrag);
  });

  handle.addEventListener("dblclick", (ev) => {
    ev.preventDefault();
    isCollapsed = !isCollapsed;
    applyTerminalLayout();
    persistTerminalLayout();
  });

  window.addEventListener("resize", () => {
    if (!isCollapsed) applyTerminalLayout();
  });
}

/* ---------- MEGA Cloud Sync & Dependency Bootstrapper ---------- */
let _bootstrapPollTimer = null;

function renderMegaState(status) {
  const pill = $("megaSidebarPill");
  const notInst = $("megaNotInstalledBox");
  const loginBox = $("megaLoginBox");
  const connBox = $("megaConnectedBox");

  if (!status) return;
  if (notInst) notInst.classList.toggle("hidden", Boolean(status.installed));
  if (loginBox) loginBox.classList.toggle("hidden", !status.installed || Boolean(status.logged_in));
  if (connBox) connBox.classList.toggle("hidden", !status.installed || !status.logged_in);

  if (status.install_hint) {
    if ($("megaInstallHintCmd")) $("megaInstallHintCmd").textContent = status.install_hint.command || "";
    if ($("megaInstallLink") && status.install_hint.url) $("megaInstallLink").href = status.install_hint.url;
  }

  if (status.logged_in) {
    if ($("megaAccountEmail")) $("megaAccountEmail").textContent = status.email || "MEGA";
    if ($("megaSandboxBadge")) $("megaSandboxBadge").textContent = status.sandbox_root || "/KennyWorkstation/";
  }

  if (pill) {
    if (!status.installed) {
      pill.textContent = "☁️ MEGA (MEGAcmd off)";
      pill.className = "runtime-badge runtime-off";
    } else if (status.logged_in) {
      pill.textContent = `☁️ MEGA · ${status.email || "Connected"}`;
      pill.className = "runtime-badge runtime-ok";
    } else {
      pill.textContent = "☁️ MEGA (Sign in)";
      pill.className = "runtime-badge runtime-off";
    }
  }
}

async function loadMegaQuota() {
  try {
    const res = await fetch("/api/mega/df");
    const data = await res.json();
    const txt = $("megaQuotaText");
    const fill = $("megaQuotaFill");
    if (!data.ok || !txt || !fill) return;
    const pct = Math.max(0, Math.min(100, Number(data.used_percent || 0)));
    const usedStr = formatBytes(data.used_bytes || 0);
    const totalStr = formatBytes(data.total_bytes || 0);
    const freeStr = formatBytes(data.free_bytes || 0);
    txt.textContent = `${usedStr} / ${totalStr} — ${freeStr} ${t("megaFreeLabel")} (${pct.toFixed(1)}%)`;
    fill.style.width = `${pct}%`;
    fill.classList.toggle("high-usage", pct >= 85 && pct < 95);
    fill.classList.toggle("critical-usage", pct >= 95);
  } catch (err) {
    reportError("mega-quota", err);
  }
}

async function loadMegaSyncs() {
  try {
    const res = await fetch("/api/mega/sync");
    const data = await res.json();
    const listEl = $("megaSyncList");
    if (!listEl) return;
    listEl.innerHTML = "";
    const syncs = (data && Array.isArray(data.syncs)) ? data.syncs : [];
    if (!syncs.length) {
      listEl.innerHTML = `<span class="muted">${escapeHtml(t("megaNoSyncs"))}</span>`;
      return;
    }
    for (const s of syncs) {
      const row = document.createElement("div");
      row.className = "mega-sync-item";
      row.innerHTML = `
        <span>${escapeHtml(s.local_path)} ⇄ ${escapeHtml(s.remote_path)}</span>
        <span class="badge">${escapeHtml(s.status || s.run_state || "SYNCED")}</span>
      `;
      listEl.appendChild(row);
    }
  } catch (err) {
    reportError("mega-sync-list", err);
  }
}

async function loadMegaStatus() {
  try {
    const res = await fetch("/api/mega/status");
    const data = await res.json();
    renderMegaState(data);
    if (data.installed && data.logged_in) {
      // Refresh quota & syncs non-blockingly
      loadMegaQuota();
      loadMegaSyncs();
    }
  } catch (err) {
    reportError("mega-status", err);
  }
}

async function handleMegaLogin() {
  const emailEl = $("megaEmailInput");
  const passEl = $("megaPasswordInput");
  const mfaEl = $("megaMfaInput");
  const errEl = $("megaLoginError");
  const btn = $("megaLoginBtn");
  if (!emailEl || !passEl || !btn) return;

  const email = emailEl.value.trim();
  const password = passEl.value;
  const mfa_code = mfaEl ? mfaEl.value.trim() : "";
  if (errEl) {
    errEl.textContent = "";
    errEl.classList.add("hidden");
  }
  if (!email || !password) {
    if (errEl) {
      errEl.textContent = "Email and password are required.";
      errEl.classList.remove("hidden");
    }
    return;
  }

  btn.disabled = true;
  try {
    const res = await fetch("/api/mega/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password, mfa_code: mfa_code || null }),
    });
    const data = await res.json();
    // Immediately clear password & 2FA from DOM inputs
    passEl.value = "";
    if (mfaEl) mfaEl.value = "";
    if (!res.ok || !data.ok) {
      if (errEl) {
        errEl.textContent = data.error || data.detail || `HTTP ${res.status}`;
        errEl.classList.remove("hidden");
      }
      if (data.requires_2fa && mfaEl) {
        mfaEl.focus();
      }
      return;
    }
    emailEl.value = "";
    await loadMegaStatus();
  } catch (err) {
    passEl.value = "";
    if (mfaEl) mfaEl.value = "";
    reportError("mega-login", err);
    if (errEl) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    }
  } finally {
    btn.disabled = false;
  }
}

async function handleMegaLogout() {
  const btn = $("megaLogoutBtn");
  if (btn) btn.disabled = true;
  try {
    await fetch("/api/mega/logout", { method: "POST" });
    await loadMegaStatus();
  } catch (err) {
    reportError("mega-logout", err);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function handleMegaSyncNow() {
  const btn = $("megaSyncNowBtn");
  const labelEl = $("megaSyncNowBtnLabel");
  const msg = $("megaSyncMsg");
  if (!btn) return;
  btn.disabled = true;
  const prevText = labelEl ? labelEl.textContent : btn.textContent;
  if (labelEl) {
    labelEl.textContent = t("megaSyncingBtn");
  } else {
    btn.textContent = t("megaSyncingBtn");
  }
  if (msg) msg.textContent = "";
  try {
    const pid = state.activeProject ? state.activeProject.id : null;
    const res = await fetch("/api/mega/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project_id: pid }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      throw new Error(data.detail || data.error || `HTTP ${res.status}`);
    }
    if (msg) msg.textContent = `✓ ${data.remote_path}`;
    await loadMegaSyncs();
    await loadMegaQuota();
  } catch (err) {
    reportError("mega-sync", err);
    if (msg) msg.textContent = `⚠️ ${err.message}`;
  } finally {
    btn.disabled = false;
    if (labelEl) {
      labelEl.textContent = prevText;
    } else {
      btn.textContent = prevText;
    }
  }
}

function renderBootstrapStatus(status) {
  if (!status) return;
  const pill = $("bootstrapStatusPill");
  if (pill) {
    const showPill = Boolean(status.running) || status.state === "installing" || status.state === "checking";
    pill.classList.toggle("hidden", !showPill);
    if (showPill) {
      pill.textContent = t("bootstrapInstallingPill");
      pill.className = "runtime-badge runtime-off";
    }
  }

  const listEl = $("bootstrapComponentsList");
  const warnEl = $("bootstrapWarningsBox");
  if (listEl && status.components) {
    listEl.innerHTML = "";
    const labels = {
      python_packages: "Python packages (requirements.txt)",
      playwright_chromium: "Playwright Chromium",
      llama_server: "llama-server binary",
    };
    for (const [key, comp] of Object.entries(status.components)) {
      const st = String(comp.status || "pending");
      const cls =
        st === "ok"
          ? "bootstrap-status-ok"
          : st === "error"
          ? "bootstrap-status-err"
          : "bootstrap-status-warn";
      const row = document.createElement("div");
      row.className = "bootstrap-comp-row";
      row.innerHTML = `
        <span>${escapeHtml(labels[key] || key)}</span>
        <span class="${cls}">${escapeHtml(st.toUpperCase())}</span>
      `;
      listEl.appendChild(row);
    }
  }
  if (warnEl) {
    const warns = Array.isArray(status.warnings) ? status.warnings : [];
    warnEl.textContent = warns.join(" ");
    warnEl.classList.toggle("hidden", !warns.length);
  }
}

async function loadBootstrapStatus() {
  try {
    const res = await fetch("/api/bootstrap/status");
    const data = await res.json();
    renderBootstrapStatus(data);
    if (data.running) {
      if (!_bootstrapPollTimer) {
        _bootstrapPollTimer = setTimeout(() => {
          _bootstrapPollTimer = null;
          loadBootstrapStatus();
        }, 3000);
      }
    }
  } catch (err) {
    reportError("bootstrap-status", err);
  }
}

async function handleBootstrapRecheck() {
  const btn = $("bootstrapRecheckBtn");
  if (btn) btn.disabled = true;
  try {
    const res = await fetch("/api/bootstrap/recheck", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ auto_install: true }),
    });
    const data = await res.json();
    renderBootstrapStatus(data);
    setTimeout(() => loadBootstrapStatus(), 1500);
  } catch (err) {
    reportError("bootstrap-recheck", err);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function openCapabilitiesModal() {
  const modal = $("capabilitiesModal");
  if (modal) modal.classList.remove("hidden");
}

function closeCapabilitiesModal() {
  const modal = $("capabilitiesModal");
  if (modal) modal.classList.add("hidden");
}

function openRemoveProjectModal() {
  const proj = state.activeProject;
  if (!proj) return;
  const msgEl = $("removeProjectConfirmMsg");
  const pathEl = $("removeProjectPathPreview");
  const errEl = $("removeProjectError");
  if (msgEl) {
    msgEl.textContent =
      `Видалити проєкт «${proj.name}» зі списку Kenny? ` +
      `Ваша папка на комп'ютері та всі файли в ній залишаться недоторканими.`;
  }
  if (pathEl) pathEl.textContent = proj.path;
  if (errEl) {
    errEl.textContent = "";
    errEl.classList.add("hidden");
  }
  const modal = $("removeProjectModal");
  if (modal) modal.classList.remove("hidden");
}

function closeRemoveProjectModal() {
  const modal = $("removeProjectModal");
  if (modal) modal.classList.add("hidden");
}

async function confirmRemoveActiveProject() {
  const proj = state.activeProject;
  if (!proj) return;
  const btn = $("confirmRemoveProjectBtn");
  const errEl = $("removeProjectError");
  if (btn) btn.disabled = true;
  if (errEl) {
    errEl.textContent = "";
    errEl.classList.add("hidden");
  }
  try {
    const res = await fetch(`/api/projects/${encodeURIComponent(proj.id)}`, {
      method: "DELETE",
    });
    const data = await res.json();
    if (!res.ok || !data.removed) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    closeRemoveProjectModal();
    state.currentSessionId = null;
    state.previousInteractionId = null;
    state.messages = [];
    state.openFilePath = null;
    $("editorTextarea").classList.add("hidden");
    $("editorEmptyState").classList.remove("hidden");
    $("editorFilePath").textContent = "—";
    await loadProjects();
  } catch (err) {
    reportError("project-remove", err);
    if (errEl) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    }
  } finally {
    if (btn) btn.disabled = false;
  }
}

function parseRuleLines(txt) {
  return String(txt || "")
    .replace(/\r/g, "")
    .split("\n")
    .filter((ln) => ln.trim().length > 0);
}

function syncTerminalSecurityUI(opts = {}) {
  const syncTextareas = opts.syncTextareas !== false;
  const turboToggle = $("terminalTurboToggle");
  const turboWarn = $("terminalTurboWarnBadge");
  const turboPill = $("turboModeIndicator");
  const blInput = $("terminalBlacklistInput");
  const wlToggle = $("terminalWhitelistToggle");
  const wlInput = $("terminalWhitelistInput");

  const turboOn = Boolean(state.terminalTurboMode);
  if (turboToggle) turboToggle.checked = turboOn;
  if (turboWarn) turboWarn.classList.toggle("hidden", !turboOn);
  if (turboPill) turboPill.classList.toggle("hidden", !turboOn || !state.agentMode);
  if (blInput && syncTextareas) {
    blInput.value = (state.terminalBlacklist || []).join("\n");
  }
  if (wlToggle) wlToggle.checked = Boolean(state.terminalWhitelistEnabled);
  if (wlInput) {
    if (syncTextareas) {
      wlInput.value = (state.terminalWhitelist || []).join("\n");
    }
    wlInput.disabled = !state.terminalWhitelistEnabled;
  }
}

async function saveTerminalSecuritySettings(opts = {}) {
  const syncTextareas = Boolean(opts.syncTextareas);
  const turbo = Boolean($("terminalTurboToggle") && $("terminalTurboToggle").checked);
  const blRaw = $("terminalBlacklistInput") ? $("terminalBlacklistInput").value : (state.terminalBlacklist || []).join("\n");
  const wlEnabled = Boolean($("terminalWhitelistToggle") && $("terminalWhitelistToggle").checked);
  const wlRaw = $("terminalWhitelistInput") ? $("terminalWhitelistInput").value : (state.terminalWhitelist || []).join("\n");

  const blList = parseRuleLines(blRaw);
  const wlList = parseRuleLines(wlRaw);
  state.terminalTurboMode = turbo;
  state.terminalBlacklist = blList;
  state.terminalWhitelistEnabled = wlEnabled;
  state.terminalWhitelist = wlList;

  const btn = $("saveTerminalSecurityBtn");
  const msg = $("terminalSecurityMsg");
  if (btn) btn.disabled = true;
  try {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        terminal_turbo_mode: turbo,
        terminal_blacklist: blList,
        terminal_whitelist_enabled: wlEnabled,
        terminal_whitelist: wlList,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status} saving terminal security settings`);
    const updated = await res.json();
    state.terminalTurboMode = Boolean(updated.terminal_turbo_mode);
    state.terminalBlacklist = Array.isArray(updated.terminal_blacklist) ? updated.terminal_blacklist : [];
    state.terminalWhitelistEnabled = Boolean(updated.terminal_whitelist_enabled);
    state.terminalWhitelist = Array.isArray(updated.terminal_whitelist) ? updated.terminal_whitelist : [];
    syncTerminalSecurityUI({ syncTextareas });
    if (msg) {
      msg.textContent = t("savedMsg");
      setTimeout(() => {
        if (msg.textContent === t("savedMsg")) msg.textContent = "";
      }, 2200);
    }
  } catch (err) {
    reportError("terminal-security-save", err);
    if (msg) msg.textContent = `⚠️ ${err.message}`;
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function loadAppVersion() {
  const el = $("settingsVersionFooter");
  if (!el) return;
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const data = await res.json();
    const ver = String(data.version || "").trim().replace(/^v/i, "");
    if (ver) el.textContent = `v${ver}`;
  } catch (err) {
    reportError("app-version", err);
  }
}

async function boot() {
  bindEvents();
  loadAppVersion();
  initTerminalResize();
  if ($("turboModeIndicator")) $("turboModeIndicator").addEventListener("click", () => switchView("settings"));
  if ($("terminalBlacklistInput")) {
    $("terminalBlacklistInput").addEventListener("input", () => {
      state.terminalBlacklist = parseRuleLines($("terminalBlacklistInput").value);
      scheduleAutoSave("terminal-security", () => saveTerminalSecuritySettings({ syncTextareas: false }));
    });
  }
  if ($("terminalWhitelistInput")) {
    $("terminalWhitelistInput").addEventListener("input", () => {
      state.terminalWhitelist = parseRuleLines($("terminalWhitelistInput").value);
      scheduleAutoSave("terminal-security", () => saveTerminalSecuritySettings({ syncTextareas: false }));
    });
  }
  if ($("terminalTurboToggle")) {
    $("terminalTurboToggle").addEventListener("change", () => {
      state.terminalTurboMode = Boolean($("terminalTurboToggle").checked);
      syncTerminalSecurityUI({ syncTextareas: false });
      scheduleAutoSave("terminal-security", () => saveTerminalSecuritySettings({ syncTextareas: false }));
    });
  }
  if ($("terminalWhitelistToggle")) {
    $("terminalWhitelistToggle").addEventListener("change", () => {
      state.terminalWhitelistEnabled = Boolean($("terminalWhitelistToggle").checked);
      syncTerminalSecurityUI({ syncTextareas: false });
      scheduleAutoSave("terminal-security", () => saveTerminalSecuritySettings({ syncTextareas: false }));
    });
  }
  if ($("saveTerminalSecurityBtn")) {
    $("saveTerminalSecurityBtn").addEventListener("click", () =>
      saveTerminalSecuritySettings({ syncTextareas: true })
    );
  }
  if ($("megaSidebarPill")) $("megaSidebarPill").addEventListener("click", () => switchView("settings"));
  if ($("bootstrapStatusPill")) $("bootstrapStatusPill").addEventListener("click", () => switchView("settings"));
  if ($("megaRefreshBtn")) $("megaRefreshBtn").addEventListener("click", () => loadMegaStatus());
  if ($("megaRecheckBtn")) $("megaRecheckBtn").addEventListener("click", () => loadMegaStatus());
  if ($("megaLoginBtn")) $("megaLoginBtn").addEventListener("click", handleMegaLogin);
  if ($("megaLogoutBtn")) $("megaLogoutBtn").addEventListener("click", handleMegaLogout);
  if ($("megaSyncNowBtn")) $("megaSyncNowBtn").addEventListener("click", handleMegaSyncNow);
  if ($("bootstrapRecheckBtn")) $("bootstrapRecheckBtn").addEventListener("click", handleBootstrapRecheck);

  // "Що вміє Kenny" modal listeners (button, X, backdrop, Esc)
  if ($("closeCapabilitiesBtn")) $("closeCapabilitiesBtn").addEventListener("click", closeCapabilitiesModal);
  if ($("closeCapabilitiesXBtn")) $("closeCapabilitiesXBtn").addEventListener("click", closeCapabilitiesModal);
  if ($("capabilitiesModal")) {
    $("capabilitiesModal").addEventListener("click", (ev) => {
      if (ev.target === $("capabilitiesModal")) closeCapabilitiesModal();
    });
  }

  // Safe Remove Project modal listeners (never deletes folder on PC)
  if ($("removeProjectBtn")) $("removeProjectBtn").addEventListener("click", openRemoveProjectModal);
  if ($("cancelRemoveProjectBtn")) $("cancelRemoveProjectBtn").addEventListener("click", closeRemoveProjectModal);
  if ($("closeRemoveProjectXBtn")) $("closeRemoveProjectXBtn").addEventListener("click", closeRemoveProjectModal);
  if ($("confirmRemoveProjectBtn")) $("confirmRemoveProjectBtn").addEventListener("click", confirmRemoveActiveProject);
  if ($("removeProjectModal")) {
    $("removeProjectModal").addEventListener("click", (ev) => {
      if (ev.target === $("removeProjectModal")) closeRemoveProjectModal();
    });
  }

  // Diff Review modal listeners (X, backdrop, filter tabs, Revert Changes, Esc)
  if ($("closeDiffReviewBtn")) $("closeDiffReviewBtn").addEventListener("click", closeDiffReviewModal);
  if ($("diffReviewRevertBtn")) $("diffReviewRevertBtn").addEventListener("click", revertActiveDiffRun);
  if ($("diffReviewModal")) {
    $("diffReviewModal").addEventListener("click", (ev) => {
      if (ev.target === $("diffReviewModal")) closeDiffReviewModal();
    });
  }
  if ($("diffReviewFilterBar")) {
    $("diffReviewFilterBar").querySelectorAll(".diff-filter-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        _activeDiffFilter = tab.dataset.filter || "all";
        renderDiffReviewBody();
      });
    });
  }

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      closeDiffReviewModal();
      closeCapabilitiesModal();
      closeRemoveProjectModal();
    } else if ((ev.ctrlKey || ev.metaKey) && !ev.altKey && ev.key.toLowerCase() === "b") {
      ev.preventDefault();
      setSidebarCollapsed(!state.sidebarCollapsed, true);
    }
  });

  applyUiTheme(state.uiTheme, false);
  setSidebarCollapsed(state.sidebarCollapsed, false);
  window.addEventListener("focus", reportWindowFocusState);
  window.addEventListener("blur", reportWindowFocusState);
  document.addEventListener("visibilitychange", reportWindowFocusState);
  reportWindowFocusState();
  try {
    await loadSettings();
  } catch (err) {
    reportError("boot-settings", err);
  }
  applyTranslations();
  try {
    await loadProvidersStatus();
    await loadLocalRuntimeStatus();
    await loadModelsForProvider($("providerSelect").value);
    await loadProjects();
    // Non-blocking background checks for MEGA Cloud & Dependency Bootstrapper
    loadMegaStatus().catch((err) => reportError("boot-mega", err));
    loadBootstrapStatus().catch((err) => reportError("boot-bootstrap", err));
    if (state.debugMode) {
      await fetchBackendDebugLogs();
    }
  } catch (err) {
    reportError("boot", err);
  }
  startLifecycleHeartbeat();
}

const KENNY_TAB_ID =
  (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `tab_${Date.now()}_${Math.random().toString(16).slice(2)}`);

let _lifecycleTimer = null;

function sendLifecycleHeartbeat() {
  fetch("/api/lifecycle/heartbeat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tab_id: KENNY_TAB_ID }),
    keepalive: true,
  }).catch(() => {});
}

function sendLifecycleTabClosed() {
  const payload = JSON.stringify({ tab_id: KENNY_TAB_ID });
  if (typeof navigator !== "undefined" && typeof navigator.sendBeacon === "function") {
    const blob = new Blob([payload], { type: "application/json" });
    navigator.sendBeacon("/api/lifecycle/tab-closed", blob);
  } else {
    fetch("/api/lifecycle/tab-closed", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload,
      keepalive: true,
    }).catch(() => {});
  }
}

function startLifecycleHeartbeat() {
  sendLifecycleHeartbeat();
  if (_lifecycleTimer) clearInterval(_lifecycleTimer);
  _lifecycleTimer = setInterval(sendLifecycleHeartbeat, 4000);
  window.addEventListener("pagehide", sendLifecycleTabClosed);
}

document.addEventListener("DOMContentLoaded", boot);
