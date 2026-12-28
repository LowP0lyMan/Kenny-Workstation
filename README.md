<div align="center">

<img src="icons/App_logo.png" alt="Kenny Workstation Logo" width="128" height="128" />

# Kenny Workstation

**Your local & cloud AI workspace — minus the clutter.**
A fast, self-contained AI agent environment with terminal, code editor, Office document tools, browser automation, and local GGUF models.

<p>
  <img alt="Platform Windows" src="https://img.shields.io/badge/Windows-10%20%7C%2011%20x64-0078D4?style=flat-square" />
  <img alt="Platform Linux" src="https://img.shields.io/badge/Linux-x86__64%20AppImage-FCC624?style=flat-square&logoColor=000" />
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img alt="FastAPI" src="https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" />
</p>
<p>
  <img alt="Local Models" src="https://img.shields.io/badge/Local%20AI-llama.cpp%20%28CUDA%20%2F%20CPU%29-39E060?style=flat-square" />
  <img alt="Browser Tool" src="https://img.shields.io/badge/Browser-Playwright-2EAD33?style=flat-square" />
  <img alt="UI" src="https://img.shields.io/badge/UI-Local%20Web%20%7C%20No%20Electron-555555?style=flat-square" />
  <img alt="Languages" src="https://img.shields.io/badge/Languages-EN%20%7C%20UK-2ea44f?style=flat-square" />
</p>

<p>
  <a href="#install">Install</a> ·
  <a href="#features">Features</a> ·
  <a href="#providers">Providers</a> ·
  <a href="#routing-modes">Modes</a> ·
  <a href="#run-from-source">Run from Source</a> ·
  <a href="#privacy--security">Privacy</a>
</p>

<p>
  <strong>English</strong> · <a href="README.uk.md">Українська</a>
</p>

<p>
  <img src="screenshoots/screenshot-1.png" alt="Kenny Workstation Screenshot 1" width="900" />
</p>
<p>
  <img src="screenshoots/screenshot-2.png" alt="Kenny Workstation Screenshot 2" width="900" />
</p>

</div>

---

> [!NOTE]
> **First-run notice.** On Windows, `KennySetup.exe` is unsigned, so Windows SmartScreen may show a warning on first launch (`More info` → `Run anyway`). All Python packages, Playwright Chromium, and the official `llama-server` binary are downloaded automatically on first startup when online (except optional **MEGAcmd**).

> [!WARNING]
> **Early Alpha Notice**
> Kenny is in active early development. You may run into bugs, unexpected agent behavior, or breaking changes between updates.
> Agent mode can execute terminal commands and control a browser — keep confirmations enabled if you are testing unfamiliar tasks.
>
> **Found a bug?** Please report it via **[GitHub Issues](https://github.com/LowP0lyMan/Kenny-Workstation/issues/new?template=bug_report.md)** and include the steps to reproduce, the model/provider you used, and any error output (with API keys removed).

> [!WARNING]
> **API keys & rotation.** All API keys are stored strictly locally in `.kenny/config.json`. Optional Google API key rotation is **OFF** by default — enabling it to bypass rate limits may violate Google's Terms of Service. Use at your own risk.

---

## Install

### Windows (`KennySetup.exe`)
1. Download `KennySetup.exe` from the repository's **Releases** page.
2. Run `KennySetup.exe` (UI supports **UKR / ENG** in the top-right corner).
3. The installer checks for **Python 3.10+**, lets you choose the install directory, and optionally creates **Desktop** and **Start Menu** shortcuts with the full-resolution icon.
4. Kenny launches silently **without a console window** and shuts down cleanly when you close the last browser tab.
5. Re-running `KennySetup.exe` on an existing installation reveals a built-in **Uninstall** button.

### Linux (`Kenny-x86_64.AppImage`)
Make the file executable and run it:

```bash
chmod +x Kenny-x86_64.AppImage
./Kenny-x86_64.AppImage
```

Optional system integration (copies to `~/.local/bin/`, creates menu entry and Desktop shortcut with the `512×512` icon):

```bash
./Kenny-x86_64.AppImage --install
./Kenny-x86_64.AppImage --uninstall          # keep user data
./Kenny-x86_64.AppImage --uninstall --purge  # remove user data too
```

On minimal/headless Linux systems without FUSE (`libfuse2`):

```bash
./Kenny-x86_64.AppImage --appimage-extract-and-run --headless --host 0.0.0.0 --port 8765
```

> **Note for local models on Debian/Ubuntu:** `llama-server` requires `libgomp1` (`sudo apt install libgomp1`). Kenny automatically detects if it is missing and displays a warning.

---

## Features

| Area | What's included |
| --- | --- |
| **AI Agent & Chat** | Tool-calling agent loop with interleaved chronological text/tool cards, smart sticky auto-scroll, Thinking/Reasoning toggle, and XML `<invoke>` fallback parser |
| **Project Workspace** | Multi-project switcher, file tree explorer, inline code editor, and universal desktop **Open** button (`os.startfile` / `xdg-open` / `open`) |
| **Built-in Terminal** | PowerShell / CMD / Bash integration with blacklist/whitelist policy, inline command approval cards, optional **Turbo** mode, and one-click output copy |
| **Local GGUF Models** | Managed `llama-server` engine (CUDA on NVIDIA GPUs, CPU fallback), quantization-separated model IDs, persistent sampling sliders, and auto-continue for long outputs |
| **Office Documents** | Native creation and reading of **Word (`.docx`)**, **Excel (`.xlsx` with real formulas)**, **PowerPoint (`.pptx`)**, and **Visio (`.vsdx`)** with tolerant JSON parsing and self-correction retries |
| **Browser Automation** | Lightweight Playwright integration using compact Accessibility Tree snapshots (`browser_open`, `browser_snapshot`, `browser_click`, `browser_type`, `browser_scroll`, `browser_back`) |
| **Attachments & Visuals** | `.zip` / `.7z` / `.rar` archive inspection, image vision routing (with graceful fallback for text-only models), OCR (`rapidocr-onnxruntime`), and offline HTML→PNG/JPG/PDF rendering |
| **Dynamic Model Discovery** | Live `/models` fetching with 12–24h disk cache (`models_cache.json`), per-provider `Free only` / `All models` filter, and automatic skipping of unconfigured providers |
| **Auto-Save & Themes** | 2-second debounced auto-save across Settings (no manual Save buttons), Light / Dark / AMOLED themes, and **English / Ukrainian** UI localization |
| **MEGA Cloud Sync** | Optional project sync via local **MEGAcmd** (never required for core functionality) |

---

## Providers

Configure only the providers you need in **Settings** — unconfigured providers are automatically muted in the UI and generate zero network requests.

| Provider | Type | Dynamic `/models` | Notes |
| --- | --- | :---: | --- |
| **Google Gemini (AI Studio)** | Cloud | Yes | Optional multi-key rotation (default OFF) + Thinking budget control |
| **OpenRouter** | Cloud | Yes | Public catalog, `Free only` filter enabled by default, graceful reasoning fallback |
| **Groq** | Cloud | Yes | Native OpenAI-compatible tool calling, fast inference |
| **Mistral** | Cloud | Yes | Coding & chat models (`codestral-latest`, `mistral-small-latest`, etc.) |
| **Cerebras** | Cloud | Yes | High-throughput OpenAI-compatible inference |
| **Cloudflare Workers AI** | Cloud | Yes | Requires `Account ID` + `API Token`; non-chat models automatically filtered out |
| **Z.ai (Zhipu)** | Cloud | Yes | GLM chat & flash models |
| **Local Models** | Local | Auto-scan | Managed `llama-server` (`.gguf` models, separate entries per quantization) |

---

## Routing Modes

- **Single Provider** — uses only the selected provider and model. Never silently switches models on failure or quota exhaustion.
- **Team Work** — multi-model **Planners** and **Executors** fallback chains with smart anti-loop protection and direct slash commands:
  - `/planner <prompt>` — route directly to the Planners chain
  - `/executor <prompt>` — route directly to the Executors chain
  - No prefix — runs `Planner → Executor` automatically
- **Switch Models** — explicit user-configured fallback chain that switches only across models you added when hitting `429`, timeouts, or upstream errors.

---

## Run from Source

Requires **Python 3.10+** (recommended **3.11–3.13**). Core dependencies install automatically on first run from `requirements.txt`.

### Windows
```powershell
git clone <repo-url>
cd Kenny
.\start_kenny.bat
```
*(Pass `--console` to `start_kenny.bat` if you want a visible debug console.)*

### Linux / macOS
```bash
git clone <repo-url>
cd Kenny
chmod +x start_kenny.sh
./start_kenny.sh
```

Or launch directly with Python:
```bash
python3 run.py --host 127.0.0.1 --port 8765
```

---

## Auto-Bootstrap

On first startup (when online), Kenny automatically checks and installs:
1. All Python packages listed in `requirements.txt` (including PEP 668 handling on Debian/Ubuntu)
2. Headless **Playwright Chromium** binary
3. Official **`llama-server`** binary (CUDA on supported NVIDIA systems, CPU fallback otherwise)

**MEGAcmd** is optional and not installed automatically.

---

## Privacy & Security

- **Zero telemetry:** Kenny makes no analytics or tracking calls.
- **Local storage only:** API keys, settings, chat sessions, and cached model lists stay inside `.kenny/` on your machine.
- **Safe command execution:** Potentially destructive terminal commands and browser actions require explicit inline approval unless **Turbo** mode is enabled.
- **Clean repository:** No pre-bundled API keys, sessions, caches, or user paths.

---

<div align="center">
  <sub>Kenny Workstation · Built with Python, FastAPI, llama.cpp & Playwright</sub>
</div>
