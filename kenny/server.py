"""FastAPI web server and REST/SSE API for Kenny AI Agent Environment."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import httpx

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("kenny.server")

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .agent import (
    KennyToolkit,
    build_continuation_messages,
    deduplicate_continuation_overlap,
    extract_continuation_tail,
    run_agent_stream,
    trim_chat_history,
)
from .attachments import AttachmentStore
from .bootstrap import DependencyBootstrapper
from .browser_tool import BrowserTool
from .config import (
    BASE_DIR,
    CLOUD_PROVIDERS,
    FAVORITE_CAPABLE_PROVIDERS,
    KennySettings,
    default_favorite_models,
    default_provider_free_only,
    get_effective_gemini_keys,
    load_settings,
    mask_key,
    normalize_gemini_api_keys,
    normalize_provider_ref,
    normalize_role_chain,
    normalize_switch_chain,
    resolve_history_limit,
    save_settings,
)
from .model_catalog import (
    DEFAULT_CLOUD_MAX_TOKENS,
    PRICING_REPORTED_BY_PROVIDER,
    ModelCatalogManager,
    has_provider_credentials,
)
from .debug import (
    clear_debug_logs,
    env_debug_enabled,
    get_debug_logs,
    install_debug_logging,
    is_debug_enabled,
    record_debug,
    set_debug_enabled,
)
from .fallback import (
    FallbackAttempt,
    build_fallback_candidates,
    format_fallback_summary_error,
    get_installed_local_model_ids,
    is_empty_or_timeout_error,
    is_fallback_eligible_error,
)
from .local_models import (
    ALLOWED_LOCAL_MODELS,
    SUPPORTED_QUANTIZATIONS,
    LocalModelManager,
    ModelNotAllowedError,
)
from .mega_client import MegaClient, MegaError, MegaSandboxError
from .notifier import notify_desktop_background, sanitize_notification_text
from .office_tools import OFFICE_MIME_TYPES
from .models import (
    ChatMessage,
    ChatRequest,
    FavoriteToggleRequest,
    LocalSamplingParams,
    ModelInfo,
    ProviderName,
    SettingsUpdate,
)
from .projects import ProjectManager
from .run_tracker import (
    find_run_manifest,
    get_run_diff,
    list_runs,
    make_message_run_summary,
    revert_last_run,
    revert_run,
    start_run,
)
from .providers import (
    BaseProvider,
    CerebrasProvider,
    CloudflareWorkersAIProvider,
    GeminiProvider,
    GroqProvider,
    LocalProvider,
    MistralProvider,
    OpenRouterProvider,
    ProviderError,
    QuotaExceededError,
    UpstreamProviderError,
    ZaiProvider,
)
from .providers.local import LlamaServerManager
from .rate_limiter import format_quota_exceeded_message, is_rate_limit_error
from .storage import SessionStore
from .terminal import ShellType, WindowsTerminal
from .terminal_policy import TerminalApprovalManager, normalize_rule_list

STATIC_DIR = Path(__file__).resolve().parent / "static"


class TerminalExecRequest(BaseModel):
    command: str = Field(..., description="Terminal command to execute")
    shell: ShellType | None = None


class OpenFileRequest(BaseModel):
    path: str | None = Field(default=None, description="Relative path or filename inside the workspace")
    project_id: str | None = Field(default=None)
    scope: str | None = Field(default=None)
    session_id: str | None = Field(default=None)
    attachment_id: str | None = Field(default=None)
    cwd: str | None = None
    timeout: float = 30.0


class CreateSessionRequest(BaseModel):
    provider: ProviderName = "gemini"
    model: str = "gemini-4-hydrogen"
    title: str = "New Task"
    project_id: str | None = None


class CreateProjectRequest(BaseModel):
    name: str = ""
    path: str
    create_if_missing: bool = True


class PickFolderRequest(BaseModel):
    initial_dir: str | None = None
    title: str = "Select Project Folder"


class WriteFileRequest(BaseModel):
    path: str
    content: str


class CreateFolderRequest(BaseModel):
    path: str


class LocalDownloadRequest(BaseModel):
    quantization: str | None = None


class MegaLoginRequest(BaseModel):
    email: str = Field(min_length=1)
    password: str = Field(min_length=1)
    mfa_code: str | None = None


class MegaSyncRequest(BaseModel):
    project_id: str | None = None


class MegaDeleteProposalRequest(BaseModel):
    remote_path: str = Field(min_length=1)


class MegaDeleteConfirmRequest(BaseModel):
    confirmation_id: str = Field(min_length=1)
    remote_path: str | None = None
    cancel: bool = False


class BootstrapRecheckRequest(BaseModel):
    auto_install: bool = True


class TerminalConfirmRequest(BaseModel):
    approval_id: str = Field(min_length=1)
    approved: bool


class LifecycleTabRequest(BaseModel):
    tab_id: str = Field(min_length=1, max_length=128)


_SHUTDOWN_CALLBACK: Any | None = None


def register_shutdown_callback(callback: Any | None) -> None:
    """Register a callable invoked when the last active browser tab closes."""
    global _SHUTDOWN_CALLBACK
    _SHUTDOWN_CALLBACK = callback


def create_app(
    *,
    models_dir: Path | None = None,
    sessions_dir: Path | None = None,
    workspace_dir: Path | None = None,
    projects_file: Path | None = None,
    llama_bin_dir: Path | None = None,
    uploads_dir: Path | None = None,
    auto_start_local_server: bool = False,
    mega_client: MegaClient | None = None,
    bootstrapper: DependencyBootstrapper | None = None,
    provider_factory: Any | None = None,
    models_cache_path: Path | None = None,
) -> FastAPI:
    ws_dir = (workspace_dir or BASE_DIR).resolve()
    outputs_dir = (ws_dir / "outputs").resolve() if workspace_dir else (BASE_DIR / "outputs").resolve()
    project_manager = ProjectManager(projects_file=projects_file, default_workspace=ws_dir)
    active_project = project_manager.get_active()
    active_root = Path(active_project.path).resolve() if active_project else ws_dir

    model_manager = LocalModelManager(models_dir=models_dir)
    model_catalog = ModelCatalogManager(cache_path=models_cache_path)
    llama_server_manager = LlamaServerManager(bin_dir=llama_bin_dir)
    mega = mega_client or MegaClient()
    dep_bootstrapper = bootstrapper or DependencyBootstrapper(
        llama_server_manager=llama_server_manager,
    )
    attachment_store = AttachmentStore(uploads_dir=uploads_dir)
    session_store = SessionStore(sessions_dir=sessions_dir)
    terminal = WindowsTerminal(initial_cwd=active_root)
    terminal_approval_manager = TerminalApprovalManager()
    initial_settings = load_settings()
    browser_tool = BrowserTool(headless=bool(initial_settings.browser_headless))
    toolkit = KennyToolkit(
        workspace_dir=active_root,
        terminal=terminal,
        mega_client=mega,
        render_output_dir=None if active_project else outputs_dir,
        terminal_approval_manager=terminal_approval_manager,
        browser_tool=browser_tool,
    )

    active_tabs: dict[str, float] = {}
    seen_any_tab = False
    pending_shutdown_task: asyncio.Task[None] | None = None
    shutdown_triggered = False

    def _auto_shutdown_enabled() -> bool:
        return os.environ.get("KENNY_AUTO_SHUTDOWN", "0").strip() == "1"

    def _prune_stale_tabs(now_mono: float, stale_after_s: float = 30.0) -> None:
        stale_ids = [tid for tid, ts in active_tabs.items() if (now_mono - ts) > stale_after_s]
        for tid in stale_ids:
            active_tabs.pop(tid, None)

    def _trigger_shutdown() -> None:
        nonlocal shutdown_triggered
        if shutdown_triggered:
            return
        shutdown_triggered = True
        cb = _SHUTDOWN_CALLBACK
        if callable(cb):
            cb()

    async def _delayed_shutdown(grace_s: float) -> None:
        try:
            await asyncio.sleep(grace_s)
        except asyncio.CancelledError:
            return
        _prune_stale_tabs(time.monotonic())
        if _auto_shutdown_enabled() and seen_any_tab and not active_tabs:
            _trigger_shutdown()

    async def _lifecycle_watchdog() -> None:
        try:
            while not shutdown_triggered:
                await asyncio.sleep(10.0)
                if not _auto_shutdown_enabled() or not seen_any_tab:
                    continue
                _prune_stale_tabs(time.monotonic())
                if not active_tabs:
                    _trigger_shutdown()
                    return
        except asyncio.CancelledError:
            return

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        warmup_task: asyncio.Task[Any] | None = None
        bootstrap_task: asyncio.Task[Any] | None = None
        watchdog_task: asyncio.Task[Any] | None = None
        if auto_start_local_server:
            s = load_settings()
            bootstrap_task = asyncio.create_task(dep_bootstrapper.run_check(auto_install=True))
            warmup_task = asyncio.create_task(
                llama_server_manager.warmup_default_model(
                    model_manager,
                    preferred_quantization=s.local_quantization,
                )
            )
            if _auto_shutdown_enabled():
                watchdog_task = asyncio.create_task(_lifecycle_watchdog())
        try:
            yield
        finally:
            for bg_task in (pending_shutdown_task, watchdog_task, bootstrap_task, warmup_task):
                if bg_task is not None and not bg_task.done():
                    bg_task.cancel()
                    await asyncio.gather(bg_task, return_exceptions=True)
            await browser_tool.close()
            llama_server_manager.stop()

    app = FastAPI(title="Kenny AI Agent Environment", version=__version__, lifespan=lifespan)
    install_debug_logging()
    set_debug_enabled(initial_settings.debug_mode or env_debug_enabled())

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def debug_request_middleware(request: Request, call_next):
        t0 = time.monotonic()
        try:
            response = await call_next(request)
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            if response.status_code >= 400 and request.url.path.startswith("/api/"):
                record_debug(
                    "http",
                    f"{request.method} {request.url.path} -> HTTP {response.status_code} ({elapsed_ms}ms)",
                    level="ERROR" if response.status_code >= 500 else "WARNING",
                    details={
                        "method": request.method,
                        "path": request.url.path,
                        "http_status": response.status_code,
                        "elapsed_ms": elapsed_ms,
                    },
                )
            return response
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            tb = traceback.format_exc()
            logger.error("[Server] Unhandled exception on %s %s: %s\n%s", request.method, request.url.path, exc, tb)
            record_debug(
                "server",
                f"Unhandled 500 on {request.method} {request.url.path}: {exc}",
                level="ERROR",
                details={"http_status": 500, "elapsed_ms": elapsed_ms, "traceback": tb},
            )
            return JSONResponse(
                status_code=500,
                content={
                    "detail": str(exc),
                    "traceback": tb if is_debug_enabled() else None,
                },
            )

    def _sync_active_workspace() -> None:
        proj = project_manager.get_active()
        root = Path(proj.path).resolve() if proj else ws_dir
        root.mkdir(parents=True, exist_ok=True)
        toolkit.workspace_dir = root
        toolkit.render_output_dir = None if proj else outputs_dir
        terminal.cwd = root

    app.state.project_manager = project_manager
    app.state.model_manager = model_manager
    app.state.model_catalog = model_catalog
    app.state.llama_server_manager = llama_server_manager
    app.state.attachment_store = attachment_store
    app.state.session_store = session_store
    app.state.terminal = terminal
    app.state.toolkit = toolkit
    app.state.browser_tool = browser_tool
    app.state.client_window_focused = False

    def _get_provider(
        name: ProviderName,
        settings: KennySettings,
        local_params: LocalSamplingParams | None = None,
    ) -> BaseProvider:
        if provider_factory is not None:
            return provider_factory(name, settings, local_params)
        if name == "gemini":
            if settings.gemini_key_rotation_enabled:
                return GeminiProvider(
                    settings.gemini_api_key,
                    api_keys=get_effective_gemini_keys(settings),
                    key_rotation_enabled=True,
                )
            return GeminiProvider(settings.gemini_api_key)
        if name == "openrouter":
            return OpenRouterProvider(settings.openrouter_api_key)
        if name == "groq":
            return GroqProvider(settings.groq_api_key)
        if name == "mistral":
            return MistralProvider(settings.mistral_api_key)
        if name == "cerebras":
            return CerebrasProvider(settings.cerebras_api_key)
        if name == "cloudflare":
            return CloudflareWorkersAIProvider(
                settings.cloudflare_account_id,
                settings.cloudflare_api_token,
            )
        if name == "zai":
            return ZaiProvider(settings.zai_api_key)
        if name == "local":
            quant = (local_params.quantization if local_params and local_params.quantization else settings.local_quantization)
            temp = (local_params.temperature if local_params and local_params.temperature is not None else settings.local_temperature)
            top_p = (local_params.top_p if local_params and local_params.top_p is not None else settings.local_top_p)
            min_p = (local_params.min_p if local_params and local_params.min_p is not None else settings.local_min_p)
            top_k = (local_params.top_k if local_params and local_params.top_k is not None else settings.local_top_k)
            disable_thinking = (
                local_params.disable_thinking
                if local_params and local_params.disable_thinking is not None
                else settings.local_disable_thinking
            )
            auto_continue = (
                local_params.auto_continue
                if local_params and local_params.auto_continue is not None
                else settings.local_auto_continue
            )
            max_tok = (
                local_params.max_tokens
                if local_params and local_params.max_tokens is not None
                else settings.local_max_tokens
            )
            return LocalProvider(
                model_manager=model_manager,
                server_manager=llama_server_manager,
                quantization=quant,
                temperature=temp,
                top_p=top_p,
                min_p=min_p,
                top_k=top_k,
                disable_thinking=disable_thinking,
                auto_continue=auto_continue,
                max_tokens=max_tok,
            )
        raise HTTPException(status_code=400, detail=f"Unsupported provider: {name}")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        active = project_manager.get_active()
        return {
            "app": "Kenny",
            "version": __version__,
            "status": "ok",
            "active_project": active.model_dump() if active else None,
            "terminal": terminal.get_info(),
            "allowed_local_models": [spec.display_name for spec in ALLOWED_LOCAL_MODELS.values()],
        }

    # --- Projects (Antigravity-style Workspaces) ---
    @app.get("/api/projects")
    async def list_projects() -> dict[str, Any]:
        active = project_manager.get_active()
        return {
            "active_project_id": active.id if active else None,
            "active_project": active.model_dump() if active else None,
            "projects": [p.model_dump() for p in project_manager.list_projects()],
        }

    @app.post("/api/projects")
    async def create_project(req: CreateProjectRequest) -> dict[str, Any]:
        try:
            proj = project_manager.create_or_open(
                name=req.name,
                folder_path=req.path,
                create_if_missing=req.create_if_missing,
            )
            _sync_active_workspace()
            return proj.model_dump()
        except (ValueError, FileNotFoundError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/pick-folder")
    async def pick_project_folder(req: PickFolderRequest | None = None) -> dict[str, Any]:
        """Open the native Windows folder selection dialog via an isolated tkinter helper."""
        initial = (
            req.initial_dir
            if req and req.initial_dir and Path(req.initial_dir).exists()
            else str(toolkit.workspace_dir)
        )
        title = req.title if req and req.title else "Select Project Folder"

        helper_code = (
            "import sys, tkinter as tk\n"
            "from tkinter import filedialog\n"
            "root = tk.Tk()\n"
            "root.withdraw()\n"
            "root.attributes('-topmost', True)\n"
            "root.update()\n"
            "path = filedialog.askdirectory(initialdir=sys.argv[1], title=sys.argv[2])\n"
            "root.destroy()\n"
            "print(path or '', end='')\n"
        )

        def _open_dialog() -> str:
            run_kwargs: dict[str, Any] = {
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "timeout": 180,
            }
            if sys.platform == "win32":
                run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            proc = subprocess.run(
                [sys.executable, "-c", helper_code, initial, title],
                **run_kwargs,
            )
            if proc.returncode != 0 and proc.stderr.strip():
                raise RuntimeError(proc.stderr.strip())
            return proc.stdout.strip()

        try:
            selected = await asyncio.to_thread(_open_dialog)
            return {"selected": bool(selected), "path": selected}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Folder dialog error: {exc}") from exc

    @app.post("/api/projects/{project_id}/activate")
    async def activate_project(project_id: str) -> dict[str, Any]:
        try:
            proj = project_manager.activate(project_id)
            _sync_active_workspace()
            return proj.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/projects/{project_id}")
    async def remove_project(project_id: str) -> dict[str, Any]:
        try:
            removed = project_manager.remove(project_id)
            _sync_active_workspace()
            active = project_manager.get_active()
            return {
                "removed": removed,
                "active_project_id": active.id if active else None,
                "active_project": active.model_dump() if active else None,
                "projects": [p.model_dump() for p in project_manager.list_projects()],
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/files")
    async def list_project_files(project_id: str, path: str = Query(default=".")) -> dict[str, Any]:
        try:
            return project_manager.list_files(project_id, path)
        except (FileNotFoundError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/file")
    async def read_project_file(project_id: str, path: str = Query(...)) -> dict[str, Any]:
        try:
            return project_manager.read_file(project_id, path)
        except (FileNotFoundError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/file")
    async def write_project_file(project_id: str, req: WriteFileRequest) -> dict[str, Any]:
        try:
            return project_manager.write_file(project_id, req.path, req.content)
        except (ValueError, IsADirectoryError, PermissionError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/folder")
    async def create_project_folder(project_id: str, req: CreateFolderRequest) -> dict[str, Any]:
        try:
            return project_manager.create_folder(project_id, req.path)
        except (PermissionError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _project_root_for(project_id: str) -> Path:
        proj = project_manager.get(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        return Path(proj.path).resolve()

    def _resolve_run_project_root(run_id_or_key: str, project_id: str | None = None) -> Path:
        candidates: list[Path] = []
        if project_id:
            candidates.append(_project_root_for(project_id))
        active = project_manager.get_active()
        if active:
            p = Path(active.path).resolve()
            if p not in candidates:
                candidates.append(p)
        for proj in project_manager.list_projects():
            p = Path(proj.path).resolve()
            if p not in candidates:
                candidates.append(p)
        if ws_dir not in candidates:
            candidates.append(ws_dir)
        for root in candidates:
            if find_run_manifest(root, run_id_or_key) is not None:
                return root
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id_or_key}")

    def _mark_run_reverted_in_sessions(run_id: str, run_key: str) -> None:
        if not run_id and not run_key:
            return
        for s_meta in session_store.list_sessions():
            sid = str(s_meta.get("id") or "")
            if not sid:
                continue
            try:
                sess = session_store.get(sid)
            except Exception as exc:
                logger.warning("[Runs] Could not inspect session %s during revert sync: %s", sid, exc)
                continue
            if sess is None:
                continue
            updated = False
            for msg in sess.messages:
                rs = msg.run_summary
                if not isinstance(rs, dict):
                    continue
                if (run_key and rs.get("run_key") == run_key) or (run_id and rs.get("run_id") == run_id):
                    if not rs.get("reverted"):
                        rs["reverted"] = True
                        updated = True
            if updated:
                session_store.save(sess)

    @app.get("/api/runs/{run_id}/diff")
    async def get_run_diff_global(run_id: str, project_id: str | None = Query(default=None)) -> dict[str, Any]:
        root = _resolve_run_project_root(run_id, project_id=project_id)
        diff = await asyncio.to_thread(get_run_diff, root, run_id)
        if not diff.get("ok"):
            err_msg = str(diff.get("error") or "Diff failed.")
            status_code = 404 if "not found" in err_msg.lower() else 400
            raise HTTPException(status_code=status_code, detail=err_msg)
        return diff

    @app.post("/api/runs/{run_id}/revert")
    async def revert_run_global(run_id: str, project_id: str | None = Query(default=None)) -> dict[str, Any]:
        root = _resolve_run_project_root(run_id, project_id=project_id)
        result = await asyncio.to_thread(revert_run, root, run_id)
        if not result.get("ok"):
            err_msg = str(result.get("error") or "Revert failed.")
            status_code = 404 if "not found" in err_msg.lower() else 400
            raise HTTPException(status_code=status_code, detail=err_msg)
        _mark_run_reverted_in_sessions(str(result.get("run_id") or ""), str(result.get("run_key") or ""))
        return result

    @app.get("/api/projects/{project_id}/runs")
    async def list_project_runs(project_id: str) -> dict[str, Any]:
        root = _project_root_for(project_id)
        runs = list_runs(root)
        latest_active = next(
            (r for r in runs if r.get("status") == "active" and int(r.get("total_changes") or 0) > 0),
            None,
        )
        return {
            "project_id": project_id,
            "latest_active_run": latest_active,
            "runs": runs,
        }

    @app.get("/api/projects/{project_id}/runs/{run_key}/diff")
    async def get_project_run_diff(project_id: str, run_key: str) -> dict[str, Any]:
        root = _project_root_for(project_id)
        diff = await asyncio.to_thread(get_run_diff, root, run_key)
        if not diff.get("ok"):
            err_msg = str(diff.get("error") or "Diff failed.")
            status_code = 404 if "not found" in err_msg.lower() else 400
            raise HTTPException(status_code=status_code, detail=err_msg)
        return diff

    @app.post("/api/projects/{project_id}/runs/revert-last")
    async def revert_project_last_run(project_id: str) -> dict[str, Any]:
        root = _project_root_for(project_id)
        result = await asyncio.to_thread(revert_last_run, root)
        if not result.get("ok"):
            status_code = 404 if "No reversible agent run" in str(result.get("error") or "") else 400
            raise HTTPException(status_code=status_code, detail=result.get("error") or "Revert failed.")
        _mark_run_reverted_in_sessions(str(result.get("run_id") or ""), str(result.get("run_key") or ""))
        return result

    @app.post("/api/projects/{project_id}/runs/{run_key}/revert")
    async def revert_project_run(project_id: str, run_key: str) -> dict[str, Any]:
        root = _project_root_for(project_id)
        result = await asyncio.to_thread(revert_run, root, run_key)
        if not result.get("ok"):
            err_msg = str(result.get("error") or "Revert failed.")
            status_code = 404 if "not found" in err_msg.lower() else 400
            raise HTTPException(status_code=status_code, detail=err_msg)
        _mark_run_reverted_in_sessions(str(result.get("run_id") or ""), str(result.get("run_key") or ""))
        return result

    _WORKSPACE_MEDIA_MIME: dict[str, str] = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".pdf": "application/pdf",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".svg": "image/svg+xml",
        **OFFICE_MIME_TYPES,
    }

    def _open_with_os_default(target: Path) -> None:
        """Open a local file using the OS default application."""
        if sys.platform == "win32":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(
                ["open", str(target)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
        else:
            subprocess.Popen(
                ["xdg-open", str(target)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )

    @app.post("/api/files/open")
    async def open_local_file(req: OpenFileRequest) -> JSONResponse:
        """Open a workspace, outputs/, or attachment file with the OS default desktop application."""
        # Attachment mode (for uploaded file cards)
        if req.session_id and req.attachment_id:
            if any(tok in req.session_id or tok in req.attachment_id for tok in ("..", "/", "\\", "\x00")):
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "error": "Invalid attachment identifier."},
                )
            att_path = attachment_store.resolve_file(req.session_id, req.attachment_id)
            if att_path is None or not att_path.is_file():
                return JSONResponse(
                    status_code=404,
                    content={"ok": False, "error": "Attachment file not found."},
                )
            uploads_root = attachment_store.uploads_dir.resolve()
            try:
                att_path.resolve().relative_to(uploads_root)
            except (ValueError, OSError):
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "error": "Access denied: attachment path escapes uploads directory."},
                )
            try:
                _open_with_os_default(att_path)
            except OSError as exc:
                logger.warning("[Files] Failed to open attachment %s: %s", att_path.name, exc)
                return JSONResponse(
                    status_code=500,
                    content={"ok": False, "error": f"Failed to open file: {exc}"},
                )
            return JSONResponse(content={"ok": True, "filename": att_path.name})

        # Workspace / outputs mode
        raw_path = (req.path or "").strip()
        if not raw_path or "\x00" in raw_path:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": "Missing or invalid file path."},
            )
        candidate = Path(raw_path)
        if candidate.is_absolute():
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": "Absolute paths are not allowed; provide a relative workspace path."},
            )

        if req.scope == "outputs":
            ws_root = outputs_dir.resolve()
        elif req.project_id:
            proj = next((p for p in project_manager.list_projects() if p.id == req.project_id), None)
            if proj is None:
                return JSONResponse(
                    status_code=404,
                    content={"ok": False, "error": f"Project not found: {req.project_id}"},
                )
            ws_root = Path(proj.path).resolve()
        else:
            ws_root = toolkit.workspace_dir.resolve()

        try:
            resolved = (ws_root / candidate).resolve()
            resolved.relative_to(ws_root)
        except (ValueError, OSError):
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": "Access denied: path is outside the allowed workspace directory."},
            )

        matched_root = ws_root
        if (not resolved.exists() or not resolved.is_file()) and not req.scope and not req.project_id:
            out_root = outputs_dir.resolve()
            if out_root != ws_root:
                try:
                    out_candidate = (out_root / candidate).resolve()
                    out_candidate.relative_to(out_root)
                    if out_candidate.exists() and out_candidate.is_file():
                        resolved = out_candidate
                        matched_root = out_root
                except (ValueError, OSError):
                    return JSONResponse(
                        status_code=400,
                        content={"ok": False, "error": "Access denied: path is outside the allowed workspace directory."},
                    )

        if not resolved.exists() or not resolved.is_file():
            return JSONResponse(
                status_code=404,
                content={"ok": False, "error": f"File not found: {raw_path}"},
            )

        try:
            _open_with_os_default(resolved)
        except OSError as exc:
            logger.warning("[Files] Failed to open %s: %s", resolved.name, exc)
            return JSONResponse(
                status_code=500,
                content={"ok": False, "error": f"Failed to open file: {exc}"},
            )

        return JSONResponse(
            content={
                "ok": True,
                "path": resolved.relative_to(matched_root).as_posix(),
                "filename": resolved.name,
            }
        )

    @app.get("/api/workspace/media")
    async def serve_workspace_media(
        path: str = Query(..., min_length=1),
        project_id: str | None = Query(default=None),
        scope: str | None = Query(default=None),
        download: bool = Query(default=False),
    ) -> FileResponse:
        """Serve generated media files (PNG/JPG/PDF) strictly within the active workspace or outputs/ directory."""
        if scope == "outputs":
            ws_root = outputs_dir.resolve()
        elif project_id:
            proj = next((p for p in project_manager.list_projects() if p.id == project_id), None)
            if proj is None:
                raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
            ws_root = Path(proj.path).resolve()
        else:
            ws_root = toolkit.workspace_dir.resolve()

        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = ws_root / candidate
        try:
            resolved = candidate.resolve()
            resolved.relative_to(ws_root)
        except ValueError as exc:
            raise HTTPException(
                status_code=403,
                detail="Access denied: path is outside the active workspace directory.",
            ) from exc

        if not resolved.exists() or not resolved.is_file():
            raise HTTPException(status_code=404, detail=f"Workspace media file not found: {path}")

        suffix = resolved.suffix.lower()
        media_type = _WORKSPACE_MEDIA_MIME.get(suffix)
        if not media_type:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported workspace media file type: {suffix or '(none)'}",
            )

        safe_name = resolved.name.replace('"', "").replace("\r", "").replace("\n", "")
        disp_type = "attachment" if download else "inline"
        headers = {
            "Content-Disposition": f'{disp_type}; filename="{safe_name}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-cache",
        }
        return FileResponse(str(resolved), media_type=media_type, headers=headers)

    # --- MEGA Cloud Sync & Storage (Sandboxed to /KennyWorkstation/) ---
    @app.get("/api/mega/status")
    async def mega_status() -> dict[str, Any]:
        return await mega.get_status()

    @app.post("/api/mega/login")
    async def mega_login(req: MegaLoginRequest) -> dict[str, Any]:
        # Credentials are passed once to MEGAcmd and never persisted or logged.
        return await mega.login(req.email, req.password, mfa_code=req.mfa_code)

    @app.post("/api/mega/logout")
    async def mega_logout() -> dict[str, Any]:
        return await mega.logout()

    @app.get("/api/mega/df")
    async def mega_df() -> dict[str, Any]:
        return await mega.get_quota()

    @app.get("/api/mega/sync")
    async def mega_list_syncs() -> dict[str, Any]:
        return await mega.list_syncs()

    @app.post("/api/mega/sync")
    async def mega_sync_workspace(req: MegaSyncRequest | None = None) -> dict[str, Any]:
        if req and req.project_id:
            proj = next((p for p in project_manager.list_projects() if p.id == req.project_id), None)
            if proj is None:
                raise HTTPException(status_code=404, detail=f"Project not found: {req.project_id}")
        else:
            proj = project_manager.get_active()
            if proj is None:
                raise HTTPException(status_code=400, detail="No active project selected to sync.")
        try:
            return await mega.sync_workspace(Path(proj.path), proj.name)
        except MegaSandboxError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except MegaError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/mega/files")
    async def mega_list_files(path: str = Query(default="")) -> dict[str, Any]:
        try:
            return await mega.list_files(path)
        except MegaSandboxError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except MegaError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/mega/delete/request")
    async def mega_request_delete(req: MegaDeleteProposalRequest) -> dict[str, Any]:
        try:
            return mega.request_delete_confirmation(req.remote_path, requested_by="ui")
        except MegaSandboxError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/api/mega/delete/confirm")
    async def mega_confirm_delete(req: MegaDeleteConfirmRequest) -> dict[str, Any]:
        if req.cancel:
            return mega.cancel_delete(req.confirmation_id)
        try:
            return await mega.confirm_delete(
                req.confirmation_id,
                expected_remote_path=req.remote_path,
            )
        except MegaSandboxError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    # --- Automatic Dependency Bootstrapper ---
    @app.get("/api/bootstrap/status")
    async def bootstrap_status() -> dict[str, Any]:
        return dep_bootstrapper.get_status()

    @app.post("/api/bootstrap/recheck")
    async def bootstrap_recheck(req: BootstrapRecheckRequest | None = None) -> dict[str, Any]:
        auto_install = True if req is None else bool(req.auto_install)
        if not dep_bootstrapper.get_status().get("running"):
            asyncio.create_task(dep_bootstrapper.run_check(auto_install=auto_install))
        return dep_bootstrapper.get_status()

    # --- Settings ---
    def _serialize_favorites(favs: dict[str, list[str]] | None) -> dict[str, list[str]]:
        out = default_favorite_models()
        if isinstance(favs, dict):
            for prov_key in FAVORITE_CAPABLE_PROVIDERS:
                raw_list = favs.get(prov_key) or []
                out[prov_key] = [str(mid).strip() for mid in raw_list if str(mid).strip()]
        return out

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        s = load_settings()
        rot_keys = normalize_gemini_api_keys(s.gemini_api_keys)
        return {
            "gemini_configured": bool(s.gemini_api_key or (s.gemini_key_rotation_enabled and rot_keys)),
            "gemini_key_masked": mask_key(s.gemini_api_key),
            "gemini_key_rotation_enabled": bool(s.gemini_key_rotation_enabled),
            "gemini_api_keys": [
                {
                    "id": entry["id"],
                    "label": entry["label"],
                    "key": entry["key"],
                    "masked": mask_key(entry["key"]),
                }
                for entry in rot_keys
            ],
            "openrouter_configured": bool(s.openrouter_api_key),
            "openrouter_key_masked": mask_key(s.openrouter_api_key),
            "groq_configured": bool(s.groq_api_key),
            "groq_key_masked": mask_key(s.groq_api_key),
            "mistral_configured": bool(s.mistral_api_key),
            "mistral_key_masked": mask_key(s.mistral_api_key),
            "cerebras_configured": bool(s.cerebras_api_key),
            "cerebras_key_masked": mask_key(s.cerebras_api_key),
            "cloudflare_account_id": s.cloudflare_account_id,
            "cloudflare_configured": bool(s.cloudflare_account_id and s.cloudflare_api_token),
            "cloudflare_token_masked": mask_key(s.cloudflare_api_token),
            "zai_configured": bool(s.zai_api_key),
            "zai_key_masked": mask_key(s.zai_api_key),
            "default_provider": s.default_provider,
            "default_model": s.default_model,
            "system_prompt": s.system_prompt,
            "agent_mode": s.agent_mode,
            "workspace_dir": str(toolkit.workspace_dir),
            "language": s.language,
            "debug_mode": is_debug_enabled(),
            "env_debug": env_debug_enabled(),
            "local_quantization": s.local_quantization,
            "local_temperature": s.local_temperature,
            "local_top_p": s.local_top_p,
            "local_min_p": s.local_min_p,
            "local_top_k": s.local_top_k,
            "local_disable_thinking": s.local_disable_thinking,
            "thinking_enabled": bool(s.thinking_enabled),
            "local_auto_continue": s.local_auto_continue,
            "local_max_tokens": s.local_max_tokens,
            "chat_history_limit": s.chat_history_limit,
            "cloud_history_limit": s.cloud_history_limit,
            "supported_quantizations": list(SUPPORTED_QUANTIZATIONS),
            "favorite_models": _serialize_favorites(s.favorite_models),
            "provider_free_only": {
                prov: bool(s.provider_free_only.get(prov, default_provider_free_only().get(prov, False)))
                for prov in CLOUD_PROVIDERS
            },
            "pricing_reported": dict(PRICING_REPORTED_BY_PROVIDER),
            "models_cache_summary": model_catalog.get_cache_summary(),
            "team_planners": normalize_role_chain(s.team_planners, s.dual_planner),
            "team_executors": normalize_role_chain(s.team_executors, s.dual_executor),
            "dual_planner": normalize_provider_ref(s.dual_planner, "gemini", "gemini-3.5-flash-lite"),
            "dual_executor": normalize_provider_ref(s.dual_executor, "gemini", "gemini-3.5-flash-lite"),
            "switch_models_chain": normalize_switch_chain(s.switch_models_chain),
            "terminal_turbo_mode": bool(s.terminal_turbo_mode),
            "terminal_blacklist": list(s.terminal_blacklist or []),
            "terminal_whitelist_enabled": bool(s.terminal_whitelist_enabled),
            "terminal_whitelist": list(s.terminal_whitelist or []),
            "browser_tool_enabled": bool(s.browser_tool_enabled),
            "browser_headless": bool(s.browser_headless),
            "smart_fallback_enabled": False,
            "desktop_notifications_enabled": bool(s.desktop_notifications_enabled),
            "ui_theme": s.ui_theme if s.ui_theme in ("light", "dark", "amoled") else "dark",
        }

    @app.post("/api/settings")
    async def update_settings(payload: SettingsUpdate) -> dict[str, Any]:
        s = load_settings()
        if payload.gemini_api_key is not None:
            s.gemini_api_key = payload.gemini_api_key.strip()
        if payload.gemini_key_rotation_enabled is not None:
            s.gemini_key_rotation_enabled = bool(payload.gemini_key_rotation_enabled)
        if payload.gemini_api_keys is not None:
            s.gemini_api_keys = normalize_gemini_api_keys(
                [e.model_dump() for e in payload.gemini_api_keys]
            )
        if payload.openrouter_api_key is not None:
            s.openrouter_api_key = payload.openrouter_api_key.strip()
        if payload.groq_api_key is not None:
            s.groq_api_key = payload.groq_api_key.strip()
        if payload.mistral_api_key is not None:
            s.mistral_api_key = payload.mistral_api_key.strip()
        if payload.cerebras_api_key is not None:
            s.cerebras_api_key = payload.cerebras_api_key.strip()
        if payload.cloudflare_account_id is not None:
            s.cloudflare_account_id = payload.cloudflare_account_id.strip()
        if payload.cloudflare_api_token is not None:
            s.cloudflare_api_token = payload.cloudflare_api_token.strip()
        if payload.zai_api_key is not None:
            s.zai_api_key = payload.zai_api_key.strip()
        if payload.default_provider is not None:
            s.default_provider = payload.default_provider
        if payload.default_model is not None:
            s.default_model = payload.default_model.strip()
        if payload.system_prompt is not None:
            s.system_prompt = payload.system_prompt
        if payload.agent_mode is not None:
            s.agent_mode = payload.agent_mode
        if payload.language is not None:
            s.language = payload.language
        if payload.debug_mode is not None:
            s.debug_mode = bool(payload.debug_mode)
            set_debug_enabled(s.debug_mode)
        if payload.local_quantization is not None:
            q = payload.local_quantization.strip().upper()
            if q not in SUPPORTED_QUANTIZATIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported quantization '{q}'. Allowed: {', '.join(SUPPORTED_QUANTIZATIONS)}",
                )
            s.local_quantization = q
        if payload.local_temperature is not None:
            s.local_temperature = float(payload.local_temperature)
        if payload.local_top_p is not None:
            s.local_top_p = float(payload.local_top_p)
        if payload.local_min_p is not None:
            s.local_min_p = float(payload.local_min_p)
        if payload.local_top_k is not None:
            s.local_top_k = int(payload.local_top_k)
        if payload.local_disable_thinking is not None:
            s.local_disable_thinking = bool(payload.local_disable_thinking)
        if payload.thinking_enabled is not None:
            s.thinking_enabled = bool(payload.thinking_enabled)
        if payload.local_auto_continue is not None:
            s.local_auto_continue = bool(payload.local_auto_continue)
        if payload.local_max_tokens is not None:
            s.local_max_tokens = max(128, min(8192, int(payload.local_max_tokens)))
        if payload.chat_history_limit is not None:
            s.chat_history_limit = max(2, min(100, int(payload.chat_history_limit)))
        if payload.cloud_history_limit is not None:
            s.cloud_history_limit = max(2, min(200, int(payload.cloud_history_limit)))
        if payload.favorite_models is not None:
            cleaned_favs = default_favorite_models()
            for prov_key in FAVORITE_CAPABLE_PROVIDERS:
                raw_list = payload.favorite_models.get(prov_key) or []
                seen_ids: set[str] = set()
                for mid in raw_list:
                    mid_s = str(mid).strip()
                    if mid_s and mid_s not in seen_ids:
                        seen_ids.add(mid_s)
                        cleaned_favs[prov_key].append(mid_s)
            s.favorite_models = cleaned_favs
        if payload.provider_free_only is not None:
            merged_free = default_provider_free_only()
            for prov in CLOUD_PROVIDERS:
                if prov in s.provider_free_only:
                    merged_free[prov] = bool(s.provider_free_only[prov])
                if prov in payload.provider_free_only:
                    merged_free[prov] = bool(payload.provider_free_only[prov])
            s.provider_free_only = merged_free
        if payload.team_planners is not None:
            s.team_planners = normalize_role_chain(
                [item.model_dump() for item in payload.team_planners]
            )
            s.dual_planner = dict(s.team_planners[0]) if s.team_planners else {"provider": "gemini", "model": ""}
        elif payload.dual_planner is not None:
            s.dual_planner = normalize_provider_ref(payload.dual_planner.model_dump(), "gemini", "gemini-3.5-flash-lite")
            s.team_planners = normalize_role_chain(None, s.dual_planner)
        if payload.team_executors is not None:
            s.team_executors = normalize_role_chain(
                [item.model_dump() for item in payload.team_executors]
            )
            s.dual_executor = dict(s.team_executors[0]) if s.team_executors else {"provider": "gemini", "model": ""}
        elif payload.dual_executor is not None:
            s.dual_executor = normalize_provider_ref(payload.dual_executor.model_dump(), "gemini", "gemini-3.5-flash-lite")
            s.team_executors = normalize_role_chain(None, s.dual_executor)
        if payload.switch_models_chain is not None:
            s.switch_models_chain = normalize_switch_chain(
                [item.model_dump() for item in payload.switch_models_chain]
            )
        if payload.terminal_turbo_mode is not None:
            s.terminal_turbo_mode = bool(payload.terminal_turbo_mode)
        if payload.terminal_blacklist is not None:
            s.terminal_blacklist = normalize_rule_list(payload.terminal_blacklist)
        if payload.terminal_whitelist_enabled is not None:
            s.terminal_whitelist_enabled = bool(payload.terminal_whitelist_enabled)
        if payload.terminal_whitelist is not None:
            s.terminal_whitelist = normalize_rule_list(payload.terminal_whitelist)
        if payload.browser_tool_enabled is not None:
            s.browser_tool_enabled = bool(payload.browser_tool_enabled)
        if payload.browser_headless is not None:
            s.browser_headless = bool(payload.browser_headless)
            browser_tool.configure(headless=s.browser_headless)
        # Smart auto-switch / model fallback is permanently disabled.
        s.smart_fallback_enabled = False
        if payload.desktop_notifications_enabled is not None:
            s.desktop_notifications_enabled = bool(payload.desktop_notifications_enabled)
        if payload.ui_theme is not None:
            s.ui_theme = payload.ui_theme
        save_settings(s)
        for prov in CLOUD_PROVIDERS:
            if not has_provider_credentials(prov, s):
                model_catalog.remove_provider(prov)
        return await get_settings()

    @app.post("/api/terminal/confirm")
    async def confirm_terminal_command(req: TerminalConfirmRequest) -> dict[str, Any]:
        """Approve or deny a pending AI terminal command awaiting manual confirmation."""
        res = terminal_approval_manager.resolve(req.approval_id, approved=req.approved)
        if not res.get("ok"):
            raise HTTPException(status_code=404, detail=res.get("error", "Approval not found"))
        return res

    @app.post("/api/favorites/toggle")
    async def toggle_favorite_model(req: FavoriteToggleRequest) -> dict[str, Any]:
        model_id = req.model_id.strip()
        if not model_id:
            raise HTTPException(status_code=400, detail="model_id cannot be empty")
        s = load_settings()
        favs = _serialize_favorites(s.favorite_models)
        prov_list = [m for m in favs.get(req.provider, []) if isinstance(m, str) and m.strip()]
        if model_id in prov_list:
            prov_list = [m for m in prov_list if m != model_id]
            favorited = False
        else:
            prov_list.insert(0, model_id)
            favorited = True
        favs[req.provider] = prov_list
        s.favorite_models = favs
        save_settings(s)
        return {
            "provider": req.provider,
            "model_id": model_id,
            "favorited": favorited,
            "favorite_models": _serialize_favorites(s.favorite_models),
        }

    # --- Providers & Models ---
    @app.get("/api/providers")
    async def list_providers() -> dict[str, Any]:
        s = load_settings()
        gemini_configured = bool(get_effective_gemini_keys(s))
        return {
            "providers": [
                {
                    "id": "gemini",
                    "name": "Google Gemini",
                    "configured": gemini_configured,
                    "supports_custom_model": False,
                    "free_only": bool(s.provider_free_only.get("gemini", True)),
                    "pricing_reported": PRICING_REPORTED_BY_PROVIDER["gemini"],
                },
                {
                    "id": "openrouter",
                    "name": "OpenRouter",
                    "configured": bool(s.openrouter_api_key),
                    "supports_custom_model": True,
                    "free_only": bool(s.provider_free_only.get("openrouter", True)),
                    "pricing_reported": PRICING_REPORTED_BY_PROVIDER["openrouter"],
                },
                {
                    "id": "groq",
                    "name": "Groq",
                    "configured": bool(s.groq_api_key),
                    "supports_custom_model": True,
                    "free_only": bool(s.provider_free_only.get("groq", False)),
                    "pricing_reported": PRICING_REPORTED_BY_PROVIDER["groq"],
                },
                {
                    "id": "mistral",
                    "name": "Mistral",
                    "configured": bool(s.mistral_api_key),
                    "supports_custom_model": True,
                    "free_only": bool(s.provider_free_only.get("mistral", False)),
                    "pricing_reported": PRICING_REPORTED_BY_PROVIDER["mistral"],
                },
                {
                    "id": "cerebras",
                    "name": "Cerebras",
                    "configured": bool(s.cerebras_api_key),
                    "supports_custom_model": True,
                    "free_only": bool(s.provider_free_only.get("cerebras", False)),
                    "pricing_reported": PRICING_REPORTED_BY_PROVIDER["cerebras"],
                },
                {
                    "id": "cloudflare",
                    "name": "Cloudflare Workers AI",
                    "configured": bool(s.cloudflare_account_id and s.cloudflare_api_token),
                    "supports_custom_model": True,
                    "free_only": bool(s.provider_free_only.get("cloudflare", False)),
                    "pricing_reported": PRICING_REPORTED_BY_PROVIDER["cloudflare"],
                },
                {
                    "id": "zai",
                    "name": "Z.ai (Zhipu)",
                    "configured": bool(s.zai_api_key),
                    "supports_custom_model": True,
                    "free_only": bool(s.provider_free_only.get("zai", False)),
                    "pricing_reported": PRICING_REPORTED_BY_PROVIDER["zai"],
                },
                {
                    "id": "local",
                    "name": "Local Models (Managed llama-server)",
                    "configured": True,
                    "supports_custom_model": False,
                },
                {
                    "id": "dual",
                    "name": "Team Work (Planners + Executors)",
                    "configured": bool(
                        normalize_role_chain(s.team_planners, s.dual_planner)
                        and normalize_role_chain(s.team_executors, s.dual_executor)
                    ),
                    "virtual": True,
                    "supports_custom_model": False,
                },
                {
                    "id": "switch_models",
                    "name": "Switch Models (Fallback Chain)",
                    "configured": len(s.switch_models_chain) > 0,
                    "virtual": True,
                    "supports_custom_model": False,
                },
            ]
        }

    def _build_virtual_models_response(provider_name: str, s: KennySettings) -> dict[str, Any]:
        if provider_name == "dual":
            planners = normalize_role_chain(s.team_planners, s.dual_planner)
            executors = normalize_role_chain(s.team_executors, s.dual_executor)
            pl_str = " → ".join(f"{c['provider']}/{c['model']}" for c in planners) if planners else "—"
            ex_str = " → ".join(f"{c['provider']}/{c['model']}" for c in executors) if executors else "—"
            label = f"Planners: {pl_str} | Executors: {ex_str}"
            return {
                "provider": "dual",
                "virtual": True,
                "models": [
                    ModelInfo(
                        id="dual",
                        name=label,
                        provider="dual",
                        description="Team Work: runs Planners chain first, then Executors chain with tools and automatic failover.",
                        available=bool(planners and executors),
                        metadata={
                            "planners": planners,
                            "executors": executors,
                            "planner": planners[0] if planners else {"provider": "gemini", "model": ""},
                            "executor": executors[0] if executors else {"provider": "gemini", "model": ""},
                        },
                    ).model_dump()
                ],
            }
        chain = normalize_switch_chain(s.switch_models_chain)
        if chain:
            label = " → ".join(f"{i + 1}. {c['provider']}/{c['model']}" for i, c in enumerate(chain))
        else:
            label = "No models configured (add models in Settings)"
        return {
            "provider": "switch_models",
            "virtual": True,
            "models": [
                ModelInfo(
                    id="switch_models",
                    name=label,
                    provider="switch_models",
                    description="Tries configured models in order, switching automatically on error or quota exhaustion.",
                    available=bool(chain),
                    metadata={"chain": chain},
                ).model_dump()
            ],
        }

    @app.get("/api/providers/{provider_name}/models")
    async def list_provider_models(
        provider_name: ProviderName,
        refresh: bool = Query(default=False),
        ignore_filter: bool = Query(default=False),
    ) -> dict[str, Any]:
        s = load_settings()
        if provider_name in ("dual", "switch_models"):
            return _build_virtual_models_response(provider_name, s)
        if provider_name in CLOUD_PROVIDERS and provider_factory is None:
            return await model_catalog.get_models(
                provider_name,
                s,
                force_refresh=refresh,
                apply_filter=not ignore_filter,
            )
        provider = _get_provider(provider_name, s)
        models = await provider.list_models()
        return {"provider": provider_name, "models": [m.model_dump() for m in models]}

    @app.post("/api/providers/{provider_name}/models/refresh")
    async def refresh_provider_models(provider_name: ProviderName) -> dict[str, Any]:
        s = load_settings()
        if provider_name in ("dual", "switch_models"):
            return _build_virtual_models_response(provider_name, s)
        if provider_name in CLOUD_PROVIDERS:
            return await model_catalog.get_models(
                provider_name,
                s,
                force_refresh=True,
                apply_filter=True,
            )
        provider = _get_provider(provider_name, s)
        models = await provider.list_models()
        return {"provider": provider_name, "models": [m.model_dump() for m in models]}

    # --- Managed Local llama-server.exe Engine Status ---
    @app.get("/api/local-runtime/status")
    async def local_runtime_status() -> dict[str, Any]:
        return llama_server_manager.get_status(model_manager)

    # --- Strict Allowlisted Local Models ---
    @app.get("/api/local-models")
    async def list_local_models(quantization: str | None = Query(default=None)) -> dict[str, Any]:
        s = load_settings()
        active_quant = (quantization or s.local_quantization).strip().upper()
        engine_status = llama_server_manager.get_status(model_manager)
        return {
            "strict_allowlist_only": True,
            "allowed_ids": list(ALLOWED_LOCAL_MODELS.keys()),
            "supported_quantizations": list(SUPPORTED_QUANTIZATIONS),
            "active_quantization": active_quant,
            "local_runtime": engine_status,
            "sampling": {
                "temperature": s.local_temperature,
                "top_p": s.local_top_p,
                "min_p": s.local_min_p,
                "top_k": s.local_top_k,
                "disable_thinking": s.local_disable_thinking,
                "auto_continue": s.local_auto_continue,
                "max_tokens": s.local_max_tokens,
            },
            "models": model_manager.list_models(active_quantization=active_quant),
        }

    @app.post("/api/local-models/{model_id}/download")
    async def download_local_model(
        model_id: str,
        req: LocalDownloadRequest | None = None,
        quantization: str | None = Query(default=None),
    ) -> dict[str, Any]:
        s = load_settings()
        chosen_quant = (
            (req.quantization if req and req.quantization else None)
            or quantization
            or s.local_quantization
        )
        try:
            return await model_manager.start_download(model_id, quantization=chosen_quant)
        except ModelNotAllowedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/api/local-models/{model_id}/status")
    async def local_model_status(
        model_id: str, quantization: str | None = Query(default=None)
    ) -> dict[str, Any]:
        try:
            return model_manager.get_download_status(model_id, quantization=quantization)
        except ModelNotAllowedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/api/local-models/{model_id}/cancel")
    async def cancel_local_download(
        model_id: str,
        req: LocalDownloadRequest | None = None,
        quantization: str | None = Query(default=None),
    ) -> dict[str, Any]:
        chosen_quant = (req.quantization if req and req.quantization else None) or quantization
        try:
            return model_manager.cancel_download(model_id, quantization=chosen_quant)
        except ModelNotAllowedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/api/ui/focus")
    async def update_ui_focus(payload: dict[str, Any]) -> dict[str, Any]:
        """Track whether the user currently has the Kenny browser window focused."""
        app.state.client_window_focused = bool(payload.get("focused", False))
        return {"focused": app.state.client_window_focused}

    @app.delete("/api/local-models/{model_id}")
    async def delete_local_model(
        model_id: str, quantization: str | None = Query(default=None)
    ) -> dict[str, Any]:
        try:
            target_paths = set(model_manager.resolve_delete_targets(model_id, quantization))

            # On Windows, llama-server.exe holds an exclusive file lock on the active .gguf.
            # Stop it cleanly ONLY if it is currently serving one of the exact deleted file(s).
            proc = getattr(llama_server_manager, "_proc", None)
            if proc is not None and proc.poll() is None:
                active_path = getattr(llama_server_manager, "_loaded_model_path", None)
                if active_path is None or Path(active_path).resolve() in target_paths:
                    llama_server_manager.stop()
                    await asyncio.sleep(0.15)
            return model_manager.delete_model(model_id, quantization=quantization)
        except ModelNotAllowedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"Cannot delete model file because it is in use by another process: {exc}",
            ) from exc

    # --- Debug Mode Endpoints ---
    @app.get("/api/debug/logs")
    async def debug_logs(
        limit: int = Query(default=150, ge=1, le=500),
        since_id: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        return {
            "debug_mode": is_debug_enabled(),
            "env_debug": env_debug_enabled(),
            "logs": get_debug_logs(limit=limit, since_id=since_id),
        }

    @app.post("/api/debug/clear")
    async def debug_clear() -> dict[str, Any]:
        cleared = clear_debug_logs()
        return {"cleared": cleared}

    # --- Windows Terminal Endpoints ---
    @app.get("/api/terminal/info")
    async def terminal_info() -> dict[str, Any]:
        return {
            **terminal.get_info(),
            "history": [h.to_dict() for h in terminal.history[-25:]],
        }

    @app.post("/api/terminal/exec")
    async def terminal_exec(req: TerminalExecRequest) -> dict[str, Any]:
        res = await terminal.execute(
            req.command,
            shell=req.shell,
            cwd=req.cwd,
            timeout_seconds=req.timeout,
        )
        return res.to_dict()

    # --- Sessions ---
    @app.get("/api/sessions")
    async def list_sessions(project_id: str | None = Query(default=None)) -> dict[str, Any]:
        return {"sessions": session_store.list_sessions(project_id=project_id)}

    @app.post("/api/sessions")
    async def create_session(req: CreateSessionRequest) -> dict[str, Any]:
        pid = req.project_id or project_manager.active_project_id
        sess = session_store.create(
            provider=req.provider, model=req.model, title=req.title, project_id=pid
        )
        return sess.model_dump()

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        sess = session_store.get(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found")
        proj = project_manager.get(sess.project_id) if sess.project_id else project_manager.get_active()
        proj_root = Path(proj.path).resolve() if proj else ws_dir
        for msg in sess.messages:
            if isinstance(msg.run_summary, dict):
                rk = str(msg.run_summary.get("run_key") or msg.run_summary.get("run_id") or "")
                if rk:
                    mf = find_run_manifest(proj_root, rk)
                    if mf is not None:
                        msg.run_summary["reverted"] = bool(mf.get("reverted"))
        return sess.model_dump()

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        deleted = session_store.delete(session_id)
        return {"deleted": deleted}

    # --- File, Image & Archive Attachments ---
    @app.post("/api/attachments/upload")
    async def upload_attachments(
        files: list[UploadFile] = File(...),
        session_id: str | None = Form(default=None),
    ) -> dict[str, Any]:
        import uuid

        sid = (session_id or "").strip() or uuid.uuid4().hex[:12]
        saved = []
        for uf in files:
            raw = await uf.read()
            try:
                ref = await attachment_store.save_upload(
                    session_id=sid,
                    filename=uf.filename or "upload.bin",
                    content_bytes=raw,
                    mime_type=uf.content_type or "",
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            saved.append(ref.model_dump())
        return {"session_id": sid, "attachments": saved}

    @app.get("/api/attachments/{session_id}/{attachment_id}")
    async def get_attachment_file(session_id: str, attachment_id: str) -> FileResponse:
        path = attachment_store.resolve_file(session_id, attachment_id)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="Attachment not found")
        return FileResponse(str(path))

    async def _model_supports_vision(provider_name: ProviderName, model_id: str, provider_obj: BaseProvider) -> bool:
        if provider_name == "local":
            return False
        if provider_name == "gemini":
            return True
        try:
            models = await provider_obj.list_models()
            for m in models:
                if m.id == model_id:
                    return bool(m.supports_vision)
        except Exception as exc:
            logger.debug("[Server] Vision lookup failed for %s/%s: %s", provider_name, model_id, exc)
        # Sensible default for OpenAI-compatible vision families
        low = model_id.lower()
        return any(tok in low for tok in ("gpt-4o", "gpt-5", "claude", "gemini", "vision", "vl", "pixtral", "scout"))

    # --- Streaming Chat / Agent Endpoint ---
    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        settings = load_settings()
        if req.project_id and project_manager.get(req.project_id):
            if project_manager.active_project_id != req.project_id:
                project_manager.activate(req.project_id)
            _sync_active_workspace()

        active_proj = project_manager.get_active()
        active_proj_id = active_proj.id if active_proj else "default"
        active_proj_name = active_proj.name if active_proj else "Workspace"
        active_proj_path = active_proj.path if active_proj else str(toolkit.workspace_dir)

        # 1. Ensure a session exists and IMMEDIATELY persist the user's message BEFORE calling the LLM
        session_id = req.session_id
        latest_user_msg = next(
            (m for m in reversed(req.messages) if m.role == "user"),
            None,
        )
        turn_attachments = list(req.attachments) if req.attachments else (
            list(latest_user_msg.attachments) if latest_user_msg else []
        )

        if not session_id:
            if latest_user_msg and latest_user_msg.content.strip():
                title = latest_user_msg.content.strip().splitlines()[0][:48]
            elif turn_attachments:
                title = f"Attachment: {turn_attachments[0].filename}"[:48]
            else:
                title = "New Task"
            created_sess = session_store.create(
                provider=req.provider,
                model=req.model,
                title=title,
                project_id=active_proj_id,
            )
            session_id = created_sess.id

        is_manual_continue = bool(req.continue_tail and req.continue_tail.strip())
        existing_assistant_idx: int | None = None
        existing_assistant_prefix = ""
        existing_assistant_tools: list[dict[str, Any]] = []
        if is_manual_continue and session_id:
            existing_sess = session_store.get(session_id)
            if existing_sess and existing_sess.messages and existing_sess.messages[-1].role == "assistant":
                existing_assistant_idx = len(existing_sess.messages) - 1
                existing_assistant_prefix = existing_sess.messages[-1].content or ""
                existing_assistant_tools = list(existing_sess.messages[-1].tool_events or [])

        user_msg_idx: int | None = None
        if not is_manual_continue and latest_user_msg is not None and (latest_user_msg.content.strip() or turn_attachments):
            _, user_msg_idx = session_store.append_message(
                session_id=session_id,
                provider=req.provider,
                model=req.model,
                message=ChatMessage(
                    role="user",
                    content=latest_user_msg.content,
                    attachments=turn_attachments,
                ),
                project_id=active_proj_id,
            )
            logger.info(
                "[Chat] Saved user message to session=%s project=%s provider=%s model=%s attachments=%d",
                session_id,
                active_proj_id,
                req.provider,
                req.model,
                len(turn_attachments),
            )

        if req.debug and not is_debug_enabled():
            set_debug_enabled(True)
        debug_on = is_debug_enabled() or req.debug

        # Clean message history sent to provider (exclude previous error banners) & apply Chat History Memory limit
        raw_provider_messages = [
            ChatMessage(role=m.role, content=m.content)
            for m in req.messages
            if m.role in ("system", "user", "assistant")
        ]
        effective_history_limit, history_scope = resolve_history_limit(
            req.provider,
            settings,
            override=req.history_limit,
        )
        if is_manual_continue:
            orig_u_text = latest_user_msg.content if latest_user_msg else ""
            tail_snip = extract_continuation_tail(req.continue_tail or "")
            provider_messages = build_continuation_messages(orig_u_text, tail_snip)
            trimmed_count = max(0, len(raw_provider_messages) - len(provider_messages))
        else:
            provider_messages, trimmed_count = trim_chat_history(
                raw_provider_messages, effective_history_limit
            )
        def _resolve_target_max_tokens(target_provider_name: str, target_model_id: str) -> int:
            if req.max_tokens is not None and int(req.max_tokens) > 0:
                return int(req.max_tokens)
            if target_provider_name == "local":
                if (
                    req.local_params
                    and req.local_params.max_tokens is not None
                    and int(req.local_params.max_tokens) > 0
                ):
                    return int(req.local_params.max_tokens)
                return max(128, int(settings.local_max_tokens))
            return model_catalog.resolve_max_output_tokens(
                target_provider_name,
                target_model_id,
                default=DEFAULT_CLOUD_MAX_TOKENS,
            )

        effective_max_tokens = (
            int(req.max_tokens)
            if req.max_tokens is not None and int(req.max_tokens) > 0
            else (
                _resolve_target_max_tokens(req.provider, req.model)
                if req.provider not in ("dual", "switch_models")
                else DEFAULT_CLOUD_MAX_TOKENS
            )
        )

        def _sanitize_utf8(val: str) -> str:
            return val.encode("utf-8", errors="replace").decode("utf-8")

        def _sse_frame(obj: dict[str, Any]) -> bytes:
            return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8", errors="replace")

        async def event_generator():
            collected_text: list[str] = [existing_assistant_prefix] if existing_assistant_prefix else []
            collected_thinking: list[str] = []
            tool_events: list[dict[str, Any]] = list(existing_assistant_tools)
            ordered_blocks: list[dict[str, Any]] = (
                [{"type": "text", "content": existing_assistant_prefix}]
                if existing_assistant_prefix
                else []
            )
            block_seq = 0

            def _append_text_block(piece: str) -> None:
                if not piece:
                    return
                if ordered_blocks and ordered_blocks[-1].get("type") == "text":
                    ordered_blocks[-1]["content"] = str(ordered_blocks[-1].get("content") or "") + piece
                else:
                    ordered_blocks.append({"type": "text", "content": piece})

            def _upsert_tool_block(ev: dict[str, Any], scope: str = "") -> None:
                nonlocal block_seq
                ev_type = ev.get("type")
                step_val = ev.get("step")
                tool_name = str(ev.get("tool") or "")
                match_key = f"{scope}:{step_val}:{tool_name}"
                if ev_type == "tool_start":
                    block_seq += 1
                    ordered_blocks.append(
                        {
                            "type": "tool",
                            "id": f"tool-{block_seq}",
                            "match_key": match_key,
                            "step": step_val,
                            "tool": tool_name,
                            "status": "running",
                            "start_ev": ev,
                            "result_ev": None,
                        }
                    )
                elif ev_type == "tool_result":
                    for blk in reversed(ordered_blocks):
                        if blk.get("type") == "tool" and blk.get("match_key") == match_key and blk.get("result_ev") is None:
                            blk["result_ev"] = ev
                            blk["status"] = "done" if (ev.get("output") or {}).get("ok") else "error"
                            return
                    block_seq += 1
                    ordered_blocks.append(
                        {
                            "type": "tool",
                            "id": f"tool-{block_seq}",
                            "match_key": match_key,
                            "step": step_val,
                            "tool": tool_name,
                            "status": "done" if (ev.get("output") or {}).get("ok") else "error",
                            "start_ev": None,
                            "result_ev": ev,
                        }
                    )

            def _append_approval_block(ev: dict[str, Any]) -> None:
                ordered_blocks.append(
                    {
                        "type": "approval",
                        "id": str(ev.get("approval_id") or ""),
                        "event": ev,
                        "status": "pending",
                    }
                )

            new_interaction_id: str | None = None
            apply_target_path: str | None = None
            run_summary: dict[str, Any] | None = None
            assistant_msg_idx: int | None = existing_assistant_idx
            last_flush = time.monotonic()
            req_started = time.monotonic()

            def _persist_assistant(
                *,
                role: str = "assistant",
                content_override: str | None = None,
            ) -> None:
                nonlocal assistant_msg_idx, last_flush
                raw_text = content_override if content_override is not None else "".join(collected_text)
                text_val = _sanitize_utf8(raw_text)
                raw_thinking = "".join(collected_thinking)
                thinking_val = _sanitize_utf8(raw_thinking) if raw_thinking else None
                blocks_copy = [dict(b) for b in ordered_blocks] if ordered_blocks else []
                if assistant_msg_idx is None:
                    _, assistant_msg_idx = session_store.append_message(
                        session_id=session_id,
                        provider=req.provider,
                        model=req.model,
                        message=ChatMessage(
                            role=role,  # type: ignore[arg-type]
                            content=text_val,
                            thinking=thinking_val,
                            tool_events=list(tool_events),
                            blocks=blocks_copy,
                            apply_target_path=apply_target_path,
                            run_summary=run_summary,
                        ),
                        project_id=active_proj_id,
                        previous_interaction_id=new_interaction_id,
                    )
                else:
                    session_store.update_message(
                        session_id=session_id,
                        index=assistant_msg_idx,
                        content=text_val,
                        role=role,
                        tool_events=list(tool_events),
                        blocks=blocks_copy,
                        thinking=thinking_val,
                        apply_target_path=apply_target_path,
                        run_summary=run_summary,
                        previous_interaction_id=new_interaction_id,
                    )
                last_flush = time.monotonic()

            def _finalize_run_summary() -> dict[str, Any] | None:
                nonlocal run_summary
                if active_run_session is None:
                    return None
                finalized = active_run_session.finalize()
                if finalized and int(finalized.get("files_count") or 0) > 0:
                    run_summary = make_message_run_summary(finalized)
                    return run_summary
                return None

            # Inform frontend immediately of the persisted session_id
            yield _sse_frame({"type": "session", "session_id": session_id})

            history_diag = {
                "stage": "history_budget",
                "scope": history_scope,
                "provider": req.provider,
                "model": req.model,
                "mode": "agent" if req.agent_mode else "chat",
                "history_limit": effective_history_limit,
                "messages_total": len(raw_provider_messages),
                "messages_sent": len(provider_messages),
                "messages_trimmed": trimmed_count,
                "max_tokens": effective_max_tokens,
            }
            if req.provider == "local":
                history_diag["disable_thinking"] = (
                    req.local_params.disable_thinking
                    if req.local_params and req.local_params.disable_thinking is not None
                    else settings.local_disable_thinking
                )
            record_debug(
                "chat",
                f"History budget [{history_scope}]: sent {len(provider_messages)}/{len(raw_provider_messages)} msgs "
                f"(limit={effective_history_limit}, trimmed={trimmed_count}, max_tokens={effective_max_tokens}, mode={history_diag['mode']})",
                level="INFO",
                details=history_diag,
            )
            if debug_on:
                yield _sse_frame({"type": "debug", **history_diag})

            class _EmptyStreamFailure(ProviderError):
                """Raised internally when a provider finishes silently with zero text/tool output."""

            base_provider_messages = [
                ChatMessage(role=m.role, content=m.content) for m in provider_messages
            ]
            base_sys = req.system_prompt if req.system_prompt is not None else settings.system_prompt
            os_label = "Windows" if sys.platform == "win32" else sys.platform
            sys_prompt = (
                f"{base_sys}\n\n"
                f"Active Project: {active_proj_name}\n"
                f"Project Folder ({os_label}): {active_proj_path}"
            )

            # Standard single-provider mode NEVER auto-switches.
            # Auto-switching happens ONLY when user explicitly selects 'switch_models'.
            # Dual mode runs Planner first, then Executor with full tools.
            notifications_on = bool(settings.desktop_notifications_enabled)
            effective_thinking_enabled = (
                bool(req.thinking_enabled)
                if req.thinking_enabled is not None
                else bool(settings.thinking_enabled)
            )

            async def _prepare_turn_payload(
                target_provider_name: ProviderName,
                target_model_id: str,
                provider_obj: BaseProvider,
                base_msgs: list[ChatMessage],
                *,
                emit_attachment_meta: bool,
            ) -> tuple[list[ChatMessage], list[dict[str, Any]], int | None, list[bytes]]:
                msgs_copy = [ChatMessage(role=m.role, content=m.content) for m in base_msgs]
                vision_imgs: list[dict[str, Any]] = []
                pre_frames: list[bytes] = []

                if turn_attachments:
                    supports_vision = await _model_supports_vision(
                        target_provider_name, target_model_id, provider_obj
                    )
                    extra_text, vision_imgs, notices, extra_roots = (
                        await attachment_store.prepare_for_model(
                            turn_attachments,
                            supports_vision=supports_vision,
                        )
                    )
                    for r in extra_roots:
                        toolkit.register_read_root(r)

                    if emit_attachment_meta:
                        if user_msg_idx is not None:
                            session_store.update_message(
                                session_id=session_id,
                                index=user_msg_idx,
                                content=latest_user_msg.content if latest_user_msg else "",
                                attachments=turn_attachments,
                            )
                        pre_frames.append(
                            _sse_frame(
                                {
                                    "type": "attachment_meta",
                                    "attachments": [a.model_dump() for a in turn_attachments],
                                    "notices": notices,
                                }
                            )
                        )

                    if extra_text:
                        last_u = next(
                            (m for m in reversed(msgs_copy) if m.role == "user"),
                            None,
                        )
                        if last_u is not None:
                            last_u.content = f"{last_u.content.strip()}\n\n{extra_text}".strip()
                        else:
                            msgs_copy.append(ChatMessage(role="user", content=extra_text))

                if target_provider_name == "local" and req.provider != "local":
                    msgs_copy, _ = trim_chat_history(msgs_copy, settings.chat_history_limit)
                max_tok = _resolve_target_max_tokens(target_provider_name, target_model_id)
                return msgs_copy, vision_imgs, max_tok, pre_frames

            active_provider_name: ProviderName = req.provider
            active_model_id: str = req.model
            latest_user_label = (
                base_provider_messages[-1].content.strip()[:160]
                if base_provider_messages and base_provider_messages[-1].role == "user"
                else ""
            )
            active_run_session = (
                start_run(
                    toolkit.workspace_dir,
                    session_id=session_id,
                    label=latest_user_label,
                )
                if req.agent_mode
                else None
            )

            try:
                # ---- Direct /planner and /executor slash commands + Team Work (Planners → Executors) ----
                _role_cmd_match = re.match(
                    r"^/(planner|executor)(?:\s+(.*))?$",
                    (base_provider_messages[-1].content.strip() if base_provider_messages and base_provider_messages[-1].role == "user" else ""),
                    re.IGNORECASE | re.DOTALL,
                )
                direct_role: str | None = None
                if _role_cmd_match:
                    direct_role = _role_cmd_match.group(1).lower()
                    stripped_cmd_prompt = (_role_cmd_match.group(2) or "").strip()
                    if not stripped_cmd_prompt:
                        hint_msg = (
                            f"Usage: `/{direct_role} <your prompt>` — routes directly to the Team Work "
                            f"{'Planners' if direct_role == 'planner' else 'Executors'} chain."
                        )
                        _persist_assistant(role="assistant", content_override=hint_msg)
                        yield _sse_frame({"type": "delta", "text": hint_msg})
                        yield _sse_frame({"type": "done"})
                        return
                    # Strip slash-command prefix only from the messages sent to the model
                    base_provider_messages = [
                        ChatMessage(
                            role=m.role,
                            content=(stripped_cmd_prompt if i == len(base_provider_messages) - 1 else m.content),
                        )
                        for i, m in enumerate(base_provider_messages)
                    ]

                if req.provider == "dual" or direct_role is not None:
                    planners_chain = normalize_role_chain(settings.team_planners, settings.dual_planner)
                    executors_chain = normalize_role_chain(settings.team_executors, settings.dual_executor)

                    if direct_role == "planner" and not planners_chain:
                        err_msg = "No models configured in Team Work Planners list. Add at least one model in Settings."
                        _persist_assistant(role="error", content_override=err_msg)
                        yield _sse_frame({"type": "error", "message": err_msg, "provider": "dual", "model": "planner"})
                        return
                    if direct_role == "executor" and not executors_chain:
                        err_msg = "No models configured in Team Work Executors list. Add at least one model in Settings."
                        _persist_assistant(role="error", content_override=err_msg)
                        yield _sse_frame({"type": "error", "message": err_msg, "provider": "dual", "model": "executor"})
                        return
                    if direct_role is None and (not planners_chain or not executors_chain):
                        err_msg = "Team Work requires at least one model in both Planners and Executors lists in Settings."
                        _persist_assistant(role="error", content_override=err_msg)
                        yield _sse_frame({"type": "error", "message": err_msg, "provider": "dual", "model": "dual"})
                        return

                    def _short_fail_reason(exc: Exception, is_quota_err: bool) -> str:
                        msg_low = str(exc).lower()
                        if is_quota_err:
                            return "rate limit / HTTP 429"
                        if isinstance(exc, UpstreamProviderError):
                            return f"HTTP {exc.status_code}"
                        http_m = re.search(r"\bhttp\s+(\d{3})\b", msg_low)
                        if http_m:
                            return f"HTTP {http_m.group(1)}"
                        if isinstance(exc, (TimeoutError, httpx.TimeoutException)) or "timeout" in msg_low or "timed out" in msg_low:
                            return "timeout"
                        if any(tok in msg_low for tok in ("context length", "context window", "too many tokens", "maximum context", "token limit")):
                            return "context/token limit"
                        first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
                        return first_line[:110]

                    def _is_context_limit_err(exc: Exception) -> bool:
                        low = str(exc).lower()
                        return any(tok in low for tok in ("context length", "context window", "too many tokens", "maximum context", "token limit"))

                    async def _execute_team_role(
                        *,
                        role: str,
                        role_label: str,
                        chain: list[dict[str, str]],
                        role_sys_prompt: str,
                        role_agent_mode: bool,
                        emit_att_meta: bool,
                        leading_sep: str,
                        extra_plan_ctx: str = "",
                    ) -> tuple[bool, str, dict[str, Any] | None]:
                        nonlocal active_provider_name, active_model_id, apply_target_path
                        role_attempts: list[tuple[str, str, str, bool]] = []
                        role_output_parts: list[str] = []
                        sent_att = not emit_att_meta
                        progress_tool_summaries: list[str] = []
                        last_done: dict[str, Any] | None = None
                        switched_role = False

                        for idx, target in enumerate(chain):
                            cur_prov: ProviderName = target["provider"]  # type: ignore[assignment]
                            cur_mod = target["model"]
                            active_provider_name = cur_prov
                            active_model_id = cur_mod
                            attempt_emitted = False
                            attempt_tools_ran = False
                            partial_attempt_parts: list[str] = []

                            yield_header_text = (
                                f"{leading_sep}**{role_label} ({cur_prov}/{cur_mod}):**\n\n"
                                if idx == 0
                                else ""
                            )
                            try:
                                role_provider = _get_provider(cur_prov, settings, local_params=req.local_params)
                                r_msgs, r_imgs, r_max_tok, r_frames = await _prepare_turn_payload(
                                    cur_prov, cur_mod, role_provider, base_provider_messages, emit_attachment_meta=(not sent_att)
                                )
                                if r_frames:
                                    sent_att = True
                                    for fr in r_frames:
                                        yield fr

                                # Inject plan context and/or partial progress handoff so failover never loses context
                                addon_parts: list[str] = []
                                if extra_plan_ctx:
                                    addon_parts.append(extra_plan_ctx)
                                if idx > 0 and (role_output_parts or progress_tool_summaries):
                                    prog_txt = "".join(role_output_parts)[-2000:].strip()
                                    tools_txt = "; ".join(progress_tool_summaries[-12:])
                                    handoff = (
                                        "[FAILOVER HANDOFF]\n"
                                        "The previous model failed mid-task. Continue from the progress below without repeating completed work."
                                    )
                                    if tools_txt:
                                        handoff += f"\nCompleted tool calls: {tools_txt}"
                                    if prog_txt:
                                        handoff += f"\nPartial output so far:\n{prog_txt}"
                                    handoff += "\n[/FAILOVER HANDOFF]"
                                    addon_parts.append(handoff)
                                if addon_parts:
                                    addon = "\n\n" + "\n\n".join(addon_parts)
                                    last_u = next((m for m in reversed(r_msgs) if m.role == "user"), None)
                                    if last_u is not None:
                                        last_u.content = f"{last_u.content}{addon}"
                                    else:
                                        r_msgs.append(ChatMessage(role="user", content=addon.strip()))

                                yield _sse_frame(
                                    {
                                        "type": "meta_role",
                                        "role": role,
                                        "provider": cur_prov,
                                        "model": cur_mod,
                                        "label": f"{role_label} ({cur_prov}/{cur_mod})",
                                    }
                                )
                                if yield_header_text:
                                    collected_text.append(yield_header_text)
                                    _append_text_block(yield_header_text)
                                    yield _sse_frame({"type": "delta", "text": yield_header_text})

                                async for ev in run_agent_stream(
                                    provider=role_provider,
                                    model=cur_mod,
                                    messages=r_msgs,
                                    system_prompt=role_sys_prompt,
                                    toolkit=toolkit,
                                    agent_mode=role_agent_mode,
                                    max_tokens=r_max_tok,
                                    previous_interaction_id=None,
                                    images=r_imgs or None,
                                    thinking_enabled=effective_thinking_enabled,
                                    run_session=active_run_session if role_agent_mode else None,
                                ):
                                    ev_type = ev.get("type")
                                    if ev_type == "done":
                                        last_done = ev
                                        continue
                                    if ev_type == "terminal_confirm_request":
                                        _append_approval_block(ev)
                                        cmd_preview = str(ev.get("command") or "").strip()
                                        notify_desktop_background(
                                            "Kenny чекає підтвердження",
                                            f"Потрібен дозвіл для: {cmd_preview}",
                                            enabled=(notifications_on and not app.state.client_window_focused),
                                        )
                                        yield _sse_frame(ev)
                                        continue
                                    if ev_type == "delta":
                                        piece = _sanitize_utf8(str(ev.get("text", "")))
                                        if piece:
                                            if switched_role and not attempt_emitted:
                                                yield _sse_frame(
                                                    {
                                                        "type": "fallback_notice",
                                                        "status": "resolved",
                                                        "message": f"{role_label} switched to {cur_prov}/{cur_mod}",
                                                        "to_provider": cur_prov,
                                                        "to_model": cur_mod,
                                                    }
                                                )
                                            attempt_emitted = True
                                            partial_attempt_parts.append(piece)
                                            role_output_parts.append(piece)
                                            collected_text.append(piece)
                                            _append_text_block(piece)
                                            if (time.monotonic() - last_flush) >= 1.0:
                                                _persist_assistant(role="assistant")
                                    elif ev_type == "thinking":
                                        collected_thinking.append(_sanitize_utf8(str(ev.get("text", ""))))
                                    elif ev_type == "apply_suggestion" and ev.get("path"):
                                        apply_target_path = str(ev["path"])
                                    elif ev_type in ("tool_start", "tool_result"):
                                        tool_events.append(ev)
                                        _upsert_tool_block(ev, scope=f"{role}:{idx}")
                                        if ev_type == "tool_result":
                                            attempt_tools_ran = True
                                            out_ok = bool((ev.get("output") or {}).get("ok"))
                                            progress_tool_summaries.append(f"{ev.get('tool')}({'ok' if out_ok else 'err'})")
                                            _persist_assistant(role="assistant")
                                    yield _sse_frame(ev)

                                if not attempt_emitted and not attempt_tools_ran:
                                    raise ProviderError(f"Empty response from {cur_prov}/{cur_mod}")

                                role_text_final = "".join(role_output_parts).strip()
                                _persist_assistant(role="assistant", content_override="".join(collected_text))
                                yield {"_role_done": (True, role_text_final, last_done)}
                                return

                            except asyncio.CancelledError:
                                if collected_text or tool_events:
                                    _persist_assistant(role="assistant")
                                raise

                            except (ProviderError, ModelNotAllowedError, httpx.HTTPError, TimeoutError, OSError) as exc:
                                is_quota = isinstance(exc, QuotaExceededError) or is_rate_limit_error(exc)
                                reason_short = _short_fail_reason(exc, is_quota)
                                role_attempts.append((cur_prov, cur_mod, reason_short, is_quota or _is_context_limit_err(exc)))
                                logger.warning(
                                    "[TeamWork] %s failed on %s/%s (%s): %s",
                                    role_label,
                                    cur_prov,
                                    cur_mod,
                                    reason_short,
                                    str(exc)[:300],
                                )
                                if (idx + 1) < len(chain):
                                    next_entry = chain[idx + 1]
                                    switched_role = True
                                    notice_msg = (
                                        f"{role_label} switched: {cur_prov}/{cur_mod} → "
                                        f"{next_entry['provider']}/{next_entry['model']} (reason: {reason_short})"
                                    )
                                    yield _sse_frame(
                                        {
                                            "type": "fallback_notice",
                                            "status": "switching",
                                            "message": notice_msg,
                                            "role": role,
                                            "from_provider": cur_prov,
                                            "from_model": cur_mod,
                                            "to_provider": next_entry["provider"],
                                            "to_model": next_entry["model"],
                                            "reason": reason_short,
                                        }
                                    )
                                    continue

                        summary_lines = [f"All configured models in Team Work {role_label}s list failed:"]
                        for i, (cp, cm, ce, _iq) in enumerate(role_attempts, start=1):
                            summary_lines.append(f"{i}. {cp}/{cm}: {ce}")
                        final_err_msg = "\n".join(summary_lines)
                        all_quota = bool(role_attempts) and all(x[3] for x in role_attempts)
                        _persist_assistant(
                            role="error",
                            content_override=("".join(collected_text) + ("\n\n" if collected_text else "") + final_err_msg),
                        )
                        yield _sse_frame(
                            {
                                "type": "error",
                                "message": final_err_msg,
                                "quota_exceeded": all_quota,
                                "provider": "dual",
                                "model": role,
                            }
                        )
                        yield {"_role_done": (False, "", None)}
                        return

                    planner_sys = (
                        f"{sys_prompt}\n\n"
                        "ROLE: PLANNER.\n"
                        "Analyze the user's request and produce a clear, concise, numbered step-by-step "
                        "execution plan for the Executor model. Do NOT attempt to edit files, run commands, "
                        "or emit tool calls yourself."
                    )
                    executor_sys = (
                        f"{sys_prompt}\n\n"
                        "ROLE: EXECUTOR.\n"
                        "Follow the task instructions (and any Planner plan if provided) using your available tools, "
                        "verify each step, and report the final result clearly.\n"
                        "For remote Linux commands over SSH, ALWAYS prefer the dedicated "
                        "`ssh_run` tool (passes raw bash via ssh_bridge.py --stdin with shell=False) instead of wrapping "
                        "`python ssh_bridge.py run \"...\"` inside PowerShell or CMD."
                    )

                    if direct_role == "planner":
                        p_ok, _p_txt, p_done = False, "", None
                        async for item in _execute_team_role(
                            role="planner",
                            role_label="Planner",
                            chain=planners_chain,
                            role_sys_prompt=planner_sys,
                            role_agent_mode=False,
                            emit_att_meta=True,
                            leading_sep="",
                        ):
                            if isinstance(item, dict) and "_role_done" in item:
                                p_ok, _p_txt, p_done = item["_role_done"]
                            else:
                                yield item
                        if not p_ok:
                            return
                        if notifications_on and not app.state.client_window_focused:
                            notify_desktop_background(
                                "Kenny відповів",
                                sanitize_notification_text("".join(collected_text), max_len=100) or "Відповідь готова",
                                enabled=True,
                            )
                        yield _sse_frame(p_done or {"type": "done"})
                        return

                    if direct_role == "executor":
                        e_ok, _e_txt, e_done = False, "", None
                        async for item in _execute_team_role(
                            role="executor",
                            role_label="Executor",
                            chain=executors_chain,
                            role_sys_prompt=executor_sys,
                            role_agent_mode=req.agent_mode,
                            emit_att_meta=True,
                            leading_sep="",
                        ):
                            if isinstance(item, dict) and "_role_done" in item:
                                e_ok, _e_txt, e_done = item["_role_done"]
                            else:
                                yield item
                        if not e_ok:
                            return
                        finalized_rs = _finalize_run_summary()
                        if finalized_rs is not None:
                            _persist_assistant(role="assistant", content_override="".join(collected_text))
                            yield _sse_frame({"type": "run_summary", "run_summary": finalized_rs})
                        if notifications_on and not app.state.client_window_focused:
                            notify_desktop_background(
                                "Kenny відповів",
                                sanitize_notification_text("".join(collected_text), max_len=100) or "Відповідь готова",
                                enabled=True,
                            )
                        yield _sse_frame(e_done or {"type": "done"})
                        return

                    # Standard Team Work flow: Planners chain -> Executors chain
                    p_ok, plan_text, _p_done = False, "", None
                    async for item in _execute_team_role(
                        role="planner",
                        role_label="Planner",
                        chain=planners_chain,
                        role_sys_prompt=planner_sys,
                        role_agent_mode=False,
                        emit_att_meta=True,
                        leading_sep="",
                    ):
                        if isinstance(item, dict) and "_role_done" in item:
                            p_ok, plan_text, _p_done = item["_role_done"]
                        else:
                            yield item
                    if not p_ok:
                        return

                    plan_ctx = (
                        f"[PLANNER PLAN]\n{plan_text}\n[/PLANNER PLAN]\n\nExecute this plan step by step."
                        if plan_text
                        else ""
                    )
                    e_ok, _e_txt, deferred_done_ev = False, "", None
                    async for item in _execute_team_role(
                        role="executor",
                        role_label="Executor",
                        chain=executors_chain,
                        role_sys_prompt=executor_sys,
                        role_agent_mode=req.agent_mode,
                        emit_att_meta=False,
                        leading_sep="\n\n---\n\n",
                        extra_plan_ctx=plan_ctx,
                    ):
                        if isinstance(item, dict) and "_role_done" in item:
                            e_ok, _e_txt, deferred_done_ev = item["_role_done"]
                        else:
                            yield item
                    if not e_ok:
                        return

                    final_text = "".join(collected_text).strip()
                    finalized_rs = _finalize_run_summary()
                    if finalized_rs is not None:
                        _persist_assistant(role="assistant", content_override="".join(collected_text))
                        yield _sse_frame({"type": "run_summary", "run_summary": finalized_rs})
                    if notifications_on and not app.state.client_window_focused:
                        notify_desktop_background(
                            "Kenny відповів",
                            sanitize_notification_text(final_text, max_len=100) or "Відповідь готова",
                            enabled=True,
                        )
                    yield _sse_frame(deferred_done_ev or {"type": "done"})
                    return

                # ---- Virtual Provider: SWITCH MODELS (Explicit Ordered Fallback Chain) ----
                if req.provider == "switch_models":
                    chain = normalize_switch_chain(settings.switch_models_chain)
                    if not chain:
                        err_msg = "No models configured in Switch Models chain. Add models in Settings first."
                        _persist_assistant(role="error", content_override=err_msg)
                        yield _sse_frame(
                            {
                                "type": "error",
                                "message": err_msg,
                                "provider": "switch_models",
                                "model": "switch_models",
                            }
                        )
                        return

                    chain_attempts: list[tuple[str, str, str, bool]] = []
                    sent_att_meta = False
                    switched_any = False

                    for idx, target in enumerate(chain):
                        active_provider_name = target["provider"]  # type: ignore[assignment]
                        active_model_id = target["model"]
                        attempt_text_emitted = False
                        attempt_tool_executed = False
                        deferred_done_ev = None

                        try:
                            provider = _get_provider(
                                active_provider_name, settings, local_params=req.local_params
                            )
                            attempt_messages, vision_images, attempt_max_tokens, pre_frames = (
                                await _prepare_turn_payload(
                                    active_provider_name,
                                    active_model_id,
                                    provider,
                                    base_provider_messages,
                                    emit_attachment_meta=(not sent_att_meta),
                                )
                            )
                            if pre_frames:
                                sent_att_meta = True
                                for fr in pre_frames:
                                    yield fr

                            async for ev in run_agent_stream(
                                provider=provider,
                                model=active_model_id,
                                messages=attempt_messages,
                                system_prompt=sys_prompt,
                                toolkit=toolkit,
                                agent_mode=req.agent_mode,
                                max_tokens=attempt_max_tokens,
                                previous_interaction_id=None,
                                images=vision_images or None,
                                thinking_enabled=effective_thinking_enabled,
                                run_session=active_run_session if req.agent_mode else None,
                            ):
                                ev_type = ev.get("type")
                                if ev_type == "done":
                                    deferred_done_ev = ev
                                    continue
                                if ev_type == "terminal_confirm_request":
                                    _append_approval_block(ev)
                                    cmd_preview = str(ev.get("command") or "").strip()
                                    notify_desktop_background(
                                        "Kenny чекає підтвердження",
                                        f"Потрібен дозвіл для: {cmd_preview}",
                                        enabled=(notifications_on and not app.state.client_window_focused),
                                    )
                                    yield _sse_frame(ev)
                                    continue
                                if ev_type == "delta":
                                    piece = _sanitize_utf8(str(ev.get("text", "")))
                                    if piece:
                                        if switched_any and not attempt_text_emitted:
                                            yield _sse_frame(
                                                {
                                                    "type": "fallback_notice",
                                                    "status": "resolved",
                                                    "message": f"Switched to {active_provider_name}/{active_model_id}",
                                                    "to_provider": active_provider_name,
                                                    "to_model": active_model_id,
                                                }
                                            )
                                        attempt_text_emitted = True
                                        collected_text.append(piece)
                                        _append_text_block(piece)
                                        if assistant_msg_idx is None or (time.monotonic() - last_flush) >= 1.0:
                                            _persist_assistant(role="assistant")
                                elif ev_type == "thinking":
                                    collected_thinking.append(_sanitize_utf8(str(ev.get("text", ""))))
                                elif ev_type == "apply_suggestion" and ev.get("path"):
                                    apply_target_path = str(ev["path"])
                                elif ev_type in ("tool_start", "tool_result"):
                                    tool_events.append(ev)
                                    _upsert_tool_block(ev, scope=f"sw:{idx}")
                                    if ev_type == "tool_result":
                                        attempt_tool_executed = True
                                        _persist_assistant(role="assistant")
                                yield _sse_frame(ev)

                            if not attempt_text_emitted and not attempt_tool_executed:
                                raise ProviderError(f"Empty response from {active_provider_name}/{active_model_id}")

                            final_text = "".join(collected_text).strip()
                            finalized_rs = _finalize_run_summary()
                            if final_text or tool_events or finalized_rs is not None:
                                _persist_assistant(role="assistant", content_override="".join(collected_text))
                            if finalized_rs is not None:
                                yield _sse_frame({"type": "run_summary", "run_summary": finalized_rs})
                            if notifications_on and not app.state.client_window_focused:
                                notify_desktop_background(
                                    "Kenny відповів",
                                    sanitize_notification_text(final_text, max_len=100) or "Відповідь готова",
                                    enabled=True,
                                )
                            yield _sse_frame(deferred_done_ev or {"type": "done"})
                            return

                        except asyncio.CancelledError:
                            if collected_text or tool_events:
                                _persist_assistant(role="assistant")
                            raise

                        except (ProviderError, ModelNotAllowedError) as exc:
                            is_quota = isinstance(exc, QuotaExceededError) or is_rate_limit_error(exc)
                            is_upstream_404 = isinstance(exc, UpstreamProviderError) and exc.status_code == 404
                            err_short = (
                                f"Quota exceeded for {active_model_id}"
                                if is_quota
                                else str(exc).splitlines()[0][:180]
                            )
                            chain_attempts.append((active_provider_name, active_model_id, err_short, is_quota))
                            if not attempt_text_emitted and not attempt_tool_executed and (idx + 1) < len(chain):
                                next_entry = chain[idx + 1]
                                switched_any = True
                                if is_quota:
                                    notice_msg = f"Quota exceeded for {active_model_id}. Switching to {next_entry['model']}..."
                                elif is_upstream_404:
                                    notice_msg = f"Upstream provider unavailable (HTTP 404) for {active_model_id}. Switching to {next_entry['model']}..."
                                else:
                                    notice_msg = f"Error on {active_model_id}. Switching to {next_entry['model']}..."
                                yield _sse_frame(
                                    {
                                        "type": "fallback_notice",
                                        "status": "switching",
                                        "message": notice_msg,
                                        "from_provider": active_provider_name,
                                        "from_model": active_model_id,
                                        "to_provider": next_entry["provider"],
                                        "to_model": next_entry["model"],
                                    }
                                )
                                continue

                            if attempt_text_emitted or attempt_tool_executed:
                                _persist_assistant(role="error", content_override="".join(collected_text) + f"\n\n{err_short}")
                                yield _sse_frame(
                                    {
                                        "type": "error",
                                        "message": err_short,
                                        "quota_exceeded": is_quota,
                                        "provider": active_provider_name,
                                        "model": active_model_id,
                                    }
                                )
                                return

                    summary_lines = ["All configured models in Switch Models chain are exhausted:"]
                    for i, (cp, cm, ce, _iq) in enumerate(chain_attempts, start=1):
                        summary_lines.append(f"{i}. {cp}/{cm}: {ce}")
                    final_err_msg = "\n".join(summary_lines)
                    all_quota = bool(chain_attempts) and all(x[3] for x in chain_attempts)
                    _persist_assistant(role="error", content_override=final_err_msg)
                    if notifications_on and not app.state.client_window_focused:
                        notify_desktop_background("Kenny — Switch Models Exhausted", final_err_msg[:180], enabled=True)
                    yield _sse_frame(
                        {
                            "type": "error",
                            "message": final_err_msg,
                            "quota_exceeded": all_quota,
                            "provider": "switch_models",
                            "model": "switch_models",
                        }
                    )
                    return

                # ---- Standard Single-Provider Mode (NO Auto-Switch) ----
                attempt_text_emitted = False
                attempt_tool_executed = False
                deferred_done_ev = None
                try:
                    provider = _get_provider(
                        active_provider_name, settings, local_params=req.local_params
                    )
                    attempt_messages, vision_images, attempt_max_tokens, pre_frames = (
                        await _prepare_turn_payload(
                            active_provider_name,
                            active_model_id,
                            provider,
                            base_provider_messages,
                            emit_attachment_meta=True,
                        )
                    )
                    for fr in pre_frames:
                        yield fr

                    async for ev in run_agent_stream(
                        provider=provider,
                        model=active_model_id,
                        messages=attempt_messages,
                        system_prompt=sys_prompt,
                        toolkit=toolkit,
                        agent_mode=req.agent_mode,
                        max_tokens=attempt_max_tokens,
                        previous_interaction_id=req.previous_interaction_id,
                        images=vision_images or None,
                        thinking_enabled=effective_thinking_enabled,
                        run_session=active_run_session if req.agent_mode else None,
                    ):
                        ev_type = ev.get("type")
                        if ev_type == "done":
                            deferred_done_ev = ev
                            continue
                        if ev_type == "terminal_confirm_request":
                            _append_approval_block(ev)
                            cmd_preview = str(ev.get("command") or "").strip()
                            notify_desktop_background(
                                "Kenny чекає підтвердження",
                                f"Потрібен дозвіл для: {cmd_preview}",
                                enabled=(notifications_on and not app.state.client_window_focused),
                            )
                            yield _sse_frame(ev)
                            continue
                        if ev_type == "delta":
                            piece = _sanitize_utf8(str(ev.get("text", "")))
                            if piece:
                                attempt_text_emitted = True
                                collected_text.append(piece)
                                _append_text_block(piece)
                                if assistant_msg_idx is None or (time.monotonic() - last_flush) >= 1.0:
                                    _persist_assistant(role="assistant")
                        elif ev_type == "thinking":
                            collected_thinking.append(_sanitize_utf8(str(ev.get("text", ""))))
                        elif ev_type == "meta" and ev.get("interaction_id"):
                            new_interaction_id = ev["interaction_id"]
                        elif ev_type == "apply_suggestion" and ev.get("path"):
                            apply_target_path = str(ev["path"])
                        elif ev_type in ("tool_start", "tool_result"):
                            tool_events.append(ev)
                            _upsert_tool_block(ev, scope="single")
                            if ev_type == "tool_result":
                                attempt_tool_executed = True
                                _persist_assistant(role="assistant")

                        yield _sse_frame(ev)

                    final_text = "".join(collected_text).strip()
                    finalized_rs = _finalize_run_summary()
                    if final_text or tool_events or finalized_rs is not None:
                        _persist_assistant(
                            role="assistant", content_override="".join(collected_text)
                        )
                    if finalized_rs is not None:
                        yield _sse_frame({"type": "run_summary", "run_summary": finalized_rs})
                    if (attempt_text_emitted or attempt_tool_executed) and notifications_on and not app.state.client_window_focused:
                        body_preview = (
                            sanitize_notification_text(final_text, max_len=100)
                            or "Відповідь готова"
                        )
                        notify_desktop_background(
                            "Kenny відповів",
                            body_preview,
                            enabled=True,
                        )
                    yield _sse_frame(deferred_done_ev or {"type": "done"})

                except asyncio.CancelledError:
                    if collected_text or tool_events:
                        _persist_assistant(role="assistant")
                    raise

                except (ProviderError, ModelNotAllowedError) as exc:
                    tb = traceback.format_exc()
                    is_quota = isinstance(exc, QuotaExceededError) or is_rate_limit_error(exc)
                    is_upstream_404 = isinstance(exc, UpstreamProviderError) and exc.status_code == 404
                    if is_quota:
                        final_err_msg = format_quota_exceeded_message(active_model_id)
                    elif is_upstream_404:
                        final_err_msg = (
                            f"{str(exc).rstrip('.')}. Try another model or enable Switch Models for automatic fallback."
                        )
                    else:
                        final_err_msg = str(exc)
                    log_fn = logger.warning if is_upstream_404 else logger.error
                    log_fn(
                        "[Chat] Provider error (%s/%s, quota=%s, upstream_404=%s): %s%s",
                        active_provider_name,
                        active_model_id,
                        is_quota,
                        is_upstream_404,
                        final_err_msg,
                        "" if is_upstream_404 else f"\n{tb}",
                    )
                    _persist_assistant(role="error", content_override=final_err_msg)
                    if is_quota and notifications_on and not app.state.client_window_focused:
                        notify_desktop_background(
                            "Kenny — Quota Exceeded",
                            final_err_msg,
                            enabled=True,
                        )
                    if debug_on:
                        dbg = {
                            "type": "debug",
                            "stage": "quota_exceeded" if is_quota else ("upstream_404" if is_upstream_404 else "error"),
                            "provider": active_provider_name,
                            "model": active_model_id,
                            "elapsed_ms": int((time.monotonic() - req_started) * 1000),
                            "error": final_err_msg,
                            "traceback": tb,
                        }
                        yield _sse_frame(dbg)
                    err_ev: dict[str, Any] = {
                        "type": "error",
                        "message": final_err_msg,
                        "quota_exceeded": is_quota,
                        "provider": active_provider_name,
                        "model": active_model_id,
                        "traceback": tb if debug_on else None,
                    }
                    if is_upstream_404:
                        err_ev["recoverable_upstream"] = True
                        err_ev["http_status"] = 404
                    yield _sse_frame(err_ev)

            except asyncio.CancelledError:
                if collected_text or tool_events:
                    _persist_assistant(role="assistant")
                raise
            except Exception as exc:
                tb = traceback.format_exc()
                logger.error(
                    "[Chat] Unexpected error (%s/%s): %s\n%s",
                    active_provider_name,
                    active_model_id,
                    exc,
                    tb,
                )
                err_msg = f"Unexpected backend error: {exc}"
                _persist_assistant(role="error", content_override=err_msg)
                if debug_on:
                    dbg = {
                        "type": "debug",
                        "stage": "error",
                        "provider": active_provider_name,
                        "model": active_model_id,
                        "elapsed_ms": int((time.monotonic() - req_started) * 1000),
                        "error": err_msg,
                        "traceback": tb,
                    }
                    yield _sse_frame(dbg)
                err_ev = {
                    "type": "error",
                    "message": err_msg,
                    "traceback": tb if debug_on else None,
                }
                yield _sse_frame(err_ev)
            finally:
                if active_run_session is not None and not active_run_session._finalized:
                    finalized_rs = _finalize_run_summary()
                    if finalized_rs is not None and (collected_text or tool_events):
                        _persist_assistant(role="assistant", content_override="".join(collected_text))

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # --- Browser Tab Lifecycle (auto-shutdown when last tab closes) ---
    @app.post("/api/lifecycle/heartbeat")
    async def lifecycle_heartbeat(req: LifecycleTabRequest) -> dict[str, Any]:
        nonlocal seen_any_tab, pending_shutdown_task
        active_tabs[req.tab_id] = time.monotonic()
        seen_any_tab = True
        if pending_shutdown_task is not None and not pending_shutdown_task.done():
            pending_shutdown_task.cancel()
            pending_shutdown_task = None
        return {"ok": True, "active_tabs": len(active_tabs)}

    @app.post("/api/lifecycle/tab-closed")
    async def lifecycle_tab_closed(req: LifecycleTabRequest) -> dict[str, Any]:
        nonlocal pending_shutdown_task
        active_tabs.pop(req.tab_id, None)
        _prune_stale_tabs(time.monotonic())
        if _auto_shutdown_enabled() and seen_any_tab and not active_tabs:
            try:
                grace_s = max(0.05, float(os.environ.get("KENNY_SHUTDOWN_GRACE_S", "3.5")))
            except ValueError:
                grace_s = 3.5
            if pending_shutdown_task is None or pending_shutdown_task.done():
                pending_shutdown_task = asyncio.create_task(_delayed_shutdown(grace_s))
        return {"ok": True, "active_tabs": len(active_tabs)}

    # --- Static Frontend UI & Icons ---
    icons_dir = BASE_DIR / "icons"
    if icons_dir.exists():
        app.mount("/icons", StaticFiles(directory=str(icons_dir)), name="icons")
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app(auto_start_local_server=True)
