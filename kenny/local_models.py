"""Strict allowlist and one-click downloader for local GGUF models with quantization options.

IMPORTANT SECURITY & POLICY INVARIANT:
Only the seven explicitly approved models may ever be downloaded:
  1. Gemma 3 4B                  (id: "gemma-3-4b")
  2. Qwen3.5-4B                  (id: "qwen3.5-4b")
  3. Qwen3 8B                    (id: "qwen3-8b")
  4. Llama 3.2 3B                (id: "llama-3.2-3b")
  5. Granite 3.1 3B-A800M        (id: "granite-3.1-3b-a800m", Q4_K_M only)
  6. LFM2.5-8B-A1B               (id: "lfm2.5-8b-a1b", Q4_K_M only)
  7. Gemma 4 E2B Instruct        (id: "gemma-4-e2b-it", Q4_K_M only)

Each model has an immutable map of verified GGUF quantizations (with exact
Hugging Face filenames, sizes, and SHA-256 prefixes/digests). Any request to
download any other model ID, quantization, repository, filename, or URL is
strictly rejected with ModelNotAllowedError.

Each downloaded quantization variant is exposed as a distinct model ID
(e.g. `qwen3-8b:Q4_K_M` vs. `qwen3-8b:IQ4_XS`) across scanning, listing,
selection, loading in `llama-server`, and deletion.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import httpx

from .config import MODELS_DIR, ensure_dirs
from .model_downloader import (
    ChecksumMismatchError,
    DownloadCancelledError,
    DownloadIntegrityError,
    checksum_path_for,
    compute_sha256,
    download_file_resumable,
    meta_path_for,
    part_path_for,
)

logger = logging.getLogger("kenny.local_models")


class ModelNotAllowedError(ValueError):
    """Raised whenever a download is requested for a model or quant outside the strict allowlist."""


SUPPORTED_QUANTIZATIONS: tuple[str, ...] = ("Q4_K_S", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")
DEFAULT_QUANTIZATION = "Q4_K_M"

_QUANT_TAG_RE = re.compile(
    r"[-_.]((?:IQ\d+_[A-Z0-9_]+|Q\d+_[A-Z0-9_]+|Q\d+_\d+|BF16|F16|F32))$",
    re.IGNORECASE,
)


def make_local_model_id(base_id: str, quantization: str | None) -> str:
    """Build a unique composite ID for a local model + quantization variant."""
    base = str(base_id or "").strip()
    quant = str(quantization or "").strip().upper()
    if quant:
        return f"{base}:{quant}"
    return base


def parse_local_model_id(
    model_id: str,
    fallback_quant: str | None = None,
) -> tuple[str, str | None, bool]:
    """Parse a local model ID (composite `base:QUANT` or legacy bare `base`).

    Returns `(base_id, quantization_or_None, was_explicit_quant)`.
    """
    raw = str(model_id or "").strip()
    if ":" in raw:
        base_part, quant_part = raw.split(":", 1)
        q_clean = quant_part.strip().upper()
        if q_clean:
            return base_part.strip(), q_clean, True
        return base_part.strip(), (fallback_quant.strip().upper() if fallback_quant else None), False
    if fallback_quant:
        return raw, fallback_quant.strip().upper(), False
    return raw, None, False


def extract_quantization_from_filename(filename: str) -> str | None:
    """Extract a GGUF quantization tag (e.g. Q4_K_M, IQ4_XS, Q8_0) from a filename."""
    stem = Path(filename).stem
    match = _QUANT_TAG_RE.search(stem)
    if match:
        return match.group(1).upper()
    return None


@dataclass(frozen=True)
class QuantVariant:
    quantization: str
    filename: str
    expected_bytes: int
    sha256_prefix: str
    sha256: str = ""


MODEL_TAG_DEFS: MappingProxyType[str, dict[str, str]] = MappingProxyType(
    {
        "MoE": {
            "name": "MoE",
            "color": "#46FF2D",
            "description": "Using MoE architecture",
        },
        "Code": {
            "name": "Code",
            "color": "#2D70FF",
            "description": "Works well for writing code",
        },
        "Multilingual": {
            "name": "Multilingual",
            "color": "#FFC72D",
            "description": "Is very knowledgeable about various languages",
        },
        "Chat": {
            "name": "Chat",
            "color": "#FF852D",
            "description": "Is better suited for chatting",
        },
        "Agent": {
            "name": "Agent",
            "color": "#B22DFF",
            "description": "Is better suited as an agent",
        },
        "CPU": {
            "name": "CPU",
            "color": "#2DFF8C",
            "description": "Works well even on a CPU",
        },
    }
)


@dataclass(frozen=True)
class LocalModelSpec:
    id: str
    display_name: str
    family: str
    parameters: str
    repo_id: str
    description: str
    variants: MappingProxyType[str, QuantVariant]
    tags: tuple[str, ...] = ()

    @property
    def quantization(self) -> str:
        return DEFAULT_QUANTIZATION

    @property
    def filename(self) -> str:
        return self.variants[DEFAULT_QUANTIZATION].filename

    @property
    def expected_bytes(self) -> int:
        return self.variants[DEFAULT_QUANTIZATION].expected_bytes

    @property
    def sha256_prefix(self) -> str:
        return self.variants[DEFAULT_QUANTIZATION].sha256_prefix

    def get_variant(self, quantization: str | None = None) -> QuantVariant:
        q = (quantization or DEFAULT_QUANTIZATION).strip().upper()
        if q not in self.variants:
            raise ModelNotAllowedError(
                f"Quantization '{quantization}' is not allowed for '{self.id}'. "
                f"Allowed quantizations: {', '.join(self.variants.keys())}."
            )
        return self.variants[q]

    def download_url_for(self, quantization: str | None = None) -> str:
        v = self.get_variant(quantization)
        return f"https://huggingface.co/{self.repo_id}/resolve/main/{v.filename}"

    @property
    def download_url(self) -> str:
        return self.download_url_for(DEFAULT_QUANTIZATION)


# Immutable strict allowlist — ONLY these 7 models (and exact quant variants) can ever be downloaded.
ALLOWED_LOCAL_MODELS: MappingProxyType[str, LocalModelSpec] = MappingProxyType(
    {
        "gemma-3-4b": LocalModelSpec(
            id="gemma-3-4b",
            display_name="Gemma 3 4B",
            family="Google Gemma 3",
            parameters="4B",
            repo_id="bartowski/google_gemma-3-4b-it-GGUF",
            description="Google Gemma 3 4B Instruct (GGUF)",
            tags=("Chat", "Multilingual"),
            variants=MappingProxyType(
                {
                    "Q4_K_S": QuantVariant("Q4_K_S", "google_gemma-3-4b-it-Q4_K_S.gguf", 2_377_793_952, "a63053607c4efab1"),
                    "Q4_K_M": QuantVariant("Q4_K_M", "google_gemma-3-4b-it-Q4_K_M.gguf", 2_489_758_112, "4996030242583a40"),
                    "Q5_K_M": QuantVariant("Q5_K_M", "google_gemma-3-4b-it-Q5_K_M.gguf", 2_829_562_272, "7b2da98f1f31f346"),
                    "Q6_K": QuantVariant("Q6_K", "google_gemma-3-4b-it-Q6_K.gguf", 3_190_604_192, "ee175bbd0c5ab8b3"),
                    "Q8_0": QuantVariant("Q8_0", "google_gemma-3-4b-it-Q8_0.gguf", 4_130_226_592, "0bce184b82f70ef6"),
                }
            ),
        ),
        "qwen3.5-4b": LocalModelSpec(
            id="qwen3.5-4b",
            display_name="Qwen3.5-4B",
            family="Alibaba Qwen 3.5",
            parameters="4B",
            repo_id="unsloth/Qwen3.5-4B-GGUF",
            description="Qwen3.5-4B Instruct (GGUF)",
            tags=("Code", "Agent", "Multilingual"),
            variants=MappingProxyType(
                {
                    "Q4_K_S": QuantVariant("Q4_K_S", "Qwen3.5-4B-Q4_K_S.gguf", 2_590_430_368, "27caeb0e4b999d92"),
                    "Q4_K_M": QuantVariant("Q4_K_M", "Qwen3.5-4B-Q4_K_M.gguf", 2_740_937_888, "00fe7986ff5f6b46"),
                    "Q5_K_M": QuantVariant("Q5_K_M", "Qwen3.5-4B-Q5_K_M.gguf", 3_143_656_608, "8814232b85594dcd"),
                    "Q6_K": QuantVariant("Q6_K", "Qwen3.5-4B-Q6_K.gguf", 3_525_956_768, "fdedd781c9ce676a"),
                    "Q8_0": QuantVariant("Q8_0", "Qwen3.5-4B-Q8_0.gguf", 4_482_403_488, "10cc391b403021dd"),
                }
            ),
        ),
        "qwen3-8b": LocalModelSpec(
            id="qwen3-8b",
            display_name="Qwen3 8B",
            family="Alibaba Qwen 3",
            parameters="8B",
            repo_id="unsloth/Qwen3-8B-GGUF",
            description="Alibaba Qwen3 8B Instruct (GGUF)",
            tags=("Code", "Agent", "Multilingual"),
            variants=MappingProxyType(
                {
                    "Q4_K_S": QuantVariant("Q4_K_S", "Qwen3-8B-Q4_K_S.gguf", 4_802_012_992, "a0f19938dcdc036a"),
                    "Q4_K_M": QuantVariant("Q4_K_M", "Qwen3-8B-Q4_K_M.gguf", 5_027_784_512, "120307ba529eb243"),
                    "Q5_K_M": QuantVariant("Q5_K_M", "Qwen3-8B-Q5_K_M.gguf", 5_851_113_280, "159c694b93271e4e"),
                    "Q6_K": QuantVariant("Q6_K", "Qwen3-8B-Q6_K.gguf", 6_725_900_096, "0eaec718fdeab0f4"),
                    "Q8_0": QuantVariant("Q8_0", "Qwen3-8B-Q8_0.gguf", 8_709_519_168, "0cfbf745760f07a7"),
                }
            ),
        ),
        "llama-3.2-3b": LocalModelSpec(
            id="llama-3.2-3b",
            display_name="Llama 3.2 3B",
            family="Meta Llama 3.2",
            parameters="3B",
            repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
            description="Meta Llama 3.2 3B Instruct (GGUF)",
            tags=("Chat", "CPU"),
            variants=MappingProxyType(
                {
                    "Q4_K_S": QuantVariant("Q4_K_S", "Llama-3.2-3B-Instruct-Q4_K_S.gguf", 1_928_200_736, "bfb5db97e77e3927"),
                    "Q4_K_M": QuantVariant("Q4_K_M", "Llama-3.2-3B-Instruct-Q4_K_M.gguf", 2_019_377_696, "6c1a2b4116103267"),
                    "Q5_K_M": QuantVariant("Q5_K_M", "Llama-3.2-3B-Instruct-Q5_K_M.gguf", 2_322_154_016, "0b94ccd04d908304"),
                    "Q6_K": QuantVariant("Q6_K", "Llama-3.2-3B-Instruct-Q6_K.gguf", 2_643_853_856, "1771887c15fc3d32"),
                    "Q8_0": QuantVariant("Q8_0", "Llama-3.2-3B-Instruct-Q8_0.gguf", 3_421_899_296, "b5607b5090a82800"),
                }
            ),
        ),
        "granite-3.1-3b-a800m": LocalModelSpec(
            id="granite-3.1-3b-a800m",
            display_name="Granite 3.1 3B-A800M Instruct",
            family="IBM Granite 3.1",
            parameters="3B / A0.8B CPU",
            repo_id="bartowski/granite-3.1-3b-a800m-instruct-GGUF",
            description="IBM Granite 3.1 3B-A800M MoE Instruct (0.8B active, Q4_K_M)",
            tags=("MoE", "CPU"),
            variants=MappingProxyType(
                {
                    "Q4_K_M": QuantVariant(
                        "Q4_K_M",
                        "granite-3.1-3b-a800m-instruct-Q4_K_M.gguf",
                        2_016_888_384,
                        "48e0edcd578fd446",
                        "48e0edcd578fd4462f26127f04c651d0e650741110185297741089aea01a82b3",
                    ),
                }
            ),
        ),
        "lfm2.5-8b-a1b": LocalModelSpec(
            id="lfm2.5-8b-a1b",
            display_name="LFM2.5-8B-A1B",
            family="Liquid AI LFM2.5",
            parameters="8B / A1.5B MoE",
            repo_id="LiquidAI/LFM2.5-8B-A1B-GGUF",
            description="Liquid AI LFM2.5 8.3B-A1B MoE (~1.5B active, Q4_K_M)",
            tags=("MoE", "Agent", "CPU"),
            variants=MappingProxyType(
                {
                    "Q4_K_M": QuantVariant(
                        "Q4_K_M",
                        "LFM2.5-8B-A1B-Q4_K_M.gguf",
                        5_155_564_768,
                        "4923ec14f06b968b",
                        "4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0",
                    ),
                }
            ),
        ),
        "gemma-4-e2b-it": LocalModelSpec(
            id="gemma-4-e2b-it",
            display_name="Gemma 4 E2B Instruct",
            family="Google Gemma 4",
            parameters="E2B Edge",
            repo_id="unsloth/gemma-4-E2B-it-GGUF",
            description="Google Gemma 4 E2B Instruct (effective 2B / ~5B total, Q4_K_M)",
            tags=("Chat", "Agent", "Multilingual", "CPU"),
            variants=MappingProxyType(
                {
                    "Q4_K_M": QuantVariant(
                        "Q4_K_M",
                        "gemma-4-E2B-it-Q4_K_M.gguf",
                        3_106_738_272,
                        "740185b21d22ceb8",
                        "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8",
                    ),
                }
            ),
        ),
    }
)

# Precompute stem prefixes for matching extra quantization files (e.g. Qwen3-8B-IQ4_XS.gguf)
_SPEC_BY_FILENAME: dict[str, tuple[LocalModelSpec, QuantVariant]] = {
    v.filename.lower(): (spec, v)
    for spec in ALLOWED_LOCAL_MODELS.values()
    for v in spec.variants.values()
}

_SPEC_STEM_PREFIXES: list[tuple[str, LocalModelSpec]] = sorted(
    (
        (
            re.sub(
                r"[-_.](?:Q4_K_S|Q4_K_M|Q5_K_M|Q6_K|Q8_0)$",
                "",
                Path(spec.filename).stem,
                flags=re.IGNORECASE,
            ).lower(),
            spec,
        )
        for spec in ALLOWED_LOCAL_MODELS.values()
    ),
    key=lambda pair: len(pair[0]),
    reverse=True,
)

ALLOWED_DOWNLOAD_URLS: frozenset[str] = frozenset(
    spec.download_url_for(q)
    for spec in ALLOWED_LOCAL_MODELS.values()
    for q in spec.variants
)
ALLOWED_FILENAMES: frozenset[str] = frozenset(
    v.filename
    for spec in ALLOWED_LOCAL_MODELS.values()
    for v in spec.variants.values()
)


def validate_allowed_model_id(
    model_id: str, quantization: str | None = None
) -> tuple[LocalModelSpec, QuantVariant]:
    """Validate that both model_id and quantization are strictly in Kenny's immutable allowlist."""
    if not isinstance(model_id, str) or model_id not in ALLOWED_LOCAL_MODELS:
        allowed_list = ", ".join(
            f"{spec.display_name} ({mid})" for mid, spec in ALLOWED_LOCAL_MODELS.items()
        )
        raise ModelNotAllowedError(
            f"Download rejected: '{model_id}' is not in Kenny's strict local model allowlist. "
            f"Only these models are permitted: {allowed_list}."
        )
    spec = ALLOWED_LOCAL_MODELS[model_id]
    variant = spec.get_variant(quantization)
    url = spec.download_url_for(variant.quantization)
    if url not in ALLOWED_DOWNLOAD_URLS or variant.filename not in ALLOWED_FILENAMES:
        raise ModelNotAllowedError(f"Download URL/filename integrity check failed for '{model_id}'.")
    return spec, variant


class DownloadState:
    """Tracks live progress of a single model+quantization download."""

    def __init__(self, model_id: str, quantization: str, total_bytes: int) -> None:
        self.model_id = model_id
        self.quantization = quantization
        self.status: str = "idle"  # idle | downloading | verifying | completed | cancelled | error
        self.downloaded_bytes: int = 0
        self.total_bytes: int = total_bytes
        self.speed_bps: float = 0.0
        self.error: str | None = None
        self.cancel_event = asyncio.Event()
        self.task: asyncio.Task[None] | None = None

    def to_dict(self) -> dict[str, Any]:
        pct = (
            round((self.downloaded_bytes / self.total_bytes) * 100.0, 2)
            if self.total_bytes > 0
            else 0.0
        )
        return {
            "model_id": self.model_id,
            "composite_id": make_local_model_id(self.model_id, self.quantization),
            "quantization": self.quantization,
            "status": self.status,
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "percent": min(pct, 100.0),
            "speed_bps": round(self.speed_bps, 1),
            "error": self.error,
        }


class LocalModelManager:
    """Manages one-click downloads, disk scanning, verification, and deletion of local GGUF variants."""

    def __init__(self, models_dir: Path | None = None) -> None:
        ensure_dirs()
        self.models_dir = (models_dir or MODELS_DIR).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._downloads: dict[str, DownloadState] = {}

    def _download_key(self, model_id: str, quantization: str) -> str:
        return make_local_model_id(model_id, quantization)

    def _get_exact_download_state(
        self, model_id: str, quantization: str
    ) -> DownloadState | None:
        return self._downloads.get(self._download_key(model_id, quantization))

    def get_model_path(self, model_id: str, quantization: str | None = None) -> Path:
        base_id, parsed_quant, _ = parse_local_model_id(model_id, quantization)
        _, variant = validate_allowed_model_id(base_id, parsed_quant)
        target = (self.models_dir / variant.filename).resolve()
        if target.parent != self.models_dir:
            raise ModelNotAllowedError("Resolved path escapes models directory.")
        return target

    def scan_downloaded_gguf_files(self) -> list[dict[str, Any]]:
        """Scan models_dir for all non-empty .gguf files and give every quantization a unique ID."""
        if not self.models_dir.is_dir():
            return []

        entries: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for path in sorted(self.models_dir.glob("*.gguf"), key=lambda p: p.name.lower()):
            if not path.is_file():
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size <= 0:
                continue

            fname = path.name
            fname_low = fname.lower()
            quant = extract_quantization_from_filename(fname) or DEFAULT_QUANTIZATION

            exact_match = _SPEC_BY_FILENAME.get(fname_low)
            if exact_match is not None:
                spec, variant = exact_match
                base_id = spec.id
                display_name = spec.display_name
                description = spec.description
                quant = variant.quantization
                is_allowlisted = True
            else:
                stem_low = path.stem.lower()
                matched_spec: LocalModelSpec | None = None
                for prefix, spec in _SPEC_STEM_PREFIXES:
                    if stem_low == prefix or stem_low.startswith(prefix + "-") or stem_low.startswith(prefix + "_") or stem_low.startswith(prefix + "."):
                        matched_spec = spec
                        break
                if matched_spec is not None:
                    base_id = matched_spec.id
                    display_name = matched_spec.display_name
                    description = matched_spec.description
                    is_allowlisted = True
                else:
                    # Unrecognized local .gguf file already placed in models/
                    base_stem = _QUANT_TAG_RE.sub("", path.stem)
                    base_id = base_stem or path.stem
                    display_name = base_stem.replace("-", " ").replace("_", " ").strip() or path.stem
                    description = f"Local GGUF file ({fname})"
                    is_allowlisted = False

            unique_id = make_local_model_id(base_id, quant)
            if unique_id in seen_ids:
                # Guarantee uniqueness even for two differently named files sharing base+quant
                unique_id = f"{base_id}:{path.stem}"
            seen_ids.add(unique_id)

            entries.append(
                {
                    "id": unique_id,
                    "base_model_id": base_id,
                    "display_name": display_name,
                    "name": f"{display_name} ({quant})",
                    "quantization": quant,
                    "filename": fname,
                    "local_path": str(path.resolve()),
                    "file_size": size,
                    "description": description,
                    "is_allowlisted": is_allowlisted,
                }
            )
        return entries

    def downloaded_quantizations(self, model_id: str) -> list[str]:
        base_id, _, _ = parse_local_model_id(model_id)
        validate_allowed_model_id(base_id)
        found: list[str] = []
        seen: set[str] = set()
        for entry in self.scan_downloaded_gguf_files():
            if entry["base_model_id"] == base_id:
                q = str(entry["quantization"])
                if q not in seen:
                    seen.add(q)
                    found.append(q)
        return found

    def resolve_downloaded_path(
        self, model_id: str, preferred_quant: str | None = None
    ) -> tuple[Path, QuantVariant] | None:
        base_id, requested_quant, explicit_quant = parse_local_model_id(model_id, preferred_quant)
        scanned = self.scan_downloaded_gguf_files()

        # 1. Exact composite ID match (covers both allowlisted variants and custom .gguf files)
        for entry in scanned:
            if entry["id"] == model_id:
                p = Path(entry["local_path"]).resolve()
                if p.parent == self.models_dir and p.is_file() and p.stat().st_size > 0:
                    return p, QuantVariant(
                        quantization=entry["quantization"],
                        filename=entry["filename"],
                        expected_bytes=entry["file_size"],
                        sha256_prefix="",
                    )

        # 2. Match allowlisted model + exact requested quantization (including extra quants like IQ4_XS)
        if base_id in ALLOWED_LOCAL_MODELS:
            spec = ALLOWED_LOCAL_MODELS[base_id]
            if requested_quant:
                for entry in scanned:
                    if entry["base_model_id"] == base_id and entry["quantization"].upper() == requested_quant.upper():
                        p = Path(entry["local_path"]).resolve()
                        if p.parent == self.models_dir and p.is_file() and p.stat().st_size > 0:
                            known_var = spec.variants.get(requested_quant.upper())
                            return p, (
                                known_var
                                if known_var is not None
                                else QuantVariant(
                                    quantization=entry["quantization"],
                                    filename=entry["filename"],
                                    expected_bytes=entry["file_size"],
                                    sha256_prefix="",
                                )
                            )
                # Strict: if the user explicitly picked `qwen3-8b:IQ4_XS` and that file is missing,
                # do not silently substitute a different quantization.
                if explicit_quant:
                    return None

            # Legacy bare ID fallback (e.g. "qwen3-8b"): pick any downloaded variant of this model
            for entry in scanned:
                if entry["base_model_id"] == base_id:
                    p = Path(entry["local_path"]).resolve()
                    if p.parent == self.models_dir and p.is_file() and p.stat().st_size > 0:
                        known_var = spec.variants.get(entry["quantization"].upper())
                        return p, (
                            known_var
                            if known_var is not None
                            else QuantVariant(
                                quantization=entry["quantization"],
                                filename=entry["filename"],
                                expected_bytes=entry["file_size"],
                                sha256_prefix="",
                            )
                        )
            return None

        # 3. Unknown non-allowlisted model ID -> validate to raise ModelNotAllowedError
        validate_allowed_model_id(base_id, requested_quant)
        return None

    def is_downloaded(self, model_id: str, quantization: str | None = None) -> bool:
        base_id, req_quant, explicit = parse_local_model_id(model_id, quantization)
        if explicit or quantization:
            for entry in self.scan_downloaded_gguf_files():
                if entry["id"] == model_id or (
                    entry["base_model_id"] == base_id
                    and req_quant
                    and entry["quantization"].upper() == req_quant.upper()
                ):
                    return True
            return False
        return bool(self.downloaded_quantizations(base_id))

    def list_models(self, active_quantization: str = DEFAULT_QUANTIZATION) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        q_norm = (active_quantization or DEFAULT_QUANTIZATION).strip().upper()
        if q_norm not in SUPPORTED_QUANTIZATIONS:
            q_norm = DEFAULT_QUANTIZATION

        scanned = self.scan_downloaded_gguf_files()
        scanned_by_base: dict[str, list[dict[str, Any]]] = {}
        for entry in scanned:
            scanned_by_base.setdefault(entry["base_model_id"], []).append(entry)

        for mid, spec in ALLOWED_LOCAL_MODELS.items():
            variant = (
                spec.get_variant(q_norm)
                if q_norm in spec.variants
                else spec.get_variant(DEFAULT_QUANTIZATION)
            )
            dl_entries = scanned_by_base.get(mid, [])
            dl_by_quant = {e["quantization"].upper(): e for e in dl_entries}
            dl_quants = [e["quantization"] for e in dl_entries]
            selected_entry = dl_by_quant.get(variant.quantization.upper())
            selected_downloaded = selected_entry is not None
            any_downloaded = bool(dl_entries)
            file_size = int(selected_entry["file_size"]) if selected_entry else 0
            def _dl_info_for(
                quant_name: str, expected_sz: int, downloaded_flag: bool, actual_sz: int
            ) -> dict[str, Any]:
                st = self._get_exact_download_state(mid, quant_name)
                if st is not None:
                    return st.to_dict()
                return {
                    "model_id": mid,
                    "composite_id": make_local_model_id(mid, quant_name),
                    "quantization": quant_name,
                    "status": "completed" if downloaded_flag else "idle",
                    "downloaded_bytes": actual_sz if downloaded_flag else 0,
                    "total_bytes": expected_sz,
                    "percent": 100.0 if downloaded_flag else 0.0,
                    "speed_bps": 0.0,
                    "error": None,
                }

            download_info = _dl_info_for(
                variant.quantization, variant.expected_bytes, selected_downloaded, file_size
            )

            avail_quants: list[dict[str, Any]] = []
            seen_q: set[str] = set()
            for v in spec.variants.values():
                v_q_up = v.quantization.upper()
                seen_q.add(v_q_up)
                v_entry = dl_by_quant.get(v_q_up)
                v_downloaded = v_entry is not None
                v_size = int(v_entry["file_size"]) if v_entry else 0
                avail_quants.append(
                    {
                        "id": make_local_model_id(mid, v.quantization),
                        "quantization": v.quantization,
                        "filename": v.filename,
                        "expected_bytes": v.expected_bytes,
                        "downloaded": v_downloaded,
                        "download": _dl_info_for(
                            v.quantization, v.expected_bytes, v_downloaded, v_size
                        ),
                    }
                )
            for e in dl_entries:
                q_up = e["quantization"].upper()
                if q_up not in seen_q:
                    seen_q.add(q_up)
                    avail_quants.append(
                        {
                            "id": e["id"],
                            "quantization": e["quantization"],
                            "filename": e["filename"],
                            "expected_bytes": e["file_size"],
                            "downloaded": True,
                            "extra_local": True,
                            "download": _dl_info_for(
                                e["quantization"], e["file_size"], True, e["file_size"]
                            ),
                        }
                    )

            result.append(
                {
                    "id": spec.id,
                    "display_name": spec.display_name,
                    "family": spec.family,
                    "parameters": spec.parameters,
                    "quantization": variant.quantization,
                    "repo_id": spec.repo_id,
                    "filename": variant.filename,
                    "expected_bytes": variant.expected_bytes,
                    "description": spec.description,
                    "tags": [dict(MODEL_TAG_DEFS[t]) for t in spec.tags if t in MODEL_TAG_DEFS],
                    "downloaded": selected_downloaded,
                    "any_downloaded": any_downloaded,
                    "downloaded_quantizations": dl_quants,
                    "downloaded_variants": dl_entries,
                    "available_quantizations": avail_quants,
                    "local_path": selected_entry["local_path"] if selected_entry else None,
                    "file_size": file_size,
                    "download": download_info,
                }
            )
        return result

    def get_download_status(
        self, model_id: str, quantization: str | None = None
    ) -> dict[str, Any]:
        base_id, req_quant, _ = parse_local_model_id(model_id, quantization)
        spec, variant = validate_allowed_model_id(base_id, req_quant)
        state = self._downloads.get(self._download_key(spec.id, variant.quantization))
        if state:
            return state.to_dict()
        downloaded = self.is_downloaded(spec.id, variant.quantization)
        size = self.get_model_path(spec.id, variant.quantization).stat().st_size if downloaded else 0
        return {
            "model_id": spec.id,
            "composite_id": make_local_model_id(spec.id, variant.quantization),
            "quantization": variant.quantization,
            "status": "completed" if downloaded else "idle",
            "downloaded_bytes": size,
            "total_bytes": variant.expected_bytes,
            "percent": 100.0 if downloaded else 0.0,
            "speed_bps": 0.0,
            "error": None,
        }

    async def start_download(
        self, model_id: str, quantization: str | None = None
    ) -> dict[str, Any]:
        """Start a one-click background download for an allowlisted model + quantization."""
        base_id, req_quant, _ = parse_local_model_id(model_id, quantization)
        spec, variant = validate_allowed_model_id(base_id, req_quant)

        if self.is_downloaded(spec.id, variant.quantization):
            return self.get_download_status(spec.id, variant.quantization)

        dl_key = self._download_key(spec.id, variant.quantization)
        existing = self._downloads.get(dl_key)
        if existing and existing.status in ("downloading", "verifying"):
            return existing.to_dict()

        state = DownloadState(
            model_id=spec.id,
            quantization=variant.quantization,
            total_bytes=variant.expected_bytes,
        )
        state.status = "downloading"
        self._downloads[dl_key] = state
        state.task = asyncio.create_task(self._download_worker(spec, variant, state))
        return state.to_dict()

    def cancel_download(self, model_id: str, quantization: str | None = None) -> dict[str, Any]:
        base_id, req_quant, _ = parse_local_model_id(model_id, quantization)
        validate_allowed_model_id(base_id, req_quant)
        if req_quant:
            keys = [self._download_key(base_id, req_quant)]
        else:
            keys = [k for k, st in self._downloads.items() if st.model_id == base_id]
        for k in keys:
            state = self._downloads.get(k)
            if state and state.status == "downloading":
                state.cancel_event.set()
                state.status = "cancelled"
        return self.get_download_status(base_id, req_quant)

    def resolve_delete_targets(
        self, model_id: str, quantization: str | None = None
    ) -> list[Path]:
        """Return exact .gguf Path(s) that would be deleted for model_id / quantization."""
        base_id, req_quant, explicit = parse_local_model_id(model_id, quantization)
        targets: list[Path] = []
        seen: set[Path] = set()

        def _add(p: Path) -> None:
            rp = p.resolve()
            if rp.parent == self.models_dir and rp not in seen:
                seen.add(rp)
                targets.append(rp)

        if explicit or quantization:
            # First check exact scanned file (handles extra quants like IQ4_XS or custom .gguf)
            for entry in self.scan_downloaded_gguf_files():
                if entry["id"] == model_id or (
                    entry["base_model_id"] == base_id
                    and req_quant
                    and entry["quantization"].upper() == req_quant.upper()
                ):
                    _add(Path(entry["local_path"]))
            # Also include allowlisted expected path (e.g. for partial download cleanup)
            if base_id in ALLOWED_LOCAL_MODELS and req_quant and req_quant.upper() in ALLOWED_LOCAL_MODELS[base_id].variants:
                _add(self.get_model_path(base_id, req_quant))
            if not targets:
                validate_allowed_model_id(base_id, req_quant)
            return targets

        # No quantization specified: validate allowlist and delete all variants of this base model
        spec, _ = validate_allowed_model_id(base_id)
        for q in spec.variants:
            _add(self.get_model_path(base_id, q))
        for entry in self.scan_downloaded_gguf_files():
            if entry["base_model_id"] == base_id:
                _add(Path(entry["local_path"]))
        return targets

    def delete_model(self, model_id: str, quantization: str | None = None) -> dict[str, Any]:
        base_id, req_quant, explicit = parse_local_model_id(model_id, quantization)
        targets = self.resolve_delete_targets(model_id, quantization)
        if base_id in ALLOWED_LOCAL_MODELS:
            if (explicit or quantization) and req_quant:
                dl_key = self._download_key(base_id, req_quant)
                st = self._downloads.get(dl_key)
                if st and st.status == "downloading":
                    st.cancel_event.set()
                    st.status = "cancelled"
                self._downloads.pop(dl_key, None)
            else:
                self.cancel_download(base_id)
                for k in list(self._downloads.keys()):
                    if self._downloads[k].model_id == base_id:
                        self._downloads.pop(k, None)

        deleted_files: list[str] = []
        for path in targets:
            part_path = part_path_for(path)
            meta_path = meta_path_for(path)
            checksum_path = checksum_path_for(path)
            if path.exists():
                path.unlink()
                deleted_files.append(path.name)
            if part_path.exists():
                part_path.unlink()
            if meta_path.exists():
                meta_path.unlink()
            if checksum_path.exists():
                checksum_path.unlink()

        if base_id in ALLOWED_LOCAL_MODELS and (not req_quant or req_quant.upper() in ALLOWED_LOCAL_MODELS[base_id].variants):
            status = self.get_download_status(base_id, req_quant)
            status["deleted_files"] = deleted_files
            return status

        return {
            "model_id": base_id,
            "composite_id": make_local_model_id(base_id, req_quant),
            "quantization": req_quant,
            "status": "idle",
            "deleted_files": deleted_files,
        }

    async def _download_worker(
        self, spec: LocalModelSpec, variant: QuantVariant, state: DownloadState
    ) -> None:
        verified_spec, verified_variant = validate_allowed_model_id(spec.id, variant.quantization)
        download_url = verified_spec.download_url_for(verified_variant.quantization)
        if download_url not in ALLOWED_DOWNLOAD_URLS:
            state.status = "error"
            state.error = "Model URL verification failed."
            return

        final_path = self.get_model_path(spec.id, verified_variant.quantization)
        display_label = f"{verified_spec.display_name} ({verified_variant.quantization})"

        def _on_progress(downloaded: int, total: int, speed_bps: float) -> None:
            state.downloaded_bytes = downloaded
            if total > 0:
                state.total_bytes = total
            state.speed_bps = speed_bps

        def _on_stage(stage: str) -> None:
            state.status = stage

        def _on_restart(reason: str) -> None:
            logger.warning("[LocalModels] Restarting %s cleanly: %s", display_label, reason)
            state.downloaded_bytes = 0
            state.speed_bps = 0.0

        try:
            result = await download_file_resumable(
                download_url,
                final_path,
                expected_sha256=verified_variant.sha256 or None,
                expected_sha256_prefix=verified_variant.sha256_prefix or None,
                expected_bytes=verified_variant.expected_bytes or None,
                display_name=display_label,
                cancel_event=state.cancel_event,
                on_progress=_on_progress,
                on_stage=_on_stage,
                on_restart=_on_restart,
            )
            state.downloaded_bytes = result.bytes_downloaded
            state.total_bytes = result.total_bytes
            state.status = "completed"
        except DownloadCancelledError:
            state.status = "cancelled"
        except (ChecksumMismatchError, DownloadIntegrityError) as exc:
            state.status = "error"
            state.error = str(exc)
        except Exception as exc:
            state.status = "error"
            state.error = f"Download failed for {display_label}: {exc}"

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        return compute_sha256(path)
