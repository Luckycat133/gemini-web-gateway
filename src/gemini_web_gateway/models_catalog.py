"""Model catalog, family detection, and model/thinking resolution for the gateway."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
import re
from typing import Any

from gemini_web_core.constants import gemini_4_model_family, is_auto_model_name
from gemini_web_core.services.model_policy import account_model_tier, membership_restriction

_ADVERTISED_MODELS: tuple[dict[str, Any], ...] = tuple(
    {
        "id": model_id,
        "name": display_name,
        "object": "model",
        "created": 1735689600,
        "owned_by": "gemini-web-mcp",
        "channel": "gemini-web",
        "context_length": 1048576,
        "max_output_tokens": 128000,
        "effort_levels": list(effort_levels),
    }
    for model_id, display_name, effort_levels in (
        ("gemini-4-auto", "Gemini 4 Auto", ("low",)),
        ("gemini-4-helium", "Gemini 4 Helium", ("low", "medium", "high")),
        ("gemini-4-neon", "Gemini 4 Neon", ("low", "medium", "high")),
        ("gemini-4-carbon", "Gemini 4 Carbon", ("low", "medium", "high")),
    )
)


_ADVERTISED_MODELS_BY_FAMILY: dict[str, dict[str, Any]] = {
    "auto": _ADVERTISED_MODELS[0],
    "helium": _ADVERTISED_MODELS[1],
    "neon": _ADVERTISED_MODELS[2],
    "carbon": _ADVERTISED_MODELS[3],
}


_KNOWN_UPSTREAM_MODEL_FAMILIES: dict[str, str] = {
    "1d44b34bcaa1c04d": "auto",
    "56fdd199312815e2": "helium",
    "797f3d0293f288ad": "neon",
    "95a4c0abcba24364": "carbon",
}


_MODEL_BASE_ALIASES = {
    "auto": "auto",
    "自动": "auto",
    "gemini-auto": "auto",
    "gemini-4-auto": "auto",
    "gemini-自动": "auto",
    "helium": "helium",
    "4 helium": "helium",
    "gemini-helium": "helium",
    "gemini-4-helium": "helium",
    "氦": "helium",
    "gemini-氦": "helium",
    # Google replaced gemini-4-hydrogen in-place with gemini-4-helium (56fdd199312815e2) on 2026-12-19.
    "hydrogen": "helium",
    "4 hydrogen": "helium",
    "gemini-hydrogen": "helium",
    "gemini-4-hydrogen": "helium",
    "氢": "helium",
    "gemini-氢": "helium",
    "flash": "helium",
    "neon": "neon",
    "4 neon": "neon",
    "gemini-neon": "neon",
    "gemini-4-neon": "neon",
    "pro": "neon",
    "carbon": "carbon",
    "4 carbon": "carbon",
    "gemini-carbon": "carbon",
    "gemini-4-carbon": "carbon",
    "thinking": "carbon",
    # Google migrated gemini-4-argon routes to gemini-4-carbon on 2026-12-15.
    "argon": "carbon",
    "4 argon": "carbon",
    "gemini-argon": "carbon",
    "gemini-4-argon": "carbon",
}


def _copy_advertised_model(item: Mapping[str, Any]) -> dict[str, Any]:
    copied = dict(item)
    if isinstance(copied.get("effort_levels"), (list, tuple)):
        copied["effort_levels"] = list(copied["effort_levels"])
    return copied


def _identify_known_web_family(item: Any) -> str | None:
    model_id = str(getattr(item, "model_id", "") or "").strip().lower()
    if model_id in _KNOWN_UPSTREAM_MODEL_FAMILIES:
        return _KNOWN_UPSTREAM_MODEL_FAMILIES[model_id]

    candidates: list[str] = []
    for attr in ("model_name", "display_name"):
        val = getattr(item, attr, None)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip())
    aliases = getattr(item, "aliases", None)
    if isinstance(aliases, (list, tuple, set)):
        for alias in aliases:
            if isinstance(alias, str) and alias.strip():
                candidates.append(alias.strip())

    for cand in candidates:
        low = cand.lower()
        slug = re.sub(r"[\s_]+", "-", low)
        if low in _MODEL_BASE_ALIASES:
            return _MODEL_BASE_ALIASES[low]
        if slug in _MODEL_BASE_ALIASES:
            return _MODEL_BASE_ALIASES[slug]
        if is_auto_model_name(low):
            return "auto"
        family = gemini_4_model_family(low)
        if family:
            if family == "argon":
                return "carbon"
            if family == "hydrogen":
                return "helium"
            return family

    for cand in candidates[:2]:
        low = cand.lower()
        if "自动" in low or re.search(r"\bauto\b", low):
            return "auto"
        if "氦" in low or "氢" in low:
            return "helium"
        for fam in ("helium", "hydrogen", "neon", "carbon", "argon"):
            if re.search(rf"\b{fam}\b", low):
                if fam == "argon":
                    return "carbon"
                if fam == "hydrogen":
                    return "helium"
                return fam
    return None


def _normalize_discovered_model_id(raw_name: str, raw_display: str, model_id: str) -> str:
    base = raw_name or raw_display or model_id
    slug = re.sub(r"[^a-z0-9._-]+", "-", base.lower()).strip("-")
    if not slug:
        return model_id.lower() or "gemini-web-unknown"
    if slug.startswith("gemini-"):
        suffix = slug[len("gemini-") :]
        ver_match = re.match(r"^(\d+(?:\.\d+)?)\s+(.+)$", raw_display.strip())
        if ver_match and not re.match(r"^\d", suffix):
            disp_tail = re.sub(r"[^a-z0-9._-]+", "-", ver_match.group(2).lower()).strip("-")
            if disp_tail == suffix:
                return f"gemini-{ver_match.group(1)}-{suffix}"
        return slug
    return f"gemini-{slug}" if slug != model_id.lower() else slug


def build_live_advertised_models(client: Any | None) -> list[dict[str, Any]]:
    """Build gateway web model list from a live initialized client, falling back to static defaults."""
    fallback = [_copy_advertised_model(item) for item in _ADVERTISED_MODELS]
    if client is None:
        return fallback

    discovered: Any = None
    list_models_fn = getattr(client, "list_models", None)
    if callable(list_models_fn):
        with suppress(Exception):
            discovered = list_models_fn()
    elif getattr(client, "_running", False):
        registry = getattr(client, "_model_registry", None)
        if isinstance(registry, Mapping) and registry:
            discovered = list(registry.values())

    if not discovered:
        return _filter_models_for_account_tier(fallback, client)

    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in discovered:
        if getattr(item, "is_available", True) is False:
            continue
        upstream_model_id = str(getattr(item, "model_id", "") or "").strip()
        family = _identify_known_web_family(item)
        if family and family in _ADVERTISED_MODELS_BY_FAMILY:
            entry = _copy_advertised_model(_ADVERTISED_MODELS_BY_FAMILY[family])
            entry["channel"] = "gemini-web"
            if upstream_model_id:
                entry["upstream_model_id"] = upstream_model_id
        else:
            raw_name = str(getattr(item, "model_name", "") or "").strip()
            raw_display = str(getattr(item, "display_name", "") or "").strip()
            norm_id = _normalize_discovered_model_id(raw_name, raw_display, upstream_model_id)
            display_name = raw_display or raw_name or norm_id
            entry = {
                "id": norm_id,
                "name": display_name,
                "object": "model",
                "created": 1735689600,
                "owned_by": "gemini-web-mcp",
                "channel": "gemini-web",
                "context_length": 1048576,
                "max_output_tokens": 128000,
                "effort_levels": ["low", "medium", "high"],
            }
            if upstream_model_id:
                entry["upstream_model_id"] = upstream_model_id
            description = str(getattr(item, "description", "") or "").strip()
            if description:
                entry["description"] = description
        canonical_id = str(entry["id"]).lower()
        if canonical_id in seen_ids:
            continue
        seen_ids.add(canonical_id)
        results.append(entry)

    return _filter_models_for_account_tier(results if results else fallback, client)


def _filter_models_for_account_tier(
    models: list[dict[str, Any]], client: Any | None
) -> list[dict[str, Any]]:
    if client is None:
        return models
    tier = None
    with suppress(Exception):
        tier = account_model_tier(client)
    if tier is None:
        return models
    filtered: list[dict[str, Any]] = []
    for entry in models:
        slug = str(entry.get("id") or "").lower()
        fam = _MODEL_BASE_ALIASES.get(slug)
        if fam is None:
            fam = gemini_4_model_family(slug)
        if fam is not None:
            policy_fam = "flash" if fam in {"helium", "hydrogen"} else fam
            if membership_restriction(tier, policy_fam, "query") is not None:
                continue
        filtered.append(entry)
    if filtered:
        return filtered
    return [_copy_advertised_model(_ADVERTISED_MODELS_BY_FAMILY["auto"])]


def _resolve_model_and_thinking(
    raw_model: str | None,
    *,
    effort: str | None = None,
    thinking_type: str | None = None,
    max_tokens: int | None = None,
    has_tools: bool = False,
) -> tuple[str, str]:
    cleaned = re.sub(r"\[[^\]]+\]$", "", (raw_model or "").strip()).lower()
    inferred_level: str | None = None
    for suffix in ("-low", "-medium", "-high"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
            inferred_level = suffix[1:]
            break
    model = _MODEL_BASE_ALIASES.get(cleaned, "helium")
    raw_effort = (effort or "").strip().lower()
    if raw_effort in {"low", "medium", "high"}:
        thinking = raw_effort
    elif raw_effort in {"max", "xhigh"}:
        thinking = "high"
    elif (thinking_type or "").strip().lower() == "disabled":
        thinking = "low"
    elif inferred_level is not None:
        thinking = inferred_level
    else:
        thinking = "medium"
    # Fast-path short utility requests (e.g., title/topic classifiers) when not
    # explicitly requesting high thinking or carrying tool definitions.
    if (
        inferred_level is None
        and not has_tools
        and isinstance(max_tokens, int)
        and 0 < max_tokens <= 128
        and raw_effort not in {"high", "max", "xhigh"}
    ):
        thinking = "low"
    if model == "auto":
        thinking = "low"
    return model, thinking

