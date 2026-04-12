"""
mpc_core/router.py

Unified model router: Ollama (local) · Anthropic (cloud) · Google (cloud).
All public functions return plain text (the model's raw response).
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

# ── Cloud model catalogue ─────────────────────────────────────────────────────
ANTHROPIC_MODELS = [
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
    "claude-opus-4-5",        # kept for backward compat
]

GOOGLE_MODELS = [
    "gemini-2.5-pro-preview-03-25",
    "gemini-2.0-flash",
    "gemini-1.5-pro",
    "gemini-1.5-flash",
]

DEFAULT_MODEL = "claude-sonnet-4-6"
OLLAMA_HOST   = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


# ── Ollama discovery ──────────────────────────────────────────────────────────

def list_ollama_models(host: str = OLLAMA_HOST) -> list[str]:
    """Return installed Ollama model names, or [] if Ollama is not running."""
    try:
        req = urllib.request.Request(f"{host}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read())
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def all_models(host: str = OLLAMA_HOST) -> dict:
    """Return full model catalogue for the UI dropdown."""
    return {
        "ollama": list_ollama_models(host),
        "anthropic": ANTHROPIC_MODELS,
        "google": GOOGLE_MODELS,
    }


# ── Routing ───────────────────────────────────────────────────────────────────

def call_model(
    system: str,
    user: str,
    model: str = DEFAULT_MODEL,
    api_key: str = "",
    max_tokens: int = 4096,
    ollama_host: str = OLLAMA_HOST,
) -> str:
    """
    Route a (system, user) prompt to the correct backend and return the text.
    Priority:
      1. If model is in installed Ollama list → Ollama
      2. If model starts with "gemini" → Google AI
      3. Otherwise → Anthropic
    """
    installed_ollama = list_ollama_models(ollama_host)
    if _matches_ollama(model, installed_ollama):
        return _call_ollama(system, user, model, ollama_host, max_tokens)
    if model.lower().startswith("gemini"):
        key = api_key or os.environ.get("GOOGLE_API_KEY", "")
        return _call_google(system, user, model, key, max_tokens)
    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    return _call_anthropic(system, user, model, key, max_tokens)


def backend_for(model: str, ollama_host: str = OLLAMA_HOST) -> str:
    """Return 'ollama' | 'google' | 'anthropic'."""
    installed = list_ollama_models(ollama_host)
    if _matches_ollama(model, installed):
        return "ollama"
    if model.lower().startswith("gemini"):
        return "google"
    return "anthropic"


# ── Private helpers ───────────────────────────────────────────────────────────

def _matches_ollama(model: str, installed: list[str]) -> bool:
    if model in installed:
        return True
    base = model.split(":")[0].lower()
    return any(m.lower().startswith(base) for m in installed)


def _call_ollama(system: str, user: str, model: str, host: str, max_tokens: int) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        "stream": False,
        "options": {"num_predict": max_tokens},
    }).encode()
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read())
    return data["message"]["content"]


def _call_anthropic(system: str, user: str, model: str, api_key: str, max_tokens: int) -> str:
    import anthropic  # lazy import keeps module importable even without the package
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text


def _call_google(system: str, user: str, model: str, api_key: str, max_tokens: int) -> str:
    import google.generativeai as genai  # lazy import
    genai.configure(api_key=api_key)
    g_model = genai.GenerativeModel(
        model_name=model,
        system_instruction=system,
        generation_config={"max_output_tokens": max_tokens},
    )
    response = g_model.generate_content(user)
    return response.text
