"""
agent.py — Async agent loop.

Exposes `agent_stream()` — an async generator that runs a full agent turn
(with tool-calling) and yields structured events the caller can stream
as SSE or consume directly.

Event shapes:
    {"type": "tool_call",   "name": str, "args": dict}
    {"type": "tool_result", "name": str, "result": str}
    {"type": "text",        "content": str}
    {"type": "error",       "content": str}
    {"type": "done"}

Routing logic (checked in order):
    1. If settings.use_llm is True  → Ollama (OpenAI-compatible /v1 endpoint)
    2. Otherwise                    → Gemini (google-genai)

Configure in .env:
    USE_LLM=true               # enable local Ollama
    OLLAMA_BASE_URL=http://localhost:11434   # default
    OLLAMA_MODEL=llama3                     # default
"""

import json
import logging
import os
from typing import AsyncGenerator

from backend.engine.router import ToolRouter

logger = logging.getLogger(__name__)

MAX_TOOL_RESULT_CHARS = 8000

ACTION_TOOLS = {
    # Tab / navigation
    "browser_open_tab",
    "browser_close_tab",
    "browser_navigate",
    # DOM interaction
    "browser_click",
    "browser_fill_input",
    "browser_execute_script",
    # Misc browser actions
    "browser_open_settings",
    "browser_print_page",
    # Download actions
    "browser_cancel_download",
    "browser_erase_download",
    "browser_open_download",
    "browser_show_download",
    # Bookmark write actions
    "browser_create_bookmark",
    "browser_delete_bookmark",
    "browser_delete_bookmark_folder",
    "browser_move_bookmark",
    # Task / memory writes
    "create_task",
    "update_task",
    "delete_task",
    "log_event",
    # Terminal writes
    "create_terminal",
    "write_terminal",
    "kill_terminal",
}


# ── Schema helpers ────────────────────────────────────────────────────────────

def _clean_schema(schema: dict) -> dict:
    """Strip unsupported keys."""
    if not isinstance(schema, dict):
        return schema
    allowed = {"type", "format", "description", "enum", "properties", "required", "items"}
    cleaned = {}
    for k, v in schema.items():
        if k not in allowed:
            continue
        if k == "properties":
            cleaned[k] = {pk: _clean_schema(pv) for pk, pv in v.items()}
        elif k == "items":
            cleaned[k] = _clean_schema(v)
        else:
            cleaned[k] = v
    return cleaned


def _to_openai_tool(tool_dict: dict) -> dict:
    """Convert Friday's ToolSchema to full OpenAI function-calling format."""
    raw = tool_dict.get("input_schema", {})
    if raw.get("type") in ("object", "OBJECT"):
        params = _clean_schema(raw)
    else:
        params = _clean_schema({"type": "object", "properties": raw})
    return {
        "type": "function",
        "function": {
            "name": tool_dict["name"],
            "description": tool_dict["description"],
            "parameters": params,
        },
    }


def _to_slim_openai_tool(tool_dict: dict) -> dict:
    """
    Minimal OpenAI tool schema — strips all parameter-level descriptions,
    keeping only type/enum/required. Cuts token usage by ~70%, which is
    critical for small local models with limited context windows (e.g. 4096).
    """
    def _strip_descriptions(schema: dict) -> dict:
        """Recursively remove 'description' keys from parameter schemas."""
        if not isinstance(schema, dict):
            return schema
        return {
            k: (_strip_descriptions(v) if isinstance(v, dict) else
                {pk: _strip_descriptions(pv) for pk, pv in v.items()} if k == "properties" else
                [_strip_descriptions(i) for i in v] if k == "items" and isinstance(v, list) else
                _strip_descriptions(v) if k == "items" else v)
            for k, v in schema.items()
            if k != "description"  # strip descriptions from parameter properties
        }

    raw = tool_dict.get("input_schema", {})
    if raw.get("type") in ("object", "OBJECT"):
        params = _strip_descriptions(_clean_schema(raw))
    else:
        params = _strip_descriptions(_clean_schema({"type": "object", "properties": raw}))

    # Keep only the first sentence of the tool description to save tokens
    full_desc = tool_dict.get("description", "")
    short_desc = full_desc.split(".")[0].strip() + "." if "." in full_desc else full_desc

    return {
        "type": "function",
        "function": {
            "name": tool_dict["name"],
            "description": short_desc,
            "parameters": params,
        },
    }



# ── Ollama agent (OpenAI-compatible) ─────────────────────────────────────────

async def _ollama_stream(
    message: str,
    history: list[dict],
    tool_router: ToolRouter,
    base_url: str,
    model: str,
) -> AsyncGenerator[dict, None]:
    # Run a full tool-calling agent loop against any OpenAI-compatible local
    # LLM server (LM Studio, Ollama, llama.cpp, etc.) using the OpenAI SDK.

    # The `base_url` should already include the /v1 path if required,
    # e.g. "http://localhost:1234/v1" for LM Studio.

    try:
        from openai import AsyncOpenAI
    except ImportError:
        yield {"type": "error", "content": "openai package is not installed. Run: pip install openai"}
        yield {"type": "done"}
        return

    client = AsyncOpenAI(
        base_url=base_url.rstrip("/"),  # use exactly as configured — e.g. http://localhost:1234/v1
        api_key="lm-studio",            # any non-empty string; LM Studio / Ollama ignore it
    )

    # Use slim schemas for small local models to avoid context overflow.
    # Full schemas can be 5000+ tokens with 24 tools; slim cuts that by ~70%.
    tools = [_to_slim_openai_tool(t) for t in tool_router.list_tools()]

    # Build message list — keep system prompt short to preserve context budget
    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "You are Friday, an AI assistant on the user's Linux machine. "
                "Call tools when needed. Confirm before destructive actions."
            ),
        }
    ]
    for turn in history:
        role = turn.get("role", "user")
        # Gemini uses "model" role; OpenAI uses "assistant"
        if role == "model":
            role = "assistant"
        messages.append({"role": role, "content": turn.get("content", "")})
    messages.append({"role": "user", "content": message})

    try:
        while True:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools if tools else None,
                tool_choice="auto" if tools else None,
            )

            choice = response.choices[0]
            msg = choice.message

            # Append assistant message to conversation
            messages.append(msg.model_dump(exclude_none=True))

            if msg.tool_calls:
                # Execute each tool call
                action_break = False
                for tc in msg.tool_calls:
                    name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        args = {}

                    yield {"type": "tool_call", "name": name, "args": args}

                    try:
                        result = await tool_router.dispatch(name, args)
                    except Exception as exc:
                        result = f"Tool error: {exc}"
                        logger.warning("[Agent/Ollama] Tool %r failed: %s", name, exc)

                    # ── Truncate heavy tool results ──
                    raw_result = result if isinstance(result, (dict, list)) else {"result": result}
                    result_str = json.dumps(raw_result, ensure_ascii=False)

                    if len(result_str) > MAX_TOOL_RESULT_CHARS:
                        if isinstance(raw_result, list) and len(raw_result) > 1:
                            trimmed = list(raw_result)
                            while len(json.dumps(trimmed, ensure_ascii=False)) > MAX_TOOL_RESULT_CHARS and len(trimmed) > 1:
                                trimmed.pop()
                            omitted = len(raw_result) - len(trimmed)
                            trimmed.append({"_note": f"... and {omitted} more items omitted"})
                            result_str = json.dumps(trimmed, ensure_ascii=False)
                            logger.warning("[Agent/Ollama] Tool result from '%s' trimmed to %d/%d items", name, len(trimmed) - 1, len(raw_result))
                        else:
                            result_str = result_str[:MAX_TOOL_RESULT_CHARS] + '… [truncated]"}'
                            logger.warning("[Agent/Ollama] Tool result from '%s' truncated (%d → %d chars)", name, len(json.dumps(raw_result, ensure_ascii=False)), MAX_TOOL_RESULT_CHARS)

                    yield {"type": "tool_result", "name": name, "result": result_str}

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_str,
                    })

                    # ── Action tool: synthesize immediately ──
                    if name in ACTION_TOOLS:
                        messages.append({
                            "role": "user",
                            "content": (
                                "The action completed successfully. "
                                "Confirm to the user in one short sentence that it is done."
                            )
                        })
                        synth_resp = await client.chat.completions.create(
                            model=model,
                            messages=messages,
                            tools=None,
                        )
                        text = synth_resp.choices[0].message.content or "Done."
                        yield {"type": "text", "content": text}
                        action_break = True
                        break
                
                if action_break:
                    break
            else:
                # No more tool calls → final text response
                text = msg.content or ""
                if text:
                    yield {"type": "text", "content": text}
                break

    except Exception as exc:
        logger.exception("[Agent/Ollama] Unhandled error")
        yield {"type": "error", "content": str(exc)}

    yield {"type": "done"}


# ── Public API ────────────────────────────────────────────────────────────────

async def agent_stream(
    message: str,
    history: list[dict],
    tool_router: ToolRouter,
    model: str | None = None,
) -> AsyncGenerator[dict, None]:
    """
    Route a single agent turn to the local LLM server (Ollama, LM Studio).

    Args:
        message:     The user's latest message.
        history:     Prior turns as [{role, content}, ...].
        tool_router: The server's ToolRouter.
        model:       Optional override for the model name.
    """
    from backend.config import settings

    if not settings.use_llm:
        yield {"type": "error", "content": "USE_LLM is disabled but no cloud provider is configured. Please enable local LLM."}
        yield {"type": "done"}
        return

    chosen_model = model or settings.ollama_model
    logger.info("[Agent] Routing to local LLM: %s @ %s", chosen_model, settings.ollama_base_url)
    async for event in _ollama_stream(
        message, history, tool_router,
        base_url=settings.ollama_base_url,
        model=chosen_model,
    ):
        yield event
