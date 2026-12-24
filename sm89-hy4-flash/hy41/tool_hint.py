# SPDX-License-Identifier: Apache-2.0
"""Opt-in native tool syntax for Hy4.1-Flash Chat Completions requests."""

HINT = (
    "For a function call use the native format "
    "<tool_calls:opensource><tool_call:opensource>{function-name}"
    "<arg_key:opensource>{argument-name}</arg_key:opensource>"
    "<arg_value:opensource>{value}</arg_value:opensource>"
    "</tool_call:opensource></tool_calls:opensource>. "
    "Repeat the key and value pair for each parameter."
)


def with_tool_hint(payload: dict) -> dict:
    """Return the payload with a hint for Hy4.1, leaving the caller's history intact."""
    messages = payload.get("messages")
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools or payload.get("tool_choice") == "none":
        return payload
    if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
        return payload

    first = messages[0]
    if first.get("role") == "system":
        content = first.get("content")
        if not isinstance(content, str) or HINT in content:
            return payload
        first = {**first, "content": f"{content}\n\n{HINT}"}
        return {**payload, "messages": [first, *messages[1:]]}
    if first.get("role") == "user":
        return {**payload, "messages": [{"role": "system", "content": HINT}, *messages]}
    return payload
