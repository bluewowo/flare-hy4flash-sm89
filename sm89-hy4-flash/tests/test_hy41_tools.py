# SPDX-License-Identifier: Apache-2.0
"""Exercise the opt-in Hy4.1 Chat Completions payload transformation."""
import copy
import runpy
from pathlib import Path

import pytest

hint = runpy.run_path(str(Path(__file__).resolve().parents[1] / "hy41/tool_hint.py"))
apply_hint = hint["with_tool_hint"]
user = {"role": "user", "content": "Find a route."}
tool = {"type": "function", "function": {"name": "route", "parameters": {"type": "object"}}}


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("system", [True, False])
def test_hint_preserves_conversation_and_options(stream, system):
    messages = [{"role": "system", "content": "Keep units."}, user] if system else [user]
    body = dict(messages=messages, tools=[tool], tool_choice="auto", stream=stream)
    original = copy.deepcopy(body)
    result = apply_hint(body)
    assert body == original
    assert apply_hint(result) == result
    first, *rest = result["messages"]
    assert first["role"] == "system"
    assert first["content"] == ("Keep units.\n\n" if system else "") + hint["HINT"]
    assert "<tool_calls:opensource>" in first["content"]
    assert "<arg_value:opensource>" in first["content"]
    assert {**result, "messages": rest} == {**original, "messages": [user]}


@pytest.mark.parametrize("changes", [
    {"tools": []}, {"tools": None}, {"tool_choice": "none"}, {"messages": []},
    {"messages": [{"role": "system", "content": [{"type": "text", "text": "Keep."}]}, user]},
    {"messages": [{"role": "developer", "content": "Keep."}, user]},
])
def test_skipped_requests(changes):
    body = {"messages": [user], "tools": [tool], **changes}
    assert apply_hint(body) == body
