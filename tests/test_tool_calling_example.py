"""Exercise the tool-calling example without a running model."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("invalid", ["{", "[]", "null", '"text"', "42", None])
def test_bad_arguments_do_not_interrupt_other_calls(monkeypatch, invalid):
    client = Mock()
    monkeypatch.setitem(sys.modules, "_vllm_env", SimpleNamespace(
        make_client=lambda: (client, "test-model"),
    ))
    monkeypatch.setitem(sys.modules, "termcolor", SimpleNamespace(colored=str))
    path = Path(__file__).resolve().parents[1] / "examples/tool_calling.py"
    spec = importlib.util.spec_from_file_location("tool_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    def call(identifier, arguments):
        function = SimpleNamespace(name="get_current_weather", arguments=arguments)
        return SimpleNamespace(id=identifier, function=function)

    first = Mock(tool_calls=[call("bad", invalid), call("good", '{"location":"Warsaw"}')])
    first.model_dump.return_value = {"role": "assistant", "content": None}
    final = Mock()
    final.model_dump.return_value = {"role": "assistant", "content": "Sunny"}
    client.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=msg)]) for msg in (first, final)
    ]
    example.call_function = Mock(return_value='{"weather":"sunny"}')
    history = []
    example.add_turn("Weather?", history)

    example.call_function.assert_called_once_with("get_current_weather", {"location": "Warsaw"})
    replies = [msg for msg in history if msg["role"] == "tool"]
    assert [msg["tool_call_id"] for msg in replies] == ["bad", "good"]
    assert "error" in json.loads(replies[0]["content"])
    assert json.loads(replies[1]["content"]) == {"weather": "sunny"}
    assert history[-1]["content"] == "Sunny"
