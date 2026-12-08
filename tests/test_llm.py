from __future__ import annotations

import pytest

from tutor_router.llm import LLMError, ScriptedLLM, extract_code_blocks, extract_json


def test_extract_json_variants() -> None:
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json('The answer is {"a": 3} as shown') == {"a": 3}
    with pytest.raises(LLMError):
        extract_json("no json here")


def test_extract_code_blocks_keeps_context() -> None:
    blocks = extract_code_blocks(
        "Code:\n```python\nx = 1\n```\nTests:\n```python\nassert x == 1\n```"
    )
    assert [b.body.strip() for b in blocks] == ["x = 1", "assert x == 1"]
    assert "Tests" in blocks[1].preceding_text


def test_scripted_llm_sequence_and_errors() -> None:
    llm = ScriptedLLM(["one", LLMError("boom")])
    assert llm.complete([{"role": "user", "content": "hi"}]).text == "one"
    with pytest.raises(LLMError):
        llm.complete([])
    with pytest.raises(LLMError, match="exhausted"):
        llm.complete([])
