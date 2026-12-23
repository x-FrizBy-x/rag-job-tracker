import json

import httpx
import pytest

from jobcopilot.llm import LLMError, OllamaLLM


def _llm(handler, **kwargs) -> OllamaLLM:
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")
    return OllamaLLM(model="qwen3.5:9b", client=client, **kwargs)


def _answer(content):
    return lambda request: httpx.Response(200, json={"message": {"content": content}})


def test_sends_system_and_user_without_thinking():
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": " Hi. "}})

    assert _llm(handler, num_ctx=4096).complete("be brief", "hello") == "Hi."
    body = requests[0]
    assert body["model"] == "qwen3.5:9b"
    assert body["stream"] is False and body["think"] is False
    assert body["options"] == {"temperature": 0.0, "num_ctx": 4096}
    assert body["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
    ]


def test_strips_inline_reasoning():
    llm = _llm(_answer("<think>\nlet me see\n</think>\n\nThe answer."))
    assert llm.complete("s", "u") == "The answer."


@pytest.mark.parametrize("content", ["", "<think>only thoughts</think>"])
def test_empty_answer_is_an_error(content):
    with pytest.raises(LLMError, match="empty answer"):
        _llm(_answer(content)).complete("s", "u")


def test_unexpected_payload_is_an_error():
    with pytest.raises(LLMError, match="unexpected"):
        _llm(lambda r: httpx.Response(200, json={"error": "x"})).complete("s", "u")


def test_http_failure_says_how_to_fix():
    with pytest.raises(LLMError, match=r"ollama pull qwen3\.5:9b"):
        _llm(lambda r: httpx.Response(404, json={"error": "model not found"})).complete("s", "u")
