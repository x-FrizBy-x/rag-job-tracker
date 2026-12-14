import json

import httpx
import pytest

from jobcopilot.embeddings import EmbeddingError, OllamaEmbedder


def _embedder(handler, **kwargs) -> OllamaEmbedder:
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")
    return OllamaEmbedder(model="bge-m3", dim=3, client=client, **kwargs)


def test_batches_requests_and_keeps_order():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200, json={"embeddings": [[float(len(t)), 0.0, 1.0] for t in body["input"]]}
        )

    vectors = _embedder(handler, batch_size=2).embed(["a", "bb", "ccc"])
    assert vectors == [[1.0, 0.0, 1.0], [2.0, 0.0, 1.0], [3.0, 0.0, 1.0]]
    assert [r["input"] for r in requests] == [["a", "bb"], ["ccc"]]
    assert requests[0]["model"] == "bge-m3"


def test_wrong_dimension_is_an_error():
    embedder = _embedder(lambda r: httpx.Response(200, json={"embeddings": [[1.0, 2.0]]}))
    with pytest.raises(EmbeddingError, match="2 dimensions"):
        embedder.embed(["x"])


def test_http_failure_explains_how_to_fix():
    embedder = _embedder(lambda r: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(EmbeddingError, match="ollama pull bge-m3"):
        embedder.embed(["x"])
