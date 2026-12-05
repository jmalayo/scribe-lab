import pytest
from qdrant_client import QdrantClient, models

from shared.user_docs import OWNER_FIELD, UserIndex, own_doc_id, owner_key
from tests.unit.test_pipeline import make_chunk, make_pipeline

A = owner_key("0b7e4f2a-1c3d-4e5f-8a9b-1234567890ab", None)
B = owner_key("1c8f5a3b-2d4e-4f60-9bac-234567890abc", None)


def point(i, owner, doc_id, vector):

    payload = {"chunk_id": f"p{i}", "doc_id": doc_id, "text": f"texto propio {i}", "chunk_index": 0, "tables": [], OWNER_FIELD: owner}

    return models.PointStruct(id=i, vector=vector, payload=payload)


@pytest.fixture
def index():

    found = UserIndex(QdrantClient(":memory:"), "documentos_usuarios")
    found.ensure_collection(3)
    found.client.upsert(
        "documentos_usuarios",
        points=[
            point(1, A, "propio/1/a.md", [1.0, 0.0, 0.0]),
            point(2, A, "propio/2/b.md", [0.9, 0.1, 0.0]),
            point(3, B, "propio/3/a.md", [1.0, 0.0, 0.0]),
        ],
    )

    return found


def test_owner_keys_and_document_ids():

    assert owner_key("c", None) == "c:-"
    assert owner_key("c", "k") == "c:k"
    assert own_doc_id("r", "x.md") == "propio/r/x.md"


def test_each_owner_only_reads_and_finds_their_chunks(index):

    assert sorted(c["chunk_id"] for c in index.chunks(A)) == ["p1", "p2"]
    assert [c["chunk_id"] for c in index.chunks(B)] == ["p3"]
    assert {c[OWNER_FIELD] for c in index.search(A, [1.0, 0.0, 0.0], 10)} == {A}
    assert index.search(owner_key("otro", None), [1.0, 0.0, 0.0], 10) == []


def test_deleting_a_document_only_touches_that_owner_and_refreshes_the_cache(index):

    index.chunks(A)
    index.delete(A, "propio/1/a.md")

    assert [c["chunk_id"] for c in index.chunks(A)] == ["p2"]
    assert [c["chunk_id"] for c in index.chunks(B)] == ["p3"]


def test_bm25_joins_the_corpus_with_the_owner_chunks_only(index):

    corpus = [{"chunk_id": "c0", "doc_id": "lib/x.md", "text": "texto del corpus"}]

    ranked = index.bm25(A, corpus).search("texto propio", 10)

    assert {c["chunk_id"] for c in ranked} == {"c0", "p1", "p2"}
    assert index.bm25(owner_key("otro", None), corpus) is None


class FakeUserIndex:

    def __init__(self):
        self.calls = []

    def search(self, owner, vector, k):
        self.calls.append(owner)
        return [make_chunk(9, 0.95) | {"chunk_id": "propio", OWNER_FIELD: owner}] if owner == A else []

    def bm25(self, owner, corpus):
        return None


def test_the_pipeline_adds_own_chunks_only_for_their_owner():

    pipeline = make_pipeline()
    pipeline.user_index = FakeUserIndex()

    mine = [c["chunk_id"] for c in pipeline.retrieve("q", owner=A).chunks]
    other = [c["chunk_id"] for c in pipeline.retrieve("q", owner=B).chunks]
    anonymous = [c["chunk_id"] for c in pipeline.retrieve("q").chunks]

    assert mine[0] == "propio"
    assert "propio" not in other and "propio" not in anonymous
    assert pipeline.user_index.calls == [A, B]
    assert pipeline.run("q", owner=A).chunks[0]["chunk_id"] == "propio"
