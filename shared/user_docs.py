from __future__ import annotations

import hashlib
import re
import uuid
from collections import OrderedDict
from dataclasses import replace
from typing import TYPE_CHECKING

from shared.retrieval import BM25Index

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

OWNER_FIELD = "propietario"
DOCUMENT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}\.md$")
MAX_BYTES = 2 * 1024 * 1024
MAX_DOCUMENTS = 50
OWN_LIBRARY = "propio"
CACHE_SIZE = 32


def owner_key(cliente_id: uuid.UUID, api_key_id: uuid.UUID | None) -> str:

    return f"{cliente_id}:{api_key_id or '-'}"


def own_doc_id(row_id: uuid.UUID, nombre: str) -> str:

    return f"{OWN_LIBRARY}/{row_id}/{nombre}"


def sha256(text: str) -> str:

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _owner_filter(owner: str, doc_id: str | None = None):

    from qdrant_client import models

    must = [models.FieldCondition(key=OWNER_FIELD, match=models.MatchValue(value=owner))]

    if doc_id is not None:
        must.append(models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)))

    return models.Filter(must=must)


class UserIndex:

    def __init__(self, client: QdrantClient, collection: str):

        self.client = client
        self.collection = collection
        self._versions: dict[str, int] = {}
        self._chunks: OrderedDict[tuple[str, int], list[dict]] = OrderedDict()
        self._bm25: OrderedDict[tuple[str, int], BM25Index] = OrderedDict()

    def _version(self, owner: str) -> int:

        return self._versions.get(owner, 0)

    def _changed(self, owner: str) -> None:

        self._versions[owner] = self._version(owner) + 1

    def _remember(self, cache: OrderedDict, key, value):

        cache[key] = value
        cache.move_to_end(key)

        while len(cache) > CACHE_SIZE:
            cache.popitem(last=False)

        return value

    def ensure_collection(self, dim: int) -> None:

        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            return

        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        self.client.create_payload_index(self.collection, OWNER_FIELD, models.PayloadSchemaType.KEYWORD)
        self.client.create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD)

    def add(self, owner: str, doc_id: str, markdown: str, chunk_size: int, chunk_overlap: int, config: dict) -> int:

        from shared.ingest import (
            SourceDoc,
            chunk_documents,
            content_chunk_ids,
            get_embedder,
            get_tables_from_docs,
            upsert_chunks,
        )

        doc = SourceDoc(doc_id=doc_id, library=OWN_LIBRARY, text=markdown)
        tables = get_tables_from_docs(doc)[0]
        chunks = content_chunk_ids(chunk_documents([doc], tables, chunk_size, chunk_overlap))
        chunks = [replace(c, chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{owner}#{c.chunk_id}"))) for c in chunks]

        if not chunks:
            return 0

        self.ensure_collection(get_embedder().get_dimension())
        added = upsert_chunks(self.client, chunks, self.collection, {**config, OWNER_FIELD: owner})
        self._changed(owner)

        return added

    def delete(self, owner: str, doc_id: str) -> None:

        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            self.client.delete(self.collection, points_selector=models.FilterSelector(filter=_owner_filter(owner, doc_id)))

        self._changed(owner)

    def chunks(self, owner: str) -> list[dict]:

        key = (owner, self._version(owner))

        if key in self._chunks:
            return self._chunks[key]

        found = []

        if self.client.collection_exists(self.collection):
            offset = None

            while True:
                points, offset = self.client.scroll(
                    collection_name=self.collection,
                    scroll_filter=_owner_filter(owner),
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                found.extend(p.payload for p in points)

                if offset is None:
                    break

        return self._remember(self._chunks, key, found)

    def search(self, owner: str, vector: list[float], k: int) -> list[dict]:

        if not self.chunks(owner):
            return []

        hits = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            query_filter=_owner_filter(owner),
            limit=k,
        ).points

        return [{**h.payload, "score": h.score} for h in hits if h.payload.get(OWNER_FIELD) == owner]

    def bm25(self, owner: str, corpus: list[dict]) -> BM25Index | None:

        own = self.chunks(owner)

        if not own:
            return None

        key = (owner, self._version(owner))

        if key in self._bm25:
            return self._bm25[key]

        return self._remember(self._bm25, key, BM25Index(corpus + own))
