import structlog

from app.log import configure_logging
from shared.ingest import (
    build_qdrant_client,
    chunk_documents,
    get_tables_from_docs,
    load_corpus,
    sync_index,
)
from shared.pipeline import PipelineConfig
from shared.settings import settings
from shared.tables import save_table_records

logger = structlog.get_logger("app.reindex")


def main() -> None:

    configure_logging()
    config = PipelineConfig.from_yaml(settings.pipeline_config_path)
    client = build_qdrant_client()

    docs = load_corpus(config.corpus_dir)

    if not docs:
        raise SystemExit(f"{config.corpus_dir}: no hay documentos .md")

    tables = [
        t for doc in docs 
                for t in get_tables_from_docs(doc)[0]
    ]
    
    chunks = chunk_documents(docs, tables, config.chunk_size, config.chunk_overlap)

    try:
        table_records = save_table_records(docs, config.corpus_dir)
    except OSError as exc:
        table_records = {}
        logger.warning("registros_de_tablas_no_guardados", error=str(exc))

    result = sync_index(
        client,
        chunks,
        alias=config.collection,
        config={
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "embedding_model": settings.embedding_model,
            "embedding_revision": settings.embedding_revision,
        },
    )

    logger.info(
        "reindex",
        alias=config.collection,
        docs=len(docs),
        chunks=len(chunks),
        table_records=table_records,
        result=result,
    )


if __name__ == "__main__":
    main()
