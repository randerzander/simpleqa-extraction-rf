#!/usr/bin/env python3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import embed_chunks_to_lancedb, retrieve


def main() -> None:
    test_text = "\n".join(
        [
            "GPU acceleration improves training throughput for large language models.",
            "Vector databases enable fast semantic search over embedded text chunks.",
            "LanceDB stores vectors and metadata for retrieval-augmented generation workflows.",
            "Pyreadability extracts article text while markitdown can convert rich documents.",
            "Token chunking controls context size before embedding and retrieval.",
        ]
    )
    query = "Which storage system is used for vector search in this test?"

    table_name = f"chunk_embed_retrieve_test_{int(time.time())}"
    db_path = "data/lancedb_test"

    print(f"table_name={table_name}")
    print(f"db_path={db_path}")

    t0 = time.perf_counter()
    write_result = embed_chunks_to_lancedb(
        text=test_text,
        table_name=table_name,
        db_path=db_path,
        source_id="standalone_test_text",
        num_tokens=64,
    )
    t1 = time.perf_counter()

    hits = retrieve(
        query=query,
        top_k=10,
        table_name=table_name,
        db_path=db_path,
    )
    t2 = time.perf_counter()

    print(
        "write_result:",
        {
            "chunks_written": write_result.get("chunks_written"),
            "embed_time_s": write_result.get("embed_time_s"),
            "db_write_time_s": write_result.get("db_write_time_s"),
        },
    )
    print(f"end_to_end_write_s={t1 - t0:.2f}")
    print(f"retrieve_s={t2 - t1:.2f}")
    print(f"hits={len(hits)}")

    for i, hit in enumerate(hits, start=1):
        text = str(hit.get("text", "")).strip().replace("\n", " ")
        score = hit.get("_distance") if "_distance" in hit else hit.get("score")
        print(f"rank={i} score={score} text={text[:220]}")


if __name__ == "__main__":
    main()
