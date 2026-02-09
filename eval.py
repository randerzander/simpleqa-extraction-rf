#!/usr/bin/env python3
import csv
import json
import tempfile
import time
from pathlib import Path

from utils import (
    embed_chunks_to_lancedb,
    get_vllm_model_name,
    get_vllm_openai_client,
    parse_html_file_to_text,
    preload_local_embedding_model,
    retrieve,
)


def load_query(csv_path: Path, query_num: int) -> tuple[str, str]:
    if query_num < 1:
        raise ValueError("query_num must be >= 1")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            if idx == query_num:
                question = (row.get("problem") or "").strip()
                answer = (row.get("answer") or "").strip()
                if not question:
                    raise ValueError(f"query {query_num} has empty problem field")
                return question, answer
    raise ValueError(f"query {query_num} not found in {csv_path}")


def resolve_query_dir(data_root: Path, query_num: int) -> Path:
    q_prefixed = data_root / f"q{query_num}"
    numeric = data_root / str(query_num)
    if q_prefixed.exists() and q_prefixed.is_dir():
        return q_prefixed
    if numeric.exists() and numeric.is_dir():
        return numeric
    raise FileNotFoundError(f"No directory found for query {query_num}: tried {q_prefixed} and {numeric}")


def list_html_files(query_dir: Path) -> list[Path]:
    html_files = sorted(query_dir.glob("*.html"))
    if not html_files:
        raise FileNotFoundError(f"No HTML files found in {query_dir}")
    return html_files


def build_context_from_file(html_file: Path, parser_name: str) -> str:
    text = parse_html_file_to_text(html_file, parsers=(parser_name,))
    return f"[source: {html_file.name}]\n{text}"


def extract_response_text(choice_message: object) -> str:
    content = getattr(choice_message, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    return ""


def run_llm(client: object, model: str, question: str, context: str, max_tokens: int) -> tuple[str, float, int | None, int | None]:
    max_prompt_chars = 900_000
    overhead = len(build_prompt(question, ""))
    max_context_chars = max(1000, max_prompt_chars - overhead)
    working_context = context
    if len(working_context) > max_context_chars:
        print(
            f"[run_llm] prompt too large, auto-truncating context "
            f"from {len(working_context)} to {max_context_chars} chars"
        )
        working_context = working_context[:max_context_chars]

    prompt = build_prompt(question, working_context)
    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    elapsed = time.perf_counter() - t0
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
    text = extract_response_text(response.choices[0].message)
    if not text:
        text = "[no final content returned by model]"
    return text, elapsed, prompt_tokens, completion_tokens


def build_prompt(question: str, context: str) -> str:
    return (
        "Use the provided context to answer the question.\n"
        "Return only the final answer text with no reasoning.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
    )


def make_stats() -> dict[str, float | int]:
    return {
        "queries": 0,
        "parse_time_s": 0.0,
        "embed_time_s": 0.0,
        "db_write_time_s": 0.0,
        "retrieve_time_s": 0.0,
        "answer_time_s": 0.0,
        "tokens_in": 0,
        "tokens_out": 0,
        "exact_match": 0,
        "nonempty_response": 0,
    }


def normalize_answer(text: str) -> str:
    return " ".join(text.strip().lower().split())


def print_summary(name: str, stats: dict[str, float | int]) -> None:
    queries = int(stats["queries"])
    parse_time_s = float(stats["parse_time_s"])
    embed_time_s = float(stats["embed_time_s"])
    db_write_time_s = float(stats["db_write_time_s"])
    retrieve_time_s = float(stats["retrieve_time_s"])
    answer_time_s = float(stats["answer_time_s"])
    tokens_in = int(stats["tokens_in"])
    tokens_out = int(stats["tokens_out"])
    exact_match = int(stats["exact_match"])
    nonempty = int(stats["nonempty_response"])
    avg_parse = (parse_time_s / queries) if queries else 0.0
    avg_embed = (embed_time_s / queries) if queries else 0.0
    avg_db_write = (db_write_time_s / queries) if queries else 0.0
    avg_retrieve = (retrieve_time_s / queries) if queries else 0.0
    avg_answer = (answer_time_s / queries) if queries else 0.0
    avg_in = (tokens_in / queries) if queries else 0.0
    avg_out = (tokens_out / queries) if queries else 0.0
    exact_rate = (exact_match / queries * 100.0) if queries else 0.0
    nonempty_rate = (nonempty / queries * 100.0) if queries else 0.0
    print(f"{name}:")
    print(
        f"  queries={queries} parse_time_s_total={parse_time_s:.2f} "
        f"embed_time_s_total={embed_time_s:.2f} db_write_time_s_total={db_write_time_s:.2f} "
        f"retrieve_time_s_total={retrieve_time_s:.2f} answer_time_s_total={answer_time_s:.2f}"
    )
    print(
        f"  avg_parse_s={avg_parse:.2f} avg_embed_s={avg_embed:.2f} "
        f"avg_db_write_s={avg_db_write:.2f} avg_retrieve_s={avg_retrieve:.2f} avg_answer_s={avg_answer:.2f} "
        f"tokens_in_total={tokens_in} tokens_out_total={tokens_out}"
    )
    print(
        f"  avg_tokens_in={avg_in:.1f} avg_tokens_out={avg_out:.1f} "
        f"exact_match={exact_match} ({exact_rate:.1f}%) nonempty={nonempty} ({nonempty_rate:.1f}%)"
    )


def append_result_detailed(
    path: Path,
    query_num: int,
    source_html: str,
    approach: str,
    question: str,
    expected_answer: str,
    answer: str,
    raw_context: str,
    tokens_in: int | None,
    tokens_out: int | None,
    extraction_s: float,
    chunk_s: float,
    embed_s: float,
    db_write_s: float,
    retrieve_s: float,
    llm_s: float,
) -> None:
    total_s = extraction_s + chunk_s + embed_s + db_write_s + retrieve_s + llm_s
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "query": query_num,
        "source_html": source_html,
        "approach": approach,
        "question": question,
        "expected": expected_answer,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "extraction_s": extraction_s,
        "chunk_s": chunk_s,
        "embed_s": embed_s,
        "db_write_s": db_write_s,
        "retrieve_s": retrieve_s,
        "llm_s": llm_s,
        "total_s": total_s,
        "raw_context": raw_context,
        "answer": answer,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    query_nums = range(1, 501)
    #query_nums = [94]
    csv_path = Path("simple_qa_test_set.csv")
    data_root = Path("data")
    max_tokens = 1000
    run_id = int(time.time())
    embed_cuda_device = 1

    client = get_vllm_openai_client()
    model = get_vllm_model_name()
    print(f"Using model: {model}")
    print(f"Preloading embedding model on cuda:{embed_cuda_device} ...")
    t_preload_start = time.perf_counter()
    preload_local_embedding_model(modality="text", cuda_device=embed_cuda_device)
    t_preload_s = time.perf_counter() - t_preload_start
    print(f"Embedding model preload complete in {t_preload_s:.2f}s")
    print(f"Running queries: {list(query_nums)}")
    results_dir = Path("results")
    result_files = {
        "markitdown": results_dir / "markitdown.jsonl",
        "markitdown_rag": results_dir / "markitdown_rag.jsonl",
        "pyreadability": results_dir / "pyreadability.jsonl",
        "pyreadability_rag": results_dir / "pyreadability_rag.jsonl",
    }
    md_raw_stats = make_stats()
    md_rag_stats = make_stats()
    pr_raw_stats = make_stats()
    pr_rag_stats = make_stats()

    for query_num in query_nums:
        question, expected_answer = load_query(csv_path, query_num)
        print("\n" + "=" * 80)
        print(f"Query: {query_num}")
        print(f"Question: {question}")
        print(f"Expected answer: {expected_answer}")
        query_dir = resolve_query_dir(data_root, query_num)
        print(f"Query dir: {query_dir}")
        try:
            html_files = list_html_files(query_dir)
        except FileNotFoundError as exc:
            print(f"[skip] {exc}")
            continue
        print(f"HTML files: {len(html_files)}")

        for html_idx, html_file in enumerate(html_files, start=1):
            print(f"\n-- URL run {html_idx}/{len(html_files)}: {html_file.name}")

            print("Building context with markitdown ...", flush=True)
            t_parse_md_start = time.perf_counter()
            markitdown_context = build_context_from_file(html_file, "markitdown")
            md_parse_s = time.perf_counter() - t_parse_md_start
            print(f"markitdown context_chars={len(markitdown_context)} parse_s={md_parse_s:.2f}")

            print("Building context with pyreadability ...", flush=True)
            t_parse_pr_start = time.perf_counter()
            pyreadability_context = build_context_from_file(html_file, "pyreadability")
            pr_parse_s = time.perf_counter() - t_parse_pr_start
            print(f"pyreadability context_chars={len(pyreadability_context)} parse_s={pr_parse_s:.2f}")

            print("\nTest 1/4: markitdown extracted text", flush=True)
            md_text, md_time, md_in, md_out = run_llm(client, model, question, markitdown_context, max_tokens)
            print(f"[markitdown_raw] llm_time_s={md_time:.2f} tokens_in={md_in} tokens_out={md_out}")
            print(f"[markitdown_raw] response:\n{md_text}\n")
            append_result_detailed(
                path=result_files["markitdown"],
                query_num=query_num,
                source_html=html_file.name,
                approach="markitdown_raw",
                question=question,
                expected_answer=expected_answer,
                answer=md_text,
                raw_context=markitdown_context,
                tokens_in=md_in,
                tokens_out=md_out,
                extraction_s=md_parse_s,
                chunk_s=0.0,
                embed_s=0.0,
                db_write_s=0.0,
                retrieve_s=0.0,
                llm_s=md_time,
            )
            md_raw_stats["queries"] += 1
            md_raw_stats["parse_time_s"] += md_parse_s
            md_raw_stats["answer_time_s"] += md_time
            md_raw_stats["tokens_in"] += int(md_in or 0)
            md_raw_stats["tokens_out"] += int(md_out or 0)
            if md_text and md_text != "[no final content returned by model]":
                md_raw_stats["nonempty_response"] += 1
            if normalize_answer(md_text) == normalize_answer(expected_answer):
                md_raw_stats["exact_match"] += 1

            print("Test 2/4: markitdown chunk/embed/retrieve k=1", flush=True)
            md_table = f"eval_{run_id}_markitdown_q{query_num}_u{html_idx}"
            with tempfile.TemporaryDirectory(prefix=f"eval_md_q{query_num}_u{html_idx}_") as md_db_dir:
                md_embed_result = embed_chunks_to_lancedb(
                    text=markitdown_context,
                    table_name=md_table,
                    db_path=md_db_dir,
                    source_id=f"markitdown_q{query_num}_{html_file.name}",
                    num_tokens=4096,
                    batch_size=1,
                    cuda_device=embed_cuda_device,
                )
                md_chunk_s = float(md_embed_result.get("chunk_time_s", 0.0))
                md_embed_s = float(md_embed_result.get("embed_time_s", 0.0))
                md_db_write_s = float(md_embed_result.get("db_write_time_s", 0.0))
                t_md_retrieve_start = time.perf_counter()
                md_hits = retrieve(
                    query=question,
                    top_k=1,
                    table_name=md_table,
                    db_path=md_db_dir,
                    cuda_device=embed_cuda_device,
                )
                md_retrieve_s = time.perf_counter() - t_md_retrieve_start
            md_retrieved_context = str(md_hits[0].get("text", "")) if md_hits else "[no retrieved chunk]"
            md_rag_text, md_rag_time, md_rag_in, md_rag_out = run_llm(
                client, model, question, md_retrieved_context, max_tokens
            )
            print(
                f"[markitdown_rag] embed_s={md_embed_s:.2f} db_write_s={md_db_write_s:.2f} "
                f"retrieve_s={md_retrieve_s:.2f} llm_time_s={md_rag_time:.2f} "
                f"tokens_in={md_rag_in} tokens_out={md_rag_out}"
            )
            print(f"[markitdown_rag] response:\n{md_rag_text}\n")
            append_result_detailed(
                path=result_files["markitdown_rag"],
                query_num=query_num,
                source_html=html_file.name,
                approach="markitdown_rag",
                question=question,
                expected_answer=expected_answer,
                answer=md_rag_text,
                raw_context=markitdown_context,
                tokens_in=md_rag_in,
                tokens_out=md_rag_out,
                extraction_s=md_parse_s,
                chunk_s=md_chunk_s,
                embed_s=md_embed_s,
                db_write_s=md_db_write_s,
                retrieve_s=md_retrieve_s,
                llm_s=md_rag_time,
            )
            md_rag_stats["queries"] += 1
            md_rag_stats["parse_time_s"] += md_parse_s
            md_rag_stats["embed_time_s"] += md_embed_s
            md_rag_stats["db_write_time_s"] += md_db_write_s
            md_rag_stats["retrieve_time_s"] += md_retrieve_s
            md_rag_stats["answer_time_s"] += md_rag_time
            md_rag_stats["tokens_in"] += int(md_rag_in or 0)
            md_rag_stats["tokens_out"] += int(md_rag_out or 0)
            if md_rag_text and md_rag_text != "[no final content returned by model]":
                md_rag_stats["nonempty_response"] += 1
            if normalize_answer(md_rag_text) == normalize_answer(expected_answer):
                md_rag_stats["exact_match"] += 1

            print("Test 3/4: pyreadability extracted text", flush=True)
            pr_text, pr_time, pr_in, pr_out = run_llm(client, model, question, pyreadability_context, max_tokens)
            print(f"[pyreadability_raw] llm_time_s={pr_time:.2f} tokens_in={pr_in} tokens_out={pr_out}")
            print(f"[pyreadability_raw] response:\n{pr_text}")
            append_result_detailed(
                path=result_files["pyreadability"],
                query_num=query_num,
                source_html=html_file.name,
                approach="pyreadability_raw",
                question=question,
                expected_answer=expected_answer,
                answer=pr_text,
                raw_context=pyreadability_context,
                tokens_in=pr_in,
                tokens_out=pr_out,
                extraction_s=pr_parse_s,
                chunk_s=0.0,
                embed_s=0.0,
                db_write_s=0.0,
                retrieve_s=0.0,
                llm_s=pr_time,
            )
            pr_raw_stats["queries"] += 1
            pr_raw_stats["parse_time_s"] += pr_parse_s
            pr_raw_stats["answer_time_s"] += pr_time
            pr_raw_stats["tokens_in"] += int(pr_in or 0)
            pr_raw_stats["tokens_out"] += int(pr_out or 0)
            if pr_text and pr_text != "[no final content returned by model]":
                pr_raw_stats["nonempty_response"] += 1
            if normalize_answer(pr_text) == normalize_answer(expected_answer):
                pr_raw_stats["exact_match"] += 1

            print("Test 4/4: pyreadability chunk/embed/retrieve k=1", flush=True)
            pr_table = f"eval_{run_id}_pyreadability_q{query_num}_u{html_idx}"
            with tempfile.TemporaryDirectory(prefix=f"eval_pr_q{query_num}_u{html_idx}_") as pr_db_dir:
                pr_embed_result = embed_chunks_to_lancedb(
                    text=pyreadability_context,
                    table_name=pr_table,
                    db_path=pr_db_dir,
                    source_id=f"pyreadability_q{query_num}_{html_file.name}",
                    num_tokens=4096,
                    batch_size=1,
                    cuda_device=embed_cuda_device,
                )
                pr_chunk_s = float(pr_embed_result.get("chunk_time_s", 0.0))
                pr_embed_s = float(pr_embed_result.get("embed_time_s", 0.0))
                pr_db_write_s = float(pr_embed_result.get("db_write_time_s", 0.0))
                t_pr_retrieve_start = time.perf_counter()
                pr_hits = retrieve(
                    query=question,
                    top_k=1,
                    table_name=pr_table,
                    db_path=pr_db_dir,
                    cuda_device=embed_cuda_device,
                )
                pr_retrieve_s = time.perf_counter() - t_pr_retrieve_start
            pr_retrieved_context = str(pr_hits[0].get("text", "")) if pr_hits else "[no retrieved chunk]"
            pr_rag_text, pr_rag_time, pr_rag_in, pr_rag_out = run_llm(
                client, model, question, pr_retrieved_context, max_tokens
            )
            print(
                f"[pyreadability_rag] embed_s={pr_embed_s:.2f} db_write_s={pr_db_write_s:.2f} "
                f"retrieve_s={pr_retrieve_s:.2f} llm_time_s={pr_rag_time:.2f} "
                f"tokens_in={pr_rag_in} tokens_out={pr_rag_out}"
            )
            print(f"[pyreadability_rag] response:\n{pr_rag_text}")
            append_result_detailed(
                path=result_files["pyreadability_rag"],
                query_num=query_num,
                source_html=html_file.name,
                approach="pyreadability_rag",
                question=question,
                expected_answer=expected_answer,
                answer=pr_rag_text,
                raw_context=pyreadability_context,
                tokens_in=pr_rag_in,
                tokens_out=pr_rag_out,
                extraction_s=pr_parse_s,
                chunk_s=pr_chunk_s,
                embed_s=pr_embed_s,
                db_write_s=pr_db_write_s,
                retrieve_s=pr_retrieve_s,
                llm_s=pr_rag_time,
            )
            pr_rag_stats["queries"] += 1
            pr_rag_stats["parse_time_s"] += pr_parse_s
            pr_rag_stats["embed_time_s"] += pr_embed_s
            pr_rag_stats["db_write_time_s"] += pr_db_write_s
            pr_rag_stats["retrieve_time_s"] += pr_retrieve_s
            pr_rag_stats["answer_time_s"] += pr_rag_time
            pr_rag_stats["tokens_in"] += int(pr_rag_in or 0)
            pr_rag_stats["tokens_out"] += int(pr_rag_out or 0)
            if pr_rag_text and pr_rag_text != "[no final content returned by model]":
                pr_rag_stats["nonempty_response"] += 1
            if normalize_answer(pr_rag_text) == normalize_answer(expected_answer):
                pr_rag_stats["exact_match"] += 1

            print(
                "Running totals: "
                f"md_raw tokens_in={int(md_raw_stats['tokens_in'])} llm_s={float(md_raw_stats['answer_time_s']):.2f} | "
                f"md_rag tokens_in={int(md_rag_stats['tokens_in'])} llm_s={float(md_rag_stats['answer_time_s']):.2f} | "
                f"pr_raw tokens_in={int(pr_raw_stats['tokens_in'])} llm_s={float(pr_raw_stats['answer_time_s']):.2f} | "
                f"pr_rag tokens_in={int(pr_rag_stats['tokens_in'])} llm_s={float(pr_rag_stats['answer_time_s']):.2f}"
            )

    print("\n" + "=" * 80)
    print("Summary stats")
    print_summary("markitdown_raw", md_raw_stats)
    print_summary("markitdown_rag_k1", md_rag_stats)
    print_summary("pyreadability_raw", pr_raw_stats)
    print_summary("pyreadability_rag_k1", pr_rag_stats)


if __name__ == "__main__":
    main()
