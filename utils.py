#!/usr/bin/env python3
import csv
import os
import tempfile
import time
import uuid
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable


class HTMLParseError(RuntimeError):
    pass


_OPENAI_CLIENT: object | None = None
_OPENAI_CLIENT_CONFIG: tuple[str, str] | None = None
_APP_CONFIG: dict | None = None
_SP_PROCESSOR: object | None = None
_SP_MODEL_PATH: str | None = None
_EMBED_MODEL: object | None = None
_EMBED_MODEL_NAME: str | None = None
_EMBED_MODALITY: str | None = None
_EMBED_DEVICE: str | None = None


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []

    def handle_data(self, data: str) -> None:
        if data:
            self._chunks.append(data)

    def text(self) -> str:
        return " ".join(chunk.strip() for chunk in self._chunks if chunk.strip())


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _html_to_text_fallback(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return _normalize_whitespace(parser.text())


def _coerce_text(result: object) -> str:
    if isinstance(result, str):
        return _normalize_whitespace(result)

    for attr in ("text_content", "markdown", "text", "content"):
        value = getattr(result, attr, None)
        if isinstance(value, str) and value.strip():
            return _normalize_whitespace(value)

    if result is not None:
        text = str(result).strip()
        if text:
            return _normalize_whitespace(text)

    return ""


def _extract_chat_text(choice_message: object) -> str:
    content = getattr(choice_message, "content", None)
    if isinstance(content, str) and content.strip():
        return content

    reasoning = getattr(choice_message, "reasoning", None)
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning

    reasoning_content = getattr(choice_message, "reasoning_content", None)
    if isinstance(reasoning_content, str) and reasoning_content.strip():
        return reasoning_content

    return ""


def _load_config() -> dict:
    global _APP_CONFIG
    if _APP_CONFIG is not None:
        return _APP_CONFIG

    config_path = Path("config.yaml")
    if not config_path.exists():
        _APP_CONFIG = {}
        return _APP_CONFIG

    import yaml

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    _APP_CONFIG = data if isinstance(data, dict) else {}
    return _APP_CONFIG


def _default_base_url() -> str:
    env_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    if env_url:
        return env_url
    config = _load_config()
    return str(config.get("openai", {}).get("base_url", "http://localhost:8080/v1"))


def _default_api_key() -> str:
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    config = _load_config()
    return str(config.get("openai", {}).get("api_key", "EMPTY"))


def _default_model_name() -> str | None:
    env_model = os.environ.get("OPENAI_MODEL", "").strip()
    if env_model:
        return env_model
    config = _load_config()
    model = str(config.get("openai", {}).get("model", "")).strip()
    return model or None


def _default_embedding_model() -> str | None:
    env_model = os.environ.get("OPENAI_EMBEDDING_MODEL", "").strip()
    if env_model:
        return env_model
    config = _load_config()
    model = str(config.get("openai", {}).get("embedding_model", "")).strip()
    if model:
        return model
    return "nvidia/llama-nemotron-embed-vl-1b-v2"


def _default_embedding_modality() -> str:
    config = _load_config()
    modality = str(config.get("openai", {}).get("embedding_modality", "text")).strip().lower()
    if modality not in ("text", "image", "image_text"):
        return "text"
    return modality


def _default_embedding_cuda_device() -> int:
    env_val = os.environ.get("EMBEDDING_CUDA_DEVICE", "").strip()
    if env_val:
        try:
            return int(env_val)
        except ValueError:
            pass
    config = _load_config()
    val = config.get("openai", {}).get("embedding_cuda_device", 1)
    try:
        return int(val)
    except (TypeError, ValueError):
        return 1


def _get_local_embedding_model(
    model_name: str | None = None, modality: str | None = None, cuda_device: int | None = None
) -> object:
    global _EMBED_MODEL, _EMBED_MODEL_NAME, _EMBED_MODALITY, _EMBED_DEVICE
    resolved_model = model_name or _default_embedding_model()
    if not resolved_model:
        raise ValueError("Embedding model not set")

    resolved_modality = (modality or _default_embedding_modality()).lower()
    if resolved_modality not in ("text", "image", "image_text"):
        raise ValueError("embedding modality must be one of: text, image, image_text")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    target_device = "cpu"
    if device == "cuda":
        idx = _default_embedding_cuda_device() if cuda_device is None else int(cuda_device)
        target_device = f"cuda:{idx}"

    if (
        _EMBED_MODEL is not None
        and _EMBED_MODEL_NAME == resolved_model
        and _EMBED_MODALITY == resolved_modality
        and _EMBED_DEVICE == target_device
    ):
        return _EMBED_MODEL

    from transformers import AutoModel

    kwargs: dict[str, object] = {"trust_remote_code": True}
    if device == "cuda":
        kwargs["torch_dtype"] = torch.bfloat16
        kwargs["attn_implementation"] = "flash_attention_2"
        kwargs["device_map"] = {"": target_device}
    else:
        kwargs["torch_dtype"] = torch.float32
        kwargs["attn_implementation"] = "eager"

    model = AutoModel.from_pretrained(resolved_model, **kwargs)
    if device != "cuda":
        model = model.to(target_device)
    model = model.eval()

    p_max_length = 8192
    if resolved_modality == "image":
        p_max_length = 2048
    elif resolved_modality == "image_text":
        p_max_length = 10240
    model.processor.p_max_length = p_max_length
    model.processor.max_input_tiles = 6
    model.processor.use_thumbnail = True

    _EMBED_MODEL = model
    _EMBED_MODEL_NAME = resolved_model
    _EMBED_MODALITY = resolved_modality
    _EMBED_DEVICE = target_device
    return model


def preload_local_embedding_model(
    embedding_model: str | None = None, modality: str = "text", cuda_device: int | None = None
) -> None:
    _get_local_embedding_model(model_name=embedding_model, modality=modality, cuda_device=cuda_device)


def _tensor_to_rows_and_normalize(x: object) -> list[list[float]]:
    import torch

    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    x = x.to(dtype=torch.float32)
    x = x / (x.norm(p=2, dim=-1, keepdim=True) + 1e-12)
    return x.cpu().tolist()


def _encode_documents_text(model: object, texts: list[str]) -> list[list[float]]:
    import torch

    with torch.inference_mode():
        return _tensor_to_rows_and_normalize(model.encode_documents(texts=texts))


def _encode_query_text(model: object, query: str) -> list[float]:
    import torch

    with torch.inference_mode():
        return _tensor_to_rows_and_normalize(model.encode_queries([query]))[0]


def _get_sentencepiece_processor() -> object:
    global _SP_PROCESSOR, _SP_MODEL_PATH
    model_path = os.environ.get("SENTENCEPIECE_MODEL", "").strip()
    if not model_path:
        raise ValueError("SENTENCEPIECE_MODEL is not set")
    if not Path(model_path).exists():
        raise FileNotFoundError(f"SENTENCEPIECE_MODEL not found: {model_path}")

    if _SP_PROCESSOR is not None and _SP_MODEL_PATH == model_path:
        return _SP_PROCESSOR

    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=model_path)
    _SP_PROCESSOR = sp
    _SP_MODEL_PATH = model_path
    return sp


def _chunk_with_hf_tokenizer_streaming(text: str, tokenizer: object, num_tokens: int) -> list[str]:
    # Streaming-style token chunking via overflowing windows avoids whole-doc tokenization.
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=num_tokens,
        return_overflowing_tokens=True,
        return_attention_mask=False,
    )

    input_ids = encoded.get("input_ids")
    if input_ids is None:
        return []

    if input_ids and isinstance(input_ids[0], int):
        input_windows = [input_ids]
    else:
        input_windows = input_ids

    chunks: list[str] = []
    for ids in input_windows:
        chunk_text = tokenizer.decode(ids, skip_special_tokens=True)
        if chunk_text:
            chunks.append(chunk_text)
    return chunks


def chunk(text: str, num_tokens: int = 2048) -> list[str]:
    if num_tokens <= 0:
        raise ValueError("num_tokens must be > 0")
    if not text:
        return []

    try:
        sp = _get_sentencepiece_processor()
        token_ids = sp.encode(text, out_type=int)
        if not token_ids:
            return []

        chunks: list[str] = []
        for i in range(0, len(token_ids), num_tokens):
            piece_ids = token_ids[i : i + num_tokens]
            chunk_text = sp.decode(piece_ids)
            if chunk_text:
                chunks.append(chunk_text)
        return chunks
    except (ValueError, FileNotFoundError):
        # Fallback: use embedding tokenizer if sentencepiece model is not configured.
        try:
            model = _get_local_embedding_model(modality="text")
            tokenizer = getattr(getattr(model, "processor", None), "tokenizer", None)
            if tokenizer is not None:
                chunks = _chunk_with_hf_tokenizer_streaming(text, tokenizer, num_tokens)
                if chunks:
                    return chunks
        except Exception:
            pass

    # Final fallback: approximate by word count.
    words = text.split()
    if not words:
        return []
    chunks = []
    for i in range(0, len(words), num_tokens):
        chunks.append(" ".join(words[i : i + num_tokens]))
    return chunks


def parse_html_with_markitdown(html: str) -> str:
    from markitdown import MarkItDown

    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as tmp:
            tmp.write(html)
            temp_path = tmp.name

        converter = MarkItDown()
        result = converter.convert(temp_path)
        text = _coerce_text(result)
        if not text:
            raise HTMLParseError("markitdown returned empty text")
        return text
    except Exception as exc:
        if isinstance(exc, HTMLParseError):
            raise
        raise HTMLParseError(f"markitdown parse failed: {exc}") from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def parse_html_with_pyreadability(html: str) -> str:
    import pyreadability

    try:
        if hasattr(pyreadability, "Readability"):
            readability_cls = getattr(pyreadability, "Readability")
            try:
                doc = readability_cls(html)
            except TypeError:
                doc = readability_cls(content=html)

            # Prefer explicit extraction methods/properties from the readability object.
            for method_name in ("text", "summary", "article", "content", "html"):
                attr = getattr(doc, method_name, None)
                if callable(attr):
                    candidate = attr()
                else:
                    candidate = attr

                if candidate is None:
                    continue

                if isinstance(candidate, str):
                    candidate_text = candidate.strip()
                    if not candidate_text:
                        continue
                    if "<" in candidate_text:
                        parsed = _html_to_text_fallback(candidate_text)
                        if parsed:
                            return parsed
                        continue
                    return _normalize_whitespace(candidate_text)

            # pyreadability (randerzander) exposes doc.parse() -> dict
            parse_fn = getattr(doc, "parse", None)
            if callable(parse_fn):
                parsed_obj = parse_fn()
                if isinstance(parsed_obj, dict):
                    for key in ("text", "content", "article", "summary", "excerpt"):
                        value = parsed_obj.get(key)
                        if not isinstance(value, str):
                            continue
                        value = value.strip()
                        if not value:
                            continue
                        if "<" in value:
                            text = _html_to_text_fallback(value)
                            if text:
                                return text
                            continue
                        return _normalize_whitespace(value)

        for fn_name in ("parse", "extract", "extract_text"):
            fn = getattr(pyreadability, fn_name, None)
            if callable(fn):
                out = fn(html)
                if isinstance(out, dict):
                    for key in ("text", "content", "article", "summary", "excerpt"):
                        value = out.get(key)
                        if isinstance(value, str) and value.strip():
                            if "<" in value:
                                text = _html_to_text_fallback(value)
                                if text:
                                    return text
                            else:
                                return _normalize_whitespace(value)
                else:
                    text = _coerce_text(out)
                    if text:
                        return text
    except Exception as exc:
        raise HTMLParseError(f"pyreadability parse failed: {exc}") from exc

    raise HTMLParseError("pyreadability returned empty text")


def parse_html_to_text(html: str, parsers: Iterable[str] = ("markitdown", "pyreadability")) -> str:
    parser_order = [p.strip().lower() for p in parsers]
    errors: list[str] = []

    for parser_name in parser_order:
        try:
            if parser_name == "markitdown":
                return parse_html_with_markitdown(html)
            if parser_name == "pyreadability":
                return parse_html_with_pyreadability(html)
            errors.append(f"unknown parser: {parser_name}")
        except HTMLParseError as exc:
            errors.append(f"{parser_name}: {exc}")

    return f"[warning] all parsers failed: {'; '.join(errors)}"


def parse_html_file_to_text(path: str | Path, parsers: Iterable[str] = ("markitdown", "pyreadability")) -> str:
    html = Path(path).read_text(encoding="utf-8", errors="ignore")
    return parse_html_to_text(html, parsers=parsers)


def get_vllm_openai_client(
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_s: float | None = None,
) -> object:
    global _OPENAI_CLIENT, _OPENAI_CLIENT_CONFIG
    resolved_base_url = base_url or _default_base_url()
    resolved_api_key = api_key or _default_api_key()
    config = (resolved_base_url, resolved_api_key, str(timeout_s))
    if _OPENAI_CLIENT is None or _OPENAI_CLIENT_CONFIG != config:
        from openai import OpenAI

        if timeout_s is None:
            _OPENAI_CLIENT = OpenAI(base_url=resolved_base_url, api_key=resolved_api_key)
        else:
            _OPENAI_CLIENT = OpenAI(base_url=resolved_base_url, api_key=resolved_api_key, timeout=timeout_s)
        _OPENAI_CLIENT_CONFIG = config
    return _OPENAI_CLIENT


def get_vllm_model_name(
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_s: float | None = None,
) -> str:
    configured_model = _default_model_name()
    if configured_model:
        return configured_model
    client = get_vllm_openai_client(base_url=base_url, api_key=api_key, timeout_s=timeout_s)
    models = client.models.list()
    if not models.data:
        raise RuntimeError("No models returned by vLLM endpoint")
    return models.data[0].id


def send_prompt_with_vllm(
    prompt: str,
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_s: float | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> str:
    client = get_vllm_openai_client(base_url=base_url, api_key=api_key, timeout_s=timeout_s)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return _extract_chat_text(response.choices[0].message)


def run_query(
    query_num: int,
    context: str,
    model: str,
    csv_path: str | Path = "simple_qa_test_set.csv",
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_s: float | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> str:
    if query_num < 1:
        raise ValueError("query_num must be >= 1")

    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV not found: {csv_file}")

    row: dict[str, str] | None = None
    with csv_file.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, candidate in enumerate(reader, start=1):
            if idx == query_num:
                row = candidate
                break

    if row is None:
        raise ValueError(f"query_num {query_num} not found in {csv_file}")

    question = (row.get("problem") or "").strip()
    if not question:
        raise ValueError(f"query_num {query_num} has empty 'problem' field")

    user_prompt = (
        "Use the provided context to answer the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        "Answer:"
    )

    client = get_vllm_openai_client(base_url=base_url, api_key=api_key, timeout_s=timeout_s)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": user_prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return _extract_chat_text(response.choices[0].message)


def embed_chunks_to_lancedb(
    text: str,
    table_name: str = "chunks",
    db_path: str = "data/lancedb",
    source_id: str = "unknown",
    num_tokens: int = 2048,
    embedding_model: str | None = None,
    batch_size: int = 32,
    verbose: bool = False,
    progress_every: int = 100,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    cuda_device: int | None = None,
) -> dict[str, int | str]:
    import lancedb

    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    model = embedding_model or _default_embedding_model()
    if not model:
        raise ValueError("Embedding model not set. Use OPENAI_EMBEDDING_MODEL or config.yaml openai.embedding_model")

    t_chunk_start = time.perf_counter()
    chunks = chunk(text, num_tokens=num_tokens)
    chunk_time_s = time.perf_counter() - t_chunk_start
    if not chunks:
        return {
            "table_name": table_name,
            "db_path": db_path,
            "chunks_written": 0,
            "chunk_time_s": chunk_time_s,
            "embed_time_s": 0.0,
            "db_write_time_s": 0.0,
        }
    if verbose:
        print(
            f"[embed_chunks_to_lancedb] table={table_name} chunks={len(chunks)} "
            f"num_tokens={num_tokens} batch_size={batch_size}"
        )

    model = _get_local_embedding_model(model_name=embedding_model, modality="text", cuda_device=cuda_device)

    rows: list[dict[str, object]] = []
    t_embed_start = time.perf_counter()
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        embeddings = _encode_documents_text(model, batch)
        for j, embedding in enumerate(embeddings):
            chunk_idx = i + j
            rows.append(
                {
                    "id": str(uuid.uuid4()),
                    "source_id": source_id,
                    "chunk_index": chunk_idx,
                    "text": batch[j],
                    "vector": embedding,
                }
            )
        if verbose:
            processed = min(i + batch_size, len(chunks))
            if processed % progress_every == 0 or processed == len(chunks):
                elapsed = time.perf_counter() - t_embed_start
                rate = processed / elapsed if elapsed > 0 else 0.0
                print(
                    f"[embed_chunks_to_lancedb] progress {processed}/{len(chunks)} "
                    f"elapsed_s={elapsed:.2f} chunks_per_s={rate:.2f}"
                )
    embed_time_s = time.perf_counter() - t_embed_start

    t_write_start = time.perf_counter()
    db = lancedb.connect(db_path)
    if table_name in db.table_names():
        table = db.open_table(table_name)
        table.add(rows)
    else:
        table = db.create_table(table_name, data=rows)
    db_write_time_s = time.perf_counter() - t_write_start

    return {
        "table_name": table_name,
        "db_path": db_path,
        "chunks_written": len(rows),
        "chunk_time_s": chunk_time_s,
        "embed_time_s": embed_time_s,
        "db_write_time_s": db_write_time_s,
    }


def retrieve(
    query: str,
    top_k: int = 10,
    table_name: str = "chunks",
    db_path: str = "data/lancedb",
    embedding_model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    cuda_device: int | None = None,
) -> list[dict[str, object]]:
    import lancedb

    if top_k <= 0:
        raise ValueError("top_k must be > 0")

    model = _get_local_embedding_model(model_name=embedding_model, modality="text", cuda_device=cuda_device)
    query_emb = _encode_query_text(model, query)

    db = lancedb.connect(db_path)
    if table_name not in db.table_names():
        raise FileNotFoundError(f"LanceDB table not found: {table_name} in {db_path}")

    table = db.open_table(table_name)
    results = table.search(query_emb).limit(top_k).to_list()
    return [dict(r) for r in results]
