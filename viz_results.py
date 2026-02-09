#!/usr/bin/env python3
import json
import math
from pathlib import Path
from statistics import mean

RESULT_FILES = {
    "markitdown": Path("results/markitdown.jsonl"),
    "markitdown_rag": Path("results/markitdown_rag.jsonl"),
    "pyreadability": Path("results/pyreadability.jsonl"),
    "pyreadability_rag": Path("results/pyreadability_rag.jsonl"),
}


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def normalize(s: str) -> str:
    return " ".join((s or "").strip().lower().split())


def safe_float(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def safe_int(x) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return 0


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "exact": 0,
            "exact_rate": 0.0,
            "nonempty": 0,
            "nonempty_rate": 0.0,
            "tokens_in_avg": 0.0,
            "tokens_out_avg": 0.0,
            "llm_s_avg": 0.0,
            "total_s_avg": 0.0,
            "extract_s_avg": 0.0,
            "chunk_s_avg": 0.0,
            "embed_s_avg": 0.0,
            "write_s_avg": 0.0,
            "retrieve_s_avg": 0.0,
        }

    exact = 0
    nonempty = 0
    tin: list[int] = []
    tout: list[int] = []
    llm: list[float] = []
    total: list[float] = []
    ex: list[float] = []
    ch: list[float] = []
    em: list[float] = []
    wr: list[float] = []
    ret: list[float] = []

    for r in rows:
        ans = normalize(str(r.get("answer", "")))
        exp = normalize(str(r.get("expected", "")))
        if ans and ans != "[no final content returned by model]":
            nonempty += 1
        if ans == exp and exp:
            exact += 1
        tin.append(safe_int(r.get("tokens_in")))
        tout.append(safe_int(r.get("tokens_out")))
        llm.append(safe_float(r.get("llm_s")))
        total.append(safe_float(r.get("total_s")))
        ex.append(safe_float(r.get("extraction_s")))
        ch.append(safe_float(r.get("chunk_s")))
        em.append(safe_float(r.get("embed_s")))
        wr.append(safe_float(r.get("db_write_s")))
        ret.append(safe_float(r.get("retrieve_s")))

    return {
        "n": n,
        "exact": exact,
        "exact_rate": 100.0 * exact / n,
        "nonempty": nonempty,
        "nonempty_rate": 100.0 * nonempty / n,
        "tokens_in_avg": mean(tin),
        "tokens_out_avg": mean(tout),
        "llm_s_avg": mean(llm),
        "total_s_avg": mean(total),
        "extract_s_avg": mean(ex),
        "chunk_s_avg": mean(ch),
        "embed_s_avg": mean(em),
        "write_s_avg": mean(wr),
        "retrieve_s_avg": mean(ret),
    }


def bar(value: float, max_value: float, width: int = 36, fill: str = "#") -> str:
    if max_value <= 0:
        n = 0
    else:
        n = int(round((value / max_value) * width))
    n = max(0, min(width, n))
    return fill * n + "." * (width - n)


def print_metric_chart(title: str, values: dict[str, float], unit: str, lower_better: bool = False) -> None:
    print(f"\n{title}")
    if not values:
        print("  (no data)")
        return
    vmax = max(values.values()) if values else 0.0
    sorted_items = sorted(values.items(), key=lambda kv: kv[1], reverse=True)
    for name, val in sorted_items:
        if lower_better and vmax > 0:
            shown = vmax - val
            b = bar(shown, vmax)
        else:
            b = bar(val, vmax)
        print(f"  {name:18} |{b}| {val:.2f}{unit}")


def print_table(summaries: dict[str, dict]) -> None:
    print("\nSummary")
    header = (
        f"{'approach':18} {'n':>5} {'exact%':>8} {'nonempty%':>10} "
        f"{'tok_in':>10} {'tok_out':>10} {'llm_s':>9} {'total_s':>9}"
    )
    print(header)
    print("-" * len(header))
    sorted_items = sorted(summaries.items(), key=lambda kv: kv[1]["exact_rate"], reverse=True)
    for name, s in sorted_items:
        print(
            f"{name:18} {s['n']:5d} {s['exact_rate']:8.1f} {s['nonempty_rate']:10.1f} "
            f"{s['tokens_in_avg']:10.1f} {s['tokens_out_avg']:10.1f} {s['llm_s_avg']:9.2f} {s['total_s_avg']:9.2f}"
        )


def main() -> None:
    data = {name: load_jsonl(path) for name, path in RESULT_FILES.items()}
    summaries = {name: summarize(rows) for name, rows in data.items() if rows}

    if not summaries:
        print("No result JSONL files found under results/.")
        return

    print_table(summaries)

    print_metric_chart(
        "Exact Match Rate (%)",
        {k: v["exact_rate"] for k, v in summaries.items()},
        unit="%",
        lower_better=False,
    )
    print_metric_chart(
        "Average LLM Time",
        {k: v["llm_s_avg"] for k, v in summaries.items()},
        unit="s",
        lower_better=True,
    )
    print_metric_chart(
        "Average Total Time",
        {k: v["total_s_avg"] for k, v in summaries.items()},
        unit="s",
        lower_better=True,
    )
    print_metric_chart(
        "Average Input Tokens",
        {k: v["tokens_in_avg"] for k, v in summaries.items()},
        unit="",
        lower_better=True,
    )

    # Timing breakdown chart per approach (stacked bar with legend).
    print("\nTiming Breakdown (avg seconds, stacked)")
    symbols = {
        "extract": "=",
        "chunk": "+",
        "embed": "*",
        "write": "~",
        "retrieve": "^",
        "llm": "#",
    }
    order = ["extract", "chunk", "embed", "write", "retrieve", "llm"]
    totals = {
        name: (
            safe_float(s["extract_s_avg"])
            + safe_float(s["chunk_s_avg"])
            + safe_float(s["embed_s_avg"])
            + safe_float(s["write_s_avg"])
            + safe_float(s["retrieve_s_avg"])
            + safe_float(s["llm_s_avg"])
        )
        for name, s in summaries.items()
    }
    max_total = max(totals.values()) if totals else 1.0
    width = 48

    sorted_items = sorted(summaries.items(), key=lambda kv: totals[kv[0]], reverse=True)
    for name, s in sorted_items:
        parts = {
            "extract": safe_float(s["extract_s_avg"]),
            "chunk": safe_float(s["chunk_s_avg"]),
            "embed": safe_float(s["embed_s_avg"]),
            "write": safe_float(s["write_s_avg"]),
            "retrieve": safe_float(s["retrieve_s_avg"]),
            "llm": safe_float(s["llm_s_avg"]),
        }
        total = totals[name]
        if total <= 0:
            bar_str = "." * width
        else:
            # Allocate segment widths proportional to part of approach total,
            # then scale total bar length against global max.
            target_len = max(1, int(round((total / max_total) * width)))
            raw_lens = {k: (parts[k] / total) * target_len for k in order}
            seg_lens = {k: int(math.floor(v)) for k, v in raw_lens.items()}
            remaining = target_len - sum(seg_lens.values())
            if remaining > 0:
                remainders = sorted(
                    ((k, raw_lens[k] - seg_lens[k]) for k in order),
                    key=lambda x: x[1],
                    reverse=True,
                )
                for i in range(remaining):
                    seg_lens[remainders[i % len(remainders)][0]] += 1
            bar_str = ""
            for key in order:
                bar_str += symbols[key] * seg_lens[key]
            bar_str = bar_str.ljust(width, ".")

        print(f"  {name:18} |{bar_str}| total={total:.2f}s")
        print(
            " " * 21
            + " ".join([f"{k}={parts[k]:.2f}" for k in order])
        )
    print(
        "  legend: "
        + " ".join([f"{symbols[k]}={k}" for k in order])
    )


if __name__ == "__main__":
    main()
