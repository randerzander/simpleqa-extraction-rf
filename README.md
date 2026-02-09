# SimpleQA Extraction RF

This repo benchmarks HTML-to-answer pipelines for SimpleQA-style queries across raw-context and retrieval-based variants.

## Approaches

The evaluation compares four approaches:

1. `markitdown`
- Parse HTML with `markitdown`, pass extracted text directly to the LLM.

2. `markitdown_rag`
- Parse with `markitdown`, chunk text, embed chunks, write to LanceDB, retrieve top-1 chunk, then query LLM with that retrieved chunk.

3. `pyreadability`
- Parse HTML with `pyreadability`, pass extracted text directly to the LLM.

4. `pyreadability_rag`
- Parse with `pyreadability`, chunk/embed/store/retrieve top-1 chunk, then query LLM with retrieved chunk.

Core comparison dimensions:
- Answer quality (`exact%`, `nonempty%`)
- Prompt cost (`tok_in`, `tok_out`)
- Latency (`llm_s`, `total_s`)
- Pipeline cost breakdown (`extract`, `chunk`, `embed`, `write`, `retrieve`)

## Setup

This repo has three primary scripts for the workflow.

1. `scrape_urls.py`
- Reads URL lists from `[simple_qa_test_set.csv](https://huggingface.co/datasets/basicv8vc/SimpleQA)` metadata.
- Downloads each URL.
- Saves HTML to `data/<query_num>/<url_num>_<sanitized_url>.html`.
- Tracks failures in `data/failures.txt` (JSONL).

Run:

```bash
python scrape_urls.py --resume
```

2. `eval.py`
- Loads questions from the CSV.
- For each query and each saved HTML file, runs 4 approaches:
- `markitdown`, `markitdown_rag`, `pyreadability`, `pyreadability_rag`.
- Appends per-run JSONL records to:
- `results/markitdown.jsonl`
- `results/markitdown_rag.jsonl`
- `results/pyreadability.jsonl`
- `results/pyreadability_rag.jsonl`
- Prints aggregate summary stats at the end.
- Long runs are expected; result files are appended continuously as queries finish.
- You can run `viz_results.py` while `eval.py` is still running to inspect interim metrics.

Run:

```bash
python eval.py
```

3. `viz_results.py`
- Reads the `results/*.jsonl` files.
- Prints ASCII comparison tables/charts for quality, token usage, timing, and stacked timing breakdowns.

Run:

```bash
python viz_results.py
```

## Embedder Setup (Ordered)

Use these commands in this exact order inside your virtual environment.

```bash
uv pip install "torch==2.10.0" --index-url https://download.pytorch.org/whl/cu130

uv pip install "torchvision==0.25.*" --index-url https://download.pytorch.org/whl/cu130

uv pip install "transformers==5.1.0"

# from https://flashattn.dev/
uv pip install "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.8.3%2Bcu130torch2.10-cp313-cp313-linux_x86_64.whl"
```

### Verify

Run this in Python to confirm the embedder loads with FlashAttention2:

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "nvidia/llama-nemotron-embed-vl-1b-v2",
    torch_dtype=torch.bfloat16,  # or torch.float16
    trust_remote_code=True,
    attn_implementation="flash_attention_2",
)

model.to("cuda")
model.eval()
print("Embedder ready on CUDA")
```

## Results

```text
Summary
approach               n   exact%  nonempty%     tok_in    tok_out     llm_s   total_s
--------------------------------------------------------------------------------------
pyreadability        205     50.7       94.6    14148.2      206.4      7.79      8.10
markitdown           205     50.2       93.7    25797.1      222.4      8.14      8.34
pyreadability_rag    204     49.0       95.1     2208.2      222.0      1.99      3.32
markitdown_rag       205     45.4       94.1     3613.8      235.0      2.30      3.91

Exact Match Rate (%)
  pyreadability      |####################################| 50.73%
  markitdown         |####################################| 50.24%
  pyreadability_rag  |###################################.| 49.02%
  markitdown_rag     |################################....| 45.37%

Average LLM Time
  markitdown         |....................................| 8.14s
  pyreadability      |##..................................| 7.79s
  markitdown_rag     |##########################..........| 2.30s
  pyreadability_rag  |###########################.........| 1.99s

Average Total Time
  markitdown         |....................................| 8.34s
  pyreadability      |#...................................| 8.10s
  markitdown_rag     |###################.................| 3.91s
  pyreadability_rag  |######################..............| 3.32s

Average Input Tokens
  markitdown         |....................................| 25797.05
  pyreadability      |################....................| 14148.23
  markitdown_rag     |###############################.....| 3613.78
  pyreadability_rag  |#################################...| 2208.21

Timing Breakdown (avg seconds, stacked)
  markitdown         |=###############################################| total=8.34s
                     extract=0.20 chunk=0.00 embed=0.00 write=0.00 retrieve=0.00 llm=8.14
  pyreadability      |==#############################################.| total=8.10s
                     extract=0.31 chunk=0.00 embed=0.00 write=0.00 retrieve=0.00 llm=7.79
  markitdown_rag     |=++******#############..........................| total=3.91s
                     extract=0.20 chunk=0.37 embed=0.99 write=0.01 retrieve=0.02 llm=2.30
  pyreadability_rag  |==++****###########.............................| total=3.32s
                     extract=0.31 chunk=0.26 embed=0.73 write=0.01 retrieve=0.02 llm=1.99
```
