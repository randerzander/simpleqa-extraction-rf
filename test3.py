import torch
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "nvidia/llama-nemotron-embed-vl-1b-v2",
    torch_dtype=torch.bfloat16,      # or torch.float16
    trust_remote_code=True,
    attn_implementation="flash_attention_2",
)

model.to("cuda")
model.eval()

