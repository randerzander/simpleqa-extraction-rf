import torch
from transformers import AutoModel, AutoProcessor, AutoTokenizer

model_id = "nvidia/llama-nemotron-embed-vl-1b-v2"
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1) Load tokenizer explicitly (fast tokenizer backend)
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

# 2) Load model (FlashAttention2 enabled)
model = AutoModel.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    attn_implementation="flash_attention_2",
    device_map="auto",
).eval()

# 3) Build processor using the tokenizer you just loaded
processor = AutoProcessor.from_pretrained(
    model_id,
    trust_remote_code=True,
    tokenizer=tokenizer,
)

print("Model and processor loaded OK")

