from transformers import AutoModel

model = AutoModel.from_pretrained(
    "nvidia/llama-nemotron-embed-vl-1b-v2",
    #dtype="bfloat16",
    trust_remote_code=True,
    attn_implementation="flash_attention_2",
)

