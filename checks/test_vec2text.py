import re

import torch
from transformers import AutoModel, AutoTokenizer

from vec2text_minimal.vec2text import (
    invert_embeddings,
    invert_strings,  # noqa: F401
    load_corrector,
)
from vec2text_minimal.vec2text.models import (
    CorrectorEncoderModel,
    InversionModel,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

encoder = AutoModel.from_pretrained("sentence-transformers/gtr-t5-base").encoder.to(
    device
)

tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/gtr-t5-base")
inversion_model = InversionModel.from_pretrained("jxm/gtr__nq__32").to(device)
corrector_model = CorrectorEncoderModel.from_pretrained("jxm/gtr__nq__32__correct").to(
    device
)

corrector = load_corrector(inversion_model, corrector_model)

# res = invert_strings(
#     [
#         "Jack Morris is a PhD student at Cornell Tech in New York City",
#         "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity",
#     ],
#     corrector=corrector,
# )

# print(res)

# prompt = "Captial of France is"
prompt = """While he is best known for his streaming career, Lengyel initially gained recognition as a professional Overwatch player. His esports career began in 2016, during which he also started streaming regularly. He joined Dallas Fuel, a team competing in the inaugural season of the Overwatch League, in late 2017. However, his time with Dallas Fuel was marred by controversy, resulting in repeated suspensions and ultimately his release from the team midway through the season. Lengyel represented Team Canada in the Overwatch World Cup from 2017 to 2019."""
prompts = [s.strip() for s in re.split(r"[,.]", prompt) if s.strip()]

toks = tokenizer(
    prompts,
    padding=True,  # ← pad shorter sequences to the longest in the batch
    truncation=True,  # ← optional: cap at a max length
    max_length=512,  # ← only needed if some fragments might exceed model limit
    return_tensors="pt",
).to(device)
# print(toks)

with torch.no_grad():
    hidden = encoder(**toks).last_hidden_state  # [batch, seq, 768]

attn = toks["attention_mask"].unsqueeze(-1)  # [batch, seq, 1]
embeddings = (hidden * attn).sum(dim=1) / attn.sum(dim=1)  # [batch, 768]

for i, emb in enumerate(embeddings):
    recon = invert_embeddings(emb.unsqueeze(0), corrector=corrector, num_steps=20)
    print(prompts[i])
    print(recon[0].strip())

# cosin_sim = torch.utils.
