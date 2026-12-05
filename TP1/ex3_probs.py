import math

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")


def analyze(phrase):
    inputs = tokenizer(phrase, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    input_ids = inputs["input_ids"][0]

    print("\nPhrase:", phrase)
    total_logp = 0.0
    n = 0
    for t in range(1, len(input_ids)):
        tok_id = input_ids[t].item()
        p = probs[0, t - 1, tok_id].item()
        lp = log_probs[0, t - 1, tok_id].item()
        tok_txt = tokenizer.decode([tok_id])
        print(t, repr(tok_txt), f"{p:.3e}")
        total_logp += lp
        n += 1

    avg_neg_logp = -total_logp / n
    ppl = math.exp(avg_neg_logp)
    print("total_logp:", total_logp)
    print("avg_neg_logp:", avg_neg_logp)
    print("perplexity:", ppl)
    return ppl


analyze("Artificial intelligence is fascinating.")
analyze("Artificial fascinating intelligence is.")
analyze("L'intelligence artificielle est fascinante.")

prefix = "Artificial intelligence is"
inp = tokenizer(prefix, return_tensors="pt")
with torch.no_grad():
    out = model(**inp)
    logits2 = out.logits

last_logits = logits2[0, -1, :]
last_probs = torch.softmax(last_logits, dim=-1)
vals, idx = torch.topk(last_probs, k=10)
print("\nTop-10 after:", prefix)
for p, tid in zip(vals.tolist(), idx.tolist()):
    print(repr(tokenizer.decode([tid])), f"{p:.3e}")
