import time

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED = 42
torch.manual_seed(SEED)

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt")
max_length = 50

# Greedy (3 fois pour vérifier)
print("=== GREEDY ===")
for i in range(3):
    torch.manual_seed(SEED)
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    print()


def generate_once(seed, temperature=0.7, top_k=50, top_p=0.95, repetition_penalty=1.0):
    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_length=max_length,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)


print("=== SAMPLING ===")
for s in [1, 2, 3, 4, 5]:
    print("SEED", s)
    print(generate_once(s))
    print("-" * 40)

print("=== REPETITION PENALTY ===")
print("sans:", generate_once(7, repetition_penalty=1.0))
print("avec:", generate_once(7, repetition_penalty=2.0))

print("=== TEMPERATURES ===")
print("T=0.1:", generate_once(11, temperature=0.1))
print("T=2.0:", generate_once(11, temperature=2.0))

print("=== BEAM SEARCH ===")
for n_beams in [5, 10, 20]:
    torch.manual_seed(SEED)
    t0 = time.perf_counter()
    out_beam = model.generate(
        **inputs,
        max_length=max_length,
        num_beams=n_beams,
        early_stopping=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    dt = time.perf_counter() - t0
    print(f"num_beams={n_beams} time={dt:.3f}s")
    print(tokenizer.decode(out_beam[0], skip_special_tokens=True))
    print("-" * 40)
