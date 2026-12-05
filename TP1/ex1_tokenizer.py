from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

phrase = "Artificial intelligence is metamorphosing the world!"
tokens = tokenizer.tokenize(phrase)
print(tokens)

token_ids = tokenizer.encode(phrase)
print("Token IDs:", token_ids)

print("Détails par token:")
for tid in token_ids:
    txt = tokenizer.decode([tid])
    print(tid, repr(txt))

phrase2 = "GPT models use BPE tokenization to process unusual words like antidisestablishmentarianism."
tokens2 = tokenizer.tokenize(phrase2)
print(tokens2)

# sous-tokens du mot long
long_word = "antidisestablishmentarianism"
long_tokens = tokenizer.tokenize(long_word)
print("Sous-tokens:", long_tokens)
print("Nombre de sous-tokens:", len(long_tokens))
