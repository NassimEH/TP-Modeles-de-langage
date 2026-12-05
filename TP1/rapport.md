# TP1 - Language Models (CSC 8614)

**Name:** Nassim EL HADDAD

**Environment:**
```text
python -m venv .venv
.venv\Scripts\activate
pip install -r TP1/requirements.txt
```

**Versions:**
- OS: Windows 10 (build 22631)
- Python: 3.11.9
- transformers: 5.22.2
- torch: 2.15.0+cpu
- plotly: 6.8.0
- scikit-learn: 1.9.1

**Seed for generation:** 42 (`torch.manual_seed(42)` in `ex4_generation.py`)

---

## Exercise 1 - GPT-2 Tokenizer

### 1.1 Tokens of the sentence

Sentence: `"Artificial intelligence is metamorphosing the world!"`

```text
Tokens: ['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet', 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']
```

![Terminal screenshot](img/ex1_terminal.png)

### 1.2 The "Ġ" prefix

In GPT-2, `Ġ` represents a space before a word. It is not part of the original text. For example, `Ġintelligence` means `" intelligence"`. At the beginning of a sentence, a word like `Art` has no `Ġ` because there is no space before it. Punctuation like `!` is a separate token.

### 1.3 Token IDs

```text
Token IDs: [8001, 9542, 4430, 318, 1138, 37670, 2752, 262, 995, 0]
```

| Token (decoded) | ID | Note |
|---|---|---|
| Art | 8001 | start of "Artificial", no space |
| ificial | 9542 | continuation (subword) |
|  intelligence | 4430 | space + frequent word |
|  is | 318 | space + short word |
|  met | 1138 | start of "metamorphosing" |
| amorph | 37670 | internal fragment |
| osing | 2752 | end of the long word |
|  the | 262 | very frequent word |
|  world | 995 | space + word |
| ! | 0 | punctuation alone |

Tokens are the text pieces (words or subwords). Token IDs are the numbers the model actually uses. `tokenize()` splits text into tokens, `encode()` converts them into IDs, and `decode()` converts them back.

### 1.4 Observations on BPE splitting

1. Frequent words (`intelligence`, `is`, `the`, `world`) often stay as a single token (with the `Ġ` space attached).
2. Rare/long words (`metamorphosing`, `antidisestablishmentarianism`) are split into reusable subwords (`met` + `amorph` + `osing`).
3. Punctuation (`!`, `.`) is a separate token.
4. There is no isolated space token: the space is absorbed into the next token via `Ġ`.

This matches BPE: frequent byte/character pairs are merged first, so common fragments can rebuild rarer words.

### 1.5 Long word: antidisestablishmentarianism

```text
[..., 'Ġlike', 'Ġant', 'idis', 'establishment', 'arian', 'ism', '.']

Sub-tokens: ['ant', 'idis', 'establishment', 'arian', 'ism']
Number of sub-tokens: 5
```

The word is split into 5 sub-tokens because it is uncommon in GPT-2's training data, so it has no single ID. BPE rebuilds it from known pieces (`establishment`, `arian`, `ism`...), which avoids an unknown token while keeping a fixed vocabulary size.

---

## Exercise 2 - Positional encodings

### 2.1 Shape and config

```text
Shape position embeddings: torch.Size([1024, 768])
n_embd: 768
n_positions: 1024
```

- 1024 = number of possible positions (`n_positions`)
- 768 = embedding dimension (`n_embd`)

`n_positions` is GPT-2's maximum context length: it can only process 1024 tokens at a time (prompt + generated text included).

### 2.2 PCA positions 0-50

File: `positions_50.html`

![PCA 0-50](img/pca_50.png)

Nearby positions tend to have nearby points in the PCA plot. They roughly follow the order 0, 1, 2..., with a few small loops. The cloud is not random: there is a clear structure. PCA projects 768-D vectors to 2D for visualization (~85% variance explained here), so some information is lost, but the global pattern remains visible.

### 2.3 PCA positions 0-200

File: `positions_200.html`

![PCA 0-200](img/pca_200.png)

With positions 0-200, the structure is still visible, but points are denser and more spread out. Local patterns become a bit harder to read. Overall it still looks like a curve/spiral rather than a random cloud.

Hypothesis: positional embeddings organize positions smoothly (nearby positions -> similar vectors), which helps the model capture word order. On a wider range, variety increases so the 2D plot is less readable, but the continuum remains.

---

## Exercise 3 - Probabilities and perplexity

### 3.1 Conditional probabilities

Sentence: `"Artificial intelligence is fascinating."`

```text
t=1 'ificial'         p=1.920e-05
t=2 ' intelligence'   p=1.505e-01
t=3 ' is'             p=1.955e-01
t=4 ' fascinating'    p=6.504e-04
t=5 '.'               p=1.773e-01
```

Alignment t / t-1: at logits position `t-1`, the model predicts the next token (index `t`). Causal LM: `logits[t-1]` scores `token_t` given `tokens_0..t-1`. So we read `probs[0, t-1, tok_id]`.

### 3.2 Log-probability and perplexity

```text
total_logp:   -23.454879
avg_neg_logp: 4.690976
perplexity:   108.959444
```

Perplexity measures how surprised the model is by the sequence. Low PPL = predictable under the learned distribution; high PPL = unlikely transitions. Formula: `exp(average of -log p)`.

### 3.3 Scrambled sentence

| Sentence | total_logp | perplexity |
|---|---|---|
| Artificial intelligence is fascinating. | -23.45 | 108.96 |
| Artificial fascinating intelligence is. | -42.16 | 4595.91 |

The gap is huge. The second sentence breaks normal English order. Since GPT-2 learned English patterns from training data, `fascinating` after `Artificial` is very unlikely, so PPL explodes.

### 3.4 French sentence

```text
"L'intelligence artificielle est fascinante."
perplexity ~ 383.04
```

Higher than correct English (~109), but much lower than scrambled English (~4600). GPT-2 is mainly trained on English, so French tokens are less frequent / more fragmented (`artific` + `iel` + `le`), and the model is more surprised.

### 3.5 Top-10 after `"Artificial intelligence is"`

```text
' a'         1.204e-01
' the'       5.254e-02
' not'       4.324e-02
' an'        3.092e-02
' now'       2.062e-02
' one'       1.890e-02
' also'      1.880e-02
' already'   1.716e-02
' becoming'  1.606e-02
' just'      1.422e-02
```

Plausible next words: mostly determiners/adverbs. Tokens start with a space (`' a'`, etc.), consistent with GPT-2 BPE. No punctuation in the top-10 here.

---

## Exercise 4 - Generation

Main seed: **42** (for reproducibility, especially with sampling).

### 4.1 Greedy (`max_length=50`)

```text
The future of artificial intelligence is uncertain.

"We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer science at the University of California, Berkeley. "But we're not
```

Ran 3 times -> same result each time. Expected: greedy always picks `argmax`, so it is deterministic with a fixed config.

![Greedy screenshot](img/ex4_greedy.png)

### 4.2 Sampling (T=0.7, top-k=50, top-p=0.95)

```text
SEED 1
The future of artificial intelligence is up in the air, and the future of artificial intelligence is now about to change. For now, we're just waiting for the technology to be perfected so that we can take it to the next level.

SEED 5
The future of artificial intelligence is uncertain. Although it has the potential to revolutionize the way we think, it may not be for good.
Advertisement
So what happens when artificial intelligence goes too far, and we get a good deal of
```

Compared to greedy: more diversity across runs, sometimes less clean, possible repetitions.
- temperature: sharpens/flattens the distribution (low ~ greedy, high = more random)
- top-k: sample among the k best tokens
- top-p: keep the smallest set of tokens with probability mass >= p

### 4.3 Repetition penalty (seed=7)

Without penalty (1.0):
```text
... It's still a little bit early to tell whether or not this will be the case. But if the future of artificial intelligence is a long way
```

With penalty (2.0):
```text
The future of artificial intelligence is still a long way off, and AI will be used more than ever to solve many important problems.
```

Fewer repetitions with the penalty. Side effect if too high: wording can feel a bit forced (here it stays fine).

### 4.4 Extreme temperatures (seed=11)

**T=0.1:**
```text
The future of artificial intelligence is uncertain. But it's a good thing that we're not talking about it now.

The future of artificial intelligence is uncertain. But it's a good thing that we're not talking about it now.
```

**T=2.0:**
```text
The future of artificial intelligence is at stake when humans decide whether AI will ever arrive at high social hierarchies." It has so recently become clear AI research should focus on cognitive enhancement of people at key moments - the decision has caused fear from tech-sector
```

Low T ~ coherent but bland/repetitive. High T ~ more diverse but risk of nonsense.

### 4.5 Beam search (`num_beams=5`, max_length=50)

```text
The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of scientists and engineers.
```

Smooth/generic sentence, globally more probable via multi-path search, but low diversity and highly repetitive. Different from sampling (more varied) and greedy (another continuation, also deterministic).

### 4.6 Time vs number of beams

| num_beams | time (approx., CPU) |
|---|---|
| 5 | 2.46 s |
| 10 | 2.88 s |
| 20 | 4.75 s |

![Generation suite](img/ex4_suite.png)

Slower with more beams because several hypotheses are explored in parallel at each step: more paths to score/extend.
