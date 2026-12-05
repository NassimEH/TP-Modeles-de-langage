# TP2 - Fine-tuning GPT-2 for spam detection (CSC 8614)

**Name:** Nassim EL HADDAD

**Environment:**
```text
python -m venv .venv
.venv\Scripts\activate
pip install -r TP2/requirements.txt
```

**Versions:**
- OS: Windows 10 (build 22631)
- Python: 3.11.9
- torch: 2.15.0+cpu
- tiktoken: 0.12.0
- pandas: 2.3.3
- tensorflow: 2.22.0
- tqdm: 4.67.1

**Seed:** `torch.manual_seed(42)` in the notebook; dataset shuffle uses `random_state=123`.  
**Device:** CPU

---

## Q2 — Type and structure of `settings`

`settings` is a Python **dictionary**. It comes from OpenAI's `hparams.json` and contains the GPT-2 small hyperparameters:

```text
{'n_vocab': 50257, 'n_ctx': 1024, 'n_embd': 768, 'n_head': 12, 'n_layer': 12}
```

- `n_vocab`: vocabulary size  
- `n_ctx`: maximum context length  
- `n_embd`: embedding dimension  
- `n_head`: number of attention heads  
- `n_layer`: number of Transformer blocks  

![settings output](img/q2_settings.png)

---

## Q3 — Type and structure of `params`

`params` is also a **dictionary**. It stores the pretrained weight tensors loaded from the TensorFlow checkpoint. Its top-level keys are:

```text
['blocks', 'b', 'g', 'wpe', 'wte']
```

- `wte` / `wpe`: token and position embeddings  
- `g` / `b`: final LayerNorm scale and bias  
- `blocks`: a list of **12** layer dicts (one per Transformer block)  

Each block contains the keys `attn`, `ln_1`, `ln_2`, and `mlp`.

![params output](img/q3_params.png)

---

## Q4 — Mapping `settings` to `model_config`

In `gpt_utils.py`, `GPTModel.__init__` expects a config dict with keys such as `vocab_size`, `emb_dim`, `context_length`, `n_layers`, `n_heads`, `drop_rate`, and `qkv_bias`.

The OpenAI `settings` dict uses different names (`n_vocab`, `n_ctx`, …), so it is **not** directly usable. I mapped the keys as follows:

```python
model_config = {
    "vocab_size": settings["n_vocab"],
    "context_length": settings["n_ctx"],
    "emb_dim": settings["n_embd"],
    "n_heads": settings["n_head"],
    "n_layers": settings["n_layer"],
    "drop_rate": 0.1,
    "qkv_bias": True,
}
```

After this mapping, the model can be created with `GPTModel(model_config)` and the OpenAI weights can be loaded.

---

## Q5.1 — Why shuffle with `df.sample(frac=1, random_state=123)`?

Before the 80/20 train/test split, the dataframe is shuffled. Without shuffling, spam and ham messages could stay grouped in the original order, so one split would get almost only one class.  

`random_state=123` makes this shuffle **reproducible**.

## Q5.2 — Class distribution

On the training set (2000 samples after subsampling):

```text
ham   1726   (~86.3%)
spam   274   (~13.7%)
```

The dataset is clearly **unbalanced**. A model could predict “ham” most of the time and still get a high global accuracy while missing a lot of spam. That is why the notebook uses **class weights** (about 6.3 on the spam class) during training.

![class distribution](img/q5_classes.png)

---

## Q6 — DataLoaders

I created the loaders with:

```python
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
```

Checked shapes:

```text
Input batch shape:  torch.Size([16, 120])
Target batch shape: torch.Size([16])
```

![batch shapes](img/q6_shapes.png)

## Q7 — Number of batches

Because of CPU runtime, I used a **subsampled training set of 2000** messages (as suggested in the notebook).

With `batch_size=16`:

```text
Train size: 2000
Number of batches: 125
```

![number of batches](img/q7_batches.png)

---

## Q8 — Replacing the output head

**8.1** For spam detection we need `num_classes = 2` (spam vs ham).

**8.2** Original vs new head:

```text
Original: Linear(in_features=768, out_features=50257, bias=False)
New:      Linear(in_features=768, out_features=2, bias=True)
```

GPT-2 was trained for next-token prediction over the full vocabulary (~50k). For classification we replace that head by a small linear layer with 2 outputs.

**8.3** Freezing the internal layers (`requires_grad=False`) keeps the pretrained Transformer features. We only train the new head (and the last LayerNorm). This is faster, uses less memory, and reduces overfitting on a relatively small spam dataset.

![output heads](img/q8_heads.png)

---

## Q9 / Q10 — Training loop and results

The training loop was completed with:

1. `optimizer.zero_grad()`  
2. `loss = F.cross_entropy(..., weight=class_weights)`  
3. `loss.backward()`  
4. `optimizer.step()`  
5. `calc_accuracy(...)` on train and test after each epoch  

Observed results (3 epochs, CPU, 2000 training samples):

| Epoch | Train Acc (Spam) | Test Acc (Spam) |
|------:|------------------|-----------------|
| 1 | 73.90% (76.28%) | 73.90% (74.00%) |
| 2 | 89.70% (73.36%) | 90.76% (71.33%) |
| 3 | 91.90% (84.67%) | **93.27% (81.33%)** |

During training, the batch loss tends to decrease, and both global accuracy and spam accuracy improve across epochs. So yes, the model is learning. The class weights help the model pay more attention to the minority spam class, even if spam accuracy remains a bit below global accuracy.

![training output 1](img/q10_training_1.png)

![training output 2](img/q10_training_2.png)

---

## Q12 — Custom text classification

```text
Text 1 (spam-like): Congratulations! You won a FREE iPhone...
-> NOT SPAM

Text 2 (normal): Hey, are we still meeting at the library...
-> NOT SPAM
```

Text 2 is correct (a normal message should be NOT SPAM).  
Text 1 is a **false negative**: it looks like spam, but the model predicts NOT SPAM.

This is consistent with the test spam accuracy (~81.3% at epoch 3). The model works well overall, but it still misses some spam messages, especially ones that do not look like the SMS style of the training set.

![classification output](img/q12_classify.png)
