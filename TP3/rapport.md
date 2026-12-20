# TP3 - Parameter-Efficient Fine-Tuning with LoRA (CSC 8614)

**Name:** Nassim EL HADDAD

**Environment:**
```text
python -m venv .venv
.venv\Scripts\activate
pip install -r TP3/requirements.txt
```

**Versions:**
- OS: Windows 10 (build 22631)
- Python: 3.11.9
- torch: 2.9.1+cpu
- tiktoken: 0.12.0
- pandas: 2.3.3
- tensorflow: 2.22.0
- tqdm: 4.67.1
- matplotlib: 3.10.8

**Seed:** `RANDOM_STATE = 42` (`torch.manual_seed(42)`). Dataset balancing and shuffle also use this seed.  
**Device:** CPU

---

## Exercise 1 - LoRALayer

```python
class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # A: in_dim -> rank, B: rank -> out_dim
        self.A = nn.Parameter(torch.empty(in_dim, rank))
        self.B = nn.Parameter(torch.empty(rank, out_dim))

        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        # scaled low-rank update: (alpha/r) * x A B
        return self.scaling * (x @ self.A @ self.B)
```

`A` maps `in_dim` to `rank`, and `B` maps `rank` to `out_dim`.  
I initialize `A` with `kaiming_uniform_` and `B` with zeros. At the beginning, the LoRA update is therefore 0, so the model stays the same as the original GPT-2. The forward pass also multiplies by `alpha / rank`.

---

## Exercise 2 - LinearWithLoRA

```python
class LinearWithLoRA(nn.Module):
    def __init__(self, linear_layer, rank, alpha):
        super().__init__()
        self.linear = linear_layer
        self.lora = LoRALayer(
            in_dim=linear_layer.in_features,
            out_dim=linear_layer.out_features,
            rank=rank,
            alpha=alpha,
        )

    def forward(self, x):
        return self.linear(x) + self.lora(x)
```

The wrapper keeps the original `Linear` layer and adds a `LoRALayer` with the same sizes. In `forward`, I add the two outputs.

The sanity check passed, which is expected because `B` starts at zeros:

![sanity check](img/ex2_sanity.png)

---

## Exercise 3 - Injecting LoRA into GPTModel

```python
def replace_linear_with_lora(model, rank, alpha):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            if name == "out_head":
                continue
            new_layer = LinearWithLoRA(module, rank, alpha)
            setattr(model, name, new_layer)
        else:
            replace_linear_with_lora(module, rank, alpha)
```

The function looks at the children of the model. If a child is an `nn.Linear`, I replace it by `LinearWithLoRA`, except `out_head` (the vocabulary projection). If the child is not a `Linear`, I call the function again on that submodule, so the replacement is recursive.

I used `rank=8` and `alpha=16`, as in the notebook.

---

## Exercise 4 - Freeze and count parameters

```python
def freeze_and_activate_lora(model):
    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        if isinstance(module, LinearWithLoRA):
            module.lora.A.requires_grad = True
            module.lora.B.requires_grad = True
```

I first freeze all parameters, then I unfreeze only `A` and `B` in the LoRA layers. The original GPT-2 weights stay frozen.

---

## Question 1 - Model structure before / after LoRA

Yes, the structure changes. Before LoRA, the first block uses normal `Linear` layers:

![original structure](img/q1_structure_before.png)

After LoRA, these layers become `LinearWithLoRA` (original `linear` + `lora`). The same change is applied to `W_query`, `W_key`, `W_value`, `out_proj` and the feed-forward layers:

![structure after LoRA](img/q1_structure_after.png)

---

## Question 2 - Trainable parameters after LoRA

After injecting LoRA, only **1,327,104** parameters are trainable, out of **164,364,288**. That is **0.81%** of the model. The rest stays frozen, so we do not fine-tune the full GPT-2.

![parameter count](img/q2_params.png)

The gradient check also shows that only LoRA parameters receive gradients (`144 = 12 blocks × 6 linear layers × 2 matrices`):

![gradient check](img/grad_check.png)

---

## Question 3 - After adding the classification head

![parameter count after classification head](img/q3_params.png)

Compared to Question 2:

1. Trainable parameters go from 1,327,104 to **1,328,642**. The difference is 1,538, which matches the new head (`768 × 2 + 2`). The LoRA weights stay trainable, and the new classification head is trainable too.
2. The total number of parameters goes down (about 164M to about 126M), because `out_head` was replaced from `768 → 50257` to `768 → 2`. The trainable fraction therefore goes from 0.81% to **1.06%**.

---

## Question 4 - Training loss and accuracy

In this TP the dataset is balanced before the split (1494 examples, 1195 train / 299 test):

![dataset split](img/dataset_balance.png)

I trained for 1 epoch, with `lr=5e-4`, on CPU:

![training output](img/q4_training.png)

The loss starts high (2.9491 at batch 0) and goes down quickly. It is not always decreasing (batch 120 goes back to 0.3190), but the overall trend is good. At the end, the average loss is 0.2007 and the train accuracy is **94.30%**.

This looks reasonable: spam / ham is a binary task, the dataset is balanced, and one epoch of LoRA fine-tuning is enough to learn it.

---

## Question 5 - Test accuracy vs train accuracy

![test accuracy](img/q5_test_acc.png)

Train accuracy was 94.30% and test accuracy is **96.32%**. The test score is a bit higher. This can happen because train accuracy is computed during training (`model.train()`, with dropout), while test accuracy is computed in `eval()` mode. The two values are close, so I do not see a clear overfitting problem.

The notebook says that more than 97% is possible with 1 epoch. My result is close to that.

---

## Question 6 - Inference on new texts

![classification examples](img/q6_classify.png)

The lunch message is classified correctly as ham.  
The cash prize sentence looks like spam, but the model predicts ham with high confidence. So it is a **false negative**.

Even with about 96% test accuracy, the model can still miss some short spam-like sentences, especially if they do not look like the SMS messages from the training set.
