# Post-Training Study Notes: CS336 vs. CMU 11-768 A3 vs. SmolOCR

*Written December 30, 2026. Checked against the three repositories and expanded on December 31, 2026.*

These notes teach post-training through three of my projects. Each one starts from a pretrained model and changes what it does, but each changes it in a different way. Every number and file path below comes from the project repositories. Where a sentence is our own reading rather than something a repo measured, it says so. As in the projects themselves, "I" is for my own decisions and learning, and "we" is for work shared with the AI agents, who wrote most of the code.

1. **[Stanford CS336 Llama Adaptation](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation)**
   - **Track 2 ([SST-5](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/docs/SST5-Plan.md)):** adapting a pretrained 124.7M base LLM into a 5-class sentiment classifier, four ways: zero-shot prompting, a linear probe, LoRA and full fine-tuning.
   - **Track 3 (Chat SFT and DPO):** post-training a 1.38B base LLM into a chat model with full-parameter SFT ([`track3/sft.py`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/track3/sft.py)), then offline DPO ([`track3/dpo.py`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/track3/dpo.py)).
2. **[CMU 11-768 Assignment 3](https://github.com/xqzr2000/cmu-11-768-assignment-3)** (ScottyRL)
   - Post-training pretrained `Qwen/Qwen3.5-4B` with a **rank-32 LoRA adapter** using **online reinforcement learning** (REINFORCE and the course's Dr.GRPO-style GRPO) on multi-turn agent environments (Number Search and TextCraft).
3. **[SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR)**
   - Building a **3-part vision-language model (VLM)**: **SigLIP2** (the eyes), an **MLP adapter plus input-only spatial tags** (the bridge) and **SmolLM2-1.7B** (the writer). It is planned in **two stages**: Stage 1 trains only the bridge against frozen backbones, and Stage 2 trains all three parts together, with a lower learning rate for the vision encoder.

Together they cover a large part of modern post-training: supervised fine-tuning, parameter-efficient fine-tuning, offline preference optimization, online RL with verifiable rewards, and adding a new modality. They don't cover everything. None of them trains a separate reward model, runs classic RLHF with PPO and a value network, or distills from a teacher model.

> [!NOTE]
> **Status:** CS336 Track 2 (SST-5), CS336 Track 3 (SFT and DPO) and CMU 11-768 A3 have completed GPU runs with recorded scores. SmolOCR has **no OCR score yet**. Its CPU connection proofs, preprocessing contracts and three bounded adapter updates on a Colab L4 are verified. Stage 1 alignment and Stage 2 joint SFT on an H100 are planned and unrun, and the USD 350 H100 budget is unspent ([SmolOCR README](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/README.md)).

---

## 0. Words Used in These Notes

| Term | Meaning here |
| --- | --- |
| **Base model** | A model after pretraining only. It continues text; it doesn't follow instructions or classify. |
| **Post-training** | Everything done to a pretrained model to give it a new job: SFT, LoRA, DPO, RL, adding a modality. |
| **SFT** (supervised fine-tuning) | Train the model to reproduce gold answers token by token, with next-token cross-entropy. |
| **Teacher forcing** | During training, the model always reads the *correct* earlier tokens, never its own guesses. |
| **Loss mask** | A per-token switch saying which target tokens count in the loss. |
| **LoRA** | Keep a weight matrix `W` frozen and learn a small low-rank correction `B·A` that is added to it. |
| **Reference model** `π_ref` | A frozen copy of the starting model, used to measure how far training has moved. |
| **Preference pair** | One prompt with a chosen answer `c` and a rejected answer `r`. |
| **Policy** `π_θ` | In RL language, the model being trained: it chooses the next token, so it chooses the next action. |
| **Rollout / episode** | One full attempt at a task by the policy, from the first prompt to the final reward. |
| **Advantage** `A` | How much better an attempt did than a baseline. Positive pushes its tokens up, negative pushes them down. |
| **Importance ratio** `ρ` | `π_θ(token) / π_sample(token)`: the current model's probability of a sampled token, compared with its probability under the model that sampled it. |
| **Off-policy / stale data** | Rollouts sampled by an older version of the policy than the one being updated. |

---

## 1. The Big Picture at a Glance

All three projects start after pretraining has done the expensive representation learning, then reshape the model for a target job. The **plumbing** (the causal shift, token masking, protecting pretrained weights) is largely the same. The **model layout, supervision signal, gradient flow and data source** are what change.

```mermaid
flowchart TB
    subgraph CS336["1. CS336 Track 3 · Text SFT & DPO (1 Part)"]
        C_in["Offline text prompt + gold answer (or chosen/rejected pair)"]
        C_m["Single LLM: 1.38B<br/>(All weights trainable;<br/>DPO adds frozen π_ref)"]
        C_loss["Causal CE on assistant tokens<br/>(or DPO pairwise margin)"]
        C_in --> C_m --> C_loss
    end

    subgraph CMU["2. CMU 11-768 A3 · Agent RL (1 Part + LoRA)"]
        R_in["Live environment rollouts<br/>(Model generates its own actions)"]
        R_m["Single LLM: Qwen3.5-4B<br/>(Base frozen + Rank-32 LoRA inside layers)"]
        R_loss["Policy gradient: importance-weighted,<br/>PPO-clipped for GRPO<br/>(Advantage A on action tokens only)"]
        R_in --> R_m --> R_loss
        R_loss -. "Updated policy generates<br/>next batch of episodes" .-> R_in
    end

    subgraph OCR["3. SmolOCR · Multimodal VLM SFT (3 Parts, planned)"]
        O_in["Image tiles + spatial tags + prompt + gold OCR text/HTML/LaTeX"]
        O_v["Part 1: SigLIP2 Vision<br/>(Stage 1: frozen | Stage 2: 0.1x LR)"]
        O_a["Part 2: Adapter + Tags<br/>(Random init · Always trainable)"]
        O_l["Part 3: SmolLM2-1.7B<br/>(Stage 1: frozen | Stage 2: 1.0x LR)"]
        O_loss["Causal CE on answer + EOS only<br/>(Gradients flow BACK through frozen LLM in Stage 1)"]
        O_in --> O_v --> O_a --> O_l --> O_loss
    end
```

---

## 2. Master Side-by-Side Comparison

| Dimension | CS336 Track 2 (SST-5) | CS336 Track 3 (Chat SFT & DPO) | CMU 11-768 A3 (Agent RL) | SmolOCR (3-Part VLM SFT) |
| --- | --- | --- | --- | --- |
| **Model parts** | 1 LLM (124.7M) + new 5-class linear head | 1 LLM (1.38B); DPO adds a frozen reference copy `π_ref` | 1 LLM (`Qwen3.5-4B`) + rank-32 LoRA adapters | **3 parts:** SigLIP2-So400m (about 400M) + MergeMLP adapter (about 13.6M) and 65 spatial tags + SmolLM2-1.7B |
| **Input modality** | Text only (single sentence) | Text only (multi-turn chat) | Text only (multi-turn environment and tool observations) | **Image pixels (512×512 tiles) + text** |
| **Output** | 1 discrete class (0 to 4) | Free-form chat text, with calculator calls | Multi-turn tool calls and actions | Long structured text, HTML tables, LaTeX |
| **What starts random?** | 768→5 head (3,845 params) + LoRA `A` (with `B = 0`, so LoRA starts as no change) | Nothing (all weights pretrained) | LoRA `A`/`B` (the adapter starts as no change to the model) | **Adapter (`LayerNorm` + 2-layer MLP) + 65 spatial tag rows** |
| **What is trainable?** | Probe: head only · LoRA: Q/V corrections + head (249,605 params) · Full: all | All 1.38B weights (both SFT and DPO) | **LoRA adapters only** (base Qwen frozen) | **Stage 1:** adapter + tag rows (a tag row moves only when it appears in a batch) · **Stage 2:** everything |
| **Data source** | Static labeled dataset (`SetFit/sst5`) | Static offline datasets (SFT: SmolTalk, MMLU auxiliary train, GSM8K; DPO: 20,000 UltraFeedback pairs) | **Online self-generated rollouts** from live environments | Static offline image-text pairs (Stage 1: synthetic lines; Stage 2: synthetic blocks, olmOCR pages, PubTabNet, UniMER) |
| **Supervision signal** | Exact class label per sentence | Exact gold tokens (SFT) or a preference pair (DPO) | **Binary episode reward** from the environment | Exact gold OCR transcript / HTML / LaTeX tokens |
| **Loss function** | 5-class cross-entropy at the last token | SFT: masked next-token CE · DPO: pairwise log-sigmoid margin | Masked policy gradient (`ppo` for GRPO, `importance_sampling` for REINFORCE, `cross_entropy` for the no-weighting ablation) | Masked next-token cross-entropy ([`causal_loss`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/preprocessing/loss.py)) |
| **What gets masked out?** | N/A (only the last real token is scored) | User turns, role markers, calculator outputs, padding (`-1`) | Prompt and environment observation tokens (`mask = 0`) | BOS, spatial tags, visual placeholders, task prompt, padding (`-100`) |
| **Optimizer & LR** | AdamW, learning rate picked per method on dev; warmup 6%, then linear decay | Muon (2-D matrices) + AdamW (embeddings, head, scalars). SFT: 0.8× the base run's LRs, flat for half the run, then linear to 0. DPO: 2% of SFT's LRs, 10% warmup, then linear to 0 | Adam through Tinker on the LoRA weights, lr `1e-5`, gradient clipping 1.0 | **Bounded updates ([`runner.py`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/runner.py)):** AdamW on the adapter (`3e-4`) + plain SGD on tags (`1e-3`, no momentum or decay). The older [`stage1.yaml`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/configs/stage1.yaml) still lists a projector-only `1e-3`. **Stage 2 ([`stage2.yaml`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/configs/stage2.yaml)):** `1e-5`, encoder at `0.1×` (`1e-6`), cosine |
| **Compute & cost** | Colab T4, 52 runs in 87 minutes of training | Modal 8×H100 DDP, custom PyTorch (Phase 6 chat models: USD 29.46) | Modal 2 to 4 H100s, **split** vLLM (sampling) + Megatron (training) behind SkyRL's Tinker server (about USD 262 for the week) | Colab CPU and one Colab L4 so far; Stages 1 and 2 planned on one Modal H100 (budget lines of USD 15 and USD 180, USD 0 spent) |

---

## 3. What Is the SAME (The 6 Shared Foundations)

Chat alignment, RL agents and document OCR feel like different worlds, but six core ideas stay the same across all of them.

### 1. Pretraining Does the Heavy Lifting; Post-Training Redirects It
Pretraining teaches grammar, world knowledge or visual texture from enormous datasets: SmolLM2-1.7B was trained on about 11 trillion tokens, while my own Track 3 model saw 6.93 billion. Post-training uses far less data to **unlock, steer or wire up** those existing abilities for a concrete task.

The CS336 transcripts show the limit of this. SFT gave the 1.38B model a chat format, but it still answered with confident mistakes ("Shakespeare born August 23, 1565"). Post-training can redirect knowledge; it can't add much that pretraining never learned.

### 2. The Exact Same Next-Token Causal Shift (`t → t+1`)
Every generative setup here (CS336 SFT, CS336 DPO, CMU 11-768 RL and SmolOCR) feeds `tokens[:-1]` as input and compares the model's output at position `t` with target token `tokens[t + 1]`:
- **CS336 DPO ([`track3/dpo.py`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/track3/dpo.py)):** `x = ids[:-1]`, `tgt = ids[1:]`.
- **CMU 11-768 ([`scottyrl/tinker_adapter.py`](https://github.com/xqzr2000/cmu-11-768-assignment-3/blob/main/scottyrl/tinker_adapter.py)):** `model_input = seq.tokens[:-1]`, `targets = seq.tokens[1:]`.
- **SmolOCR ([`connection.py`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/connection.py), [`loss.py`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/preprocessing/loss.py)):** `hidden[:, :-1][active]` predicts `batch.labels[:, 1:][active]`.

Getting this one-position shift wrong, or shifting twice, silently ruins training in all three projects. That is why 11-768's Day 1 tests check the shift, and why SmolOCR has tests for "exactly one causal shift" plus a runtime guard, `prediction_mask`, that refuses a batch whose first label is supervised or whose targets fall on padding.

### 3. Loss Masking: "Only Grade What the Model Is Supposed to Write"
During **pretraining**, every token in a document gets a loss. During **post-training**, only the tokens the model is meant to produce are graded. Everything given *to* the model is context.

| Project | Context (Ignored in Loss) | Target (Graded in Loss) |
| --- | --- | --- |
| **CS336 Track 3 SFT / DPO** | User messages, role markers, calculator outputs (written by Python, not the model), padding (`-1`) | Assistant text, the assistant's calculator calls, and `<\|assistant_end\|>` |
| **CMU 11-768 A3 RL** | Task prompt, environment feedback and tool outputs (`mask = 0`) | The agent's own thinking, action and tool-call tokens (`mask = 1`) |
| **SmolOCR SFT** | BOS (ID 0), spatial tags, 256 visual placeholders per tile, `OCR:` / `Table:` / `Formula:` prompt, padding (`-100`) | Answer text / HTML / LaTeX tokens + EOS (also ID 0) |

The bug risk is the same everywhere. Forgetting to mask environment output in 11-768 would train the agent to predict the simulator. Forgetting to mask the prompt or tags in SmolOCR would spend capacity predicting fixed markers.

A detail worth remembering in SmolOCR: BOS, EOS and PAD are all token ID 0 in SmolLM2, so the code can't tell padding from a real EOS by its ID. [`collate`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/preprocessing/loss.py) builds the attention mask from each example's *length* instead.

### 4. The Output Head Still Only Speaks Base Text Tokens
Apart from CS336 Track 2's SST-5 classifier, which adds a new 5-class head, every project keeps the LLM's text output head:
- In **SmolOCR**, images are **input-only**. The tokenizer registers 66 markers (`<|image|>`, `<|global_image|>` and 64 `<row_r_col_c>` tags), for 49,218 IDs in all. [`Connection`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/connection.py) deliberately keeps SmolLM2's original tied output head **frozen and 49,152 wide**, so the model can never score or generate an image marker. Because that head is tied to the input embeddings, the 65 tags get their own separate, trainable embedding table.

### 5. Protecting Pretrained Weights From Catastrophic Forgetting
Updating a pretrained network too hard destroys what it started with. Every project guards against this, each with a different tool:
- **CS336 Track 2:** a linear probe (backbone untouched), small learning rates, or LoRA rank 8.
- **CS336 Track 3 SFT:** start from 0.8× the base run's learning rates and decay to zero.
- **CS336 Track 3 DPO:** a frozen reference model `π_ref` and `β = 0.1`, at 2% of SFT's learning rate. DPO's loss is derived from a KL-regularized objective, so the reference acts as an *implicit* KL anchor: the code never computes a KL term.
- **CMU 11-768 A3:** freeze base `Qwen3.5-4B` completely, train only the rank-32 LoRA, clip the PPO ratio, and drop rollouts that are too stale.
- **SmolOCR:** freeze both backbones in Stage 1 ([`connection.py`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/connection.py)). In Stage 2 ([`stage2.yaml`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/configs/stage2.yaml)), use `1e-5` and keep the SigLIP2 encoder at `0.1×` (`1e-6`).

### 6. Task Metrics Beat Training Loss
In every project, training loss alone can't prove real ability:
- **CS336:** accuracy on the held-out SST-5 test split; ChatCORE plus actual transcripts, which revealed fluent but wrong answers. DPO is the sharpest example (Section 5).
- **CMU 11-768:** task success rate, `pass@4`, and transcript analysis. In TextCraft, the share of turns with no usable tool call fell from 64% to 29% between step 0 and step 30.
- **SmolOCR (planned):** normalized edit distance for text, TEDS / TEDS-S for HTML tables, and edit distance on cleaned LaTeX for formulas (the CDM formula metric isn't available in the harness), plus blank and shuffled images as controls, to check whether the model actually looks at the pixels. The three L4 updates recorded losses, but the [Colab review](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/results/colab-2026-12-29/README.md) is clear that those losses don't show whether the model can read.

---

## 4. What Is DIFFERENT (The 6 Key Conceptual Shifts)

### Difference 1: One Pretrained Model vs. Stitching Three Parts From Two Worlds
In CS336 and 11-768 A3, the starting model is already a **single coherent text Transformer**. Its embeddings, attention layers and output head already share one vector space.

In **SmolOCR**, we join **three separate parts**:
1. **SigLIP2-So400m** (eyes): a bidirectional Vision Transformer producing `1,152`-wide patch vectors in *SigLIP2's* space.
2. **Adapter + Spatial Tags** (bridge): [`MergeMLPConnector`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/connector.py) (`LayerNorm(1152)`, then a `2×2` patch merge to `4,608`, then a 2-layer GELU MLP to `2,048`) plus 65 input-only spatial tag vectors in [`Connection`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/connection.py). **Both start from random weights.** The adapter has about 13.6M parameters: `4,608×2,048` and `2,048×2,048` weight matrices, plus biases and the LayerNorm.
3. **SmolLM2-1.7B** (writer): a causal decoder expecting `2,048`-wide vectors in *SmolLM2's* space.

**Why this calls for two stages (Stage 1 → Stage 2):**
- At step 0, the random adapter feeds **meaningless vectors** into SmolLM2.
- If SmolLM2 and SigLIP2 were unfrozen at once, large, noisy early gradients could damage their pretrained weights before the adapter learned to translate visual features. This is the standard reasoning behind LLaVA-style alignment stages; SmolOCR hasn't tested the alternative.
- So:
  - **Stage 1 (Alignment):** freeze the eyes and the writer, and train *only* the bridge until visual vectors land inside SmolLM2's representation space.
  - **Stage 2 (Joint SFT):** unfreeze all three parts at a gentle LR (`1e-5`, with SigLIP2 at `0.1×` = `1e-6`), so the vision encoder sharpens on small text and formulas and the LLM adapts to reading visual tokens.

> [!TIP]
> **Direct parallel to CS336 Track 2:** SmolOCR's Stage 1 → Stage 2 is the multimodal cousin of doing a **linear probe** (warm up a random head while the backbone is frozen) before **full fine-tuning**.

---

### Difference 2: Where Gradients Flow Through Frozen Layers
Saying "the LLM is frozen" hides a big structural difference between the **CS336 Track 2 linear probe**, **CMU 11-768 LoRA** and **SmolOCR Stage 1**:

```mermaid
flowchart LR
    subgraph P1["CS336 Linear Probe (Backbone BEFORE Trainable Head)"]
        direction LR
        A1["Frozen LLM"] -->|"forward only<br/>(can cache!)"| A2["Trainable Head"] --> A3["Loss"]
        A3 -. "grad stops here" .-> A2
    end

    subgraph P2["CMU 11-768 LoRA (Trainable Adapters INSIDE Frozen Layers)"]
        direction LR
        B1["Frozen Qwen +<br/>Trainable LoRA inside layers"] --> B2["Loss"]
        B2 -. "grad through whole stack<br/>updates only B·A" .-> B1
    end

    subgraph P3["SmolOCR Stage 1 (Trainable Bridge BEFORE Frozen LLM)"]
        direction LR
        C1["Frozen SigLIP2<br/>(no grad needed)"] --> C2["Trainable Adapter<br/>+ Spatial Tags"] --> C3["Frozen SmolLM2<br/>(24 layers)"] --> C4["Loss"]
        C4 -. "grad MUST backprop through<br/>all 24 frozen LLM layers!" .-> C3 -. "reaches here!" .-> C2
    end
```

What this means in practice:
1. **CS336 linear probe:** the trainable layer is at the *end*, so the frozen LLM's hidden states were computed **once**, saved, and the head trained on them in seconds without any backprop through the LLM. The [SST-5 plan](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/docs/SST5-Plan.md) does exactly this, and it standardizes each feature first, because the first run on raw features didn't converge.
2. **SmolOCR Stage 1:** the trainable adapter and tags sit at the **input** of the frozen LLM. SmolLM2 has `requires_grad = False`, so its weights never change, but PyTorch still has to keep its activations in memory and backpropagate **through all 24 frozen layers** to reach the adapter and tags.
   - SigLIP2 sits *before* the adapter and is frozen in Stage 1, so no gradient needs to enter it until Stage 2.
3. **SmolOCR's two optimizers ([`runner.py`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/runner.py)):**
   - Why **AdamW** for the adapter (`3e-4`) but **plain SGD with `momentum=0, weight_decay=0`** for the tags (`1e-3`)?
   - In any batch, only *some* tags appear. A one-tile image uses only `<|global_image|>`, never `<row_2_col_2>`. With AdamW, weight decay or momentum left over from an earlier batch would move **absent** tag rows whose gradient is zero. Plain SGD with no momentum and no decay guarantees that **only tags present in the batch move**.
   - This matters more than it sounds: under the current tile cap, only 9 of the 65 registered tags can appear at all, and a tag that appears in an image hasn't necessarily been updated by training.

---

### Difference 3: The Math of the Loss: One Primitive, Three Objectives
Every generative method here is built from the **same building block**, the log-probability of token $y_t$ given everything before it, $\log \pi_\theta(y_t \mid x, y_{<t})$. What changes is **which tokens $y$** are plugged in and **what weight** multiplies them.

1. **SFT (CS336 Track 3 SFT & SmolOCR Stages 1 and 2):** *imitate gold tokens with weight $+1$.*
   $$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{T} \sum_{t \in \text{answer}} \log \pi_\theta(y_t^* \mid x, y_{<t}^*)$$
   - Every gold token $y_t^*$ is pulled **up**. The model never sees its own mistakes in training (**teacher forcing**).

2. **DPO (CS336 Track 3, [`track3/dpo.py`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/track3/dpo.py)):** *push the chosen answer up and the rejected one down, relative to $\pi_{\text{ref}}$.*
   $$\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma\!\left(\beta \left[ \left(\log \pi_\theta(c \mid x) - \log \pi_{\text{ref}}(c \mid x)\right) - \left(\log \pi_\theta(r \mid x) - \log \pi_{\text{ref}}(r \mid x)\right) \right]\right)$$
   - $\log \pi(c \mid x)$ is the **sum** of the answer's token log-probabilities, so `sequence_logp` adds them up over the answer only.
   - $\beta(\log \pi_\theta - \log \pi_{\text{ref}})$ is each answer's **implicit reward**. DPO learns from both a positive and a negative example without training a reward model, and it stays **offline**.
   - At step 0 the policy *is* the reference, so the margin is 0 and the loss is $-\log \sigma(0) = \log 2 \approx 0.6931$. The real run started at exactly 0.6931, which makes a good sanity check.

3. **Policy-gradient RL (CMU 11-768 A3, [`scottyrl/advantages.py`](https://github.com/xqzr2000/cmu-11-768-assignment-3/blob/main/scottyrl/advantages.py) and [`scottyrl/tinker_adapter.py`](https://github.com/xqzr2000/cmu-11-768-assignment-3/blob/main/scottyrl/tinker_adapter.py)):** *weight the model's OWN sampled tokens by advantage $A_i$.*
   - **REINFORCE** (group size 1): $A_i = r_i$, the raw reward, with no baseline.
   - **GRPO as the course defines it**, for a group of $G$ rollouts on one task with rewards $r_1, \dots, r_G$:
     $$A_i = r_i - \frac{1}{G}\sum_{j=1}^{G} r_j$$
     Unlike the original GRPO paper, and as in Dr.GRPO, it does **not** divide by the group's standard deviation. The loss is then averaged over $T$, the number of action tokens in the whole batch, so a long episode doesn't count more than a short one just for being long.
   - **Advantage-weighted cross-entropy** (`loss_fn="cross_entropy"`, used only in the no-weighting ablation):
     $$\mathcal{L}_{\text{CE}}(\theta) = -\frac{1}{T} \sum_{i, t \in \text{action}} A_i \cdot \log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t})$$
   - **Importance sampling** (`"importance_sampling"`, used for REINFORCE): the token loss is $-\rho_{i,t} A_i$, with $\rho_{i,t} = \pi_\theta(y_{i,t} \mid \dots) / \pi_{\text{sample}}(y_{i,t} \mid \dots)$. Its gradient is $\rho$ times the cross-entropy one, so it corrects for the sampler and the learner not being exactly the same model.
   - **PPO-clipped** (`"ppo"`, used for every GRPO run): the token loss is
     $$-\min\big(\rho_{i,t} A_i,\ \text{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\, A_i\big)$$
     The `min` stops an update from pushing a token's probability much further once $\rho$ has left the trust region in the helpful direction.
   - **Why a ratio is needed even in sync runs:** rollouts are sampled by vLLM and the update is computed by Megatron, so the two engines can give slightly different probabilities for the same token. In async runs, the sampler can also be a few versions behind. Both make $\rho \ne 1$. In the recorded runs the average ratio stayed at about 1.000, with a wider spread in the async runs.

**The deep contrast:**
- In **SFT**, even if the untrained model gets *every* token wrong, the gradient is **strong and well-directed**, because the loss hands it the ground-truth token $y_t^*$.
- In **GRPO**, if all $G$ rollouts fail (all rewards 0) or all succeed (all rewards 1), then $A_i = 0$ everywhere: a **degenerate group** (`compute_group_advantages` returns `None`) with **no learning signal**.

---

### Difference 4: Offline Teacher Forcing vs. Online Interactive Rollouts
- **CS336 SFT, CS336 DPO and SmolOCR:** the dataset is fixed before training starts. In SFT, the model is fed the **ground-truth prefix** $y_{<t}^*$, not its own guesses. Training is a data-loader loop: fast, stable and easy to reproduce.
  - *Downside:* **exposure bias.** At test time, for example when writing a 500-token HTML table, the model conditions on its *own* earlier tokens, so one broken `<td>` can derail the rest of the table.
- **CMU 11-768 A3:** there are **no gold trajectories**. The model explores the environment itself, gets real feedback, and learns from what worked.
  - *Downside:* much harder systems engineering. It needs an inference engine (vLLM) generating rollouts, a training engine (Megatron) updating weights, a way to keep the sampler's weights current, staleness limits, and guards against malformed tool calls and stalled servers. The TextCraft run lost its last 9 planned steps to stuck GPU requests and stopped at step 41 of 50.

---

### Difference 5: Pure Discrete Token IDs vs. Continuous Visual Vectors + Context Budget
- In **CS336** and **11-768**, every input is an integer token ID looked up in the embedding matrix.
- In **SmolOCR**, image patches **never get token IDs** ([`how-a-vlm-reads-an-image.md`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/docs/how-a-vlm-reads-an-image.md)):
  - A crop is split into 512×512 tiles, plus one global overview tile when there is more than one.
  - SigLIP2 turns each tile into $32 \times 32 = 1,024$ patch vectors (`1,152` wide), with **bidirectional** attention and a learned 2-D position.
  - The connector merges each `2×2` block into **256 continuous vectors** (`2,048` wide), which overwrite the `<|image|>` placeholder slots in `inputs_embeds` ([`insert_visual`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/preprocessing/loss.py)).
  - **A bottleneck text-only post-training doesn't have:** visual tokens and answer tokens **share SmolOCR's 4,096-position budget** ([`configs/model.yaml`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/configs/model.yaml)). The current code accepts at most five tiles (four local tiles and the global one). With a tag before each, they already spend $5 \times 256 + 5 = 1,285$ positions before the prompt or a single OCR token. On the L4, a 17-tile prompt overflowed the budget before an answer could start, and the code now logs and rejects such examples.

---

### Difference 6: Where the Hard Engineering Work Lives

| Project | Hardest bottleneck | Failure modes observed or guarded against |
| --- | --- | --- |
| **CS336 Track 2 & 3** | Data quality, optimizer and schedule tuning, compute budget | Undertrained base knowledge (fluent but wrong answers), overfitting the small SST-5 dev set, a linear probe that didn't converge on raw features, DPO lowering GSM8K |
| **CMU 11-768 A3** | Distributed online RL systems (the inference ↔ training loop) | Degenerate equal-reward groups, async staleness, malformed tool calls, server stalls and timeouts, spend limits |
| **SmolOCR** | Data provenance and contamination, multimodal geometry and exact masking, output-format evaluation | Mismatched image/label pairs, PAD = EOS = 0 mask bugs, context overflow, unreachable spatial tags, training data that accidentally used one formula family. While evaluating the published baselines (Qwen3.5-0.8B and SmolDocling, not SmolOCR), extra formatting around otherwise valid tables made 0 of 17 scorable; removing only that wrapper made 16 of 17 and 14 of 17 scorable |

---

## 5. What the Recorded Runs Taught

Sections 3 and 4 are about how the methods work. This section is about what happened when we ran them, because each project's results changed how I think about post-training.

### CS336 Track 2: How much does each method buy?
SST-5 test accuracy on the final 124.7M model, mean over 3 seeds ([CS336 Colab README](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/CS336_Colab/README.md#sst-5-fine-tuning)). The majority-class baseline is 23.1%.

| Method | What trains | Test accuracy |
| --- | --- | ---: |
| Zero-shot (calibrated) | Nothing | 26.7% |
| Linear probe | 3,845 head parameters | 46.2% |
| LoRA, rank 8 on Q and V | 249,605 parameters | 50.8% |
| Full fine-tuning | All 124.7M + head | 52.2% |

- **Training is what makes a base model a classifier.** Zero-shot sits near the majority baseline.
- **The probe measures what pretraining already arranged.** The final model's probe scored 3.3 points above the earlier Stage 1 model's, so more pretraining showed up in the frozen features.
- **LoRA came within 1.4 points of full fine-tuning with 0.2% of the parameters.** The released classifier is the LoRA one, because it won on dev.

### CS336 Track 3: SFT, then a DPO that passed its own test and lost the task test
- **SFT** (789,759 conversations, one pass) took validation from 0.4334 to 0.2693 bits per byte and reached ChatCORE 0.2096.
- **DPO** (20,000 UltraFeedback pairs, 312 steps) did exactly what its loss asked: on 500 held-out pairs, the loss fell from 0.6931 to 0.5479, and the chosen answer was preferred 70.6% of the time.
- **But ChatCORE fell slightly, to 0.2029,** and GSM8K went from 21 to 7 correct out of 500, the one difference larger than noise. The learning log's untested guess: UltraFeedback's preferred answers are long chat replies, which pull the model away from the short step-by-step style SFT's GSM8K data taught.
- **The lesson:** a preference score and a task score measure different things. The SFT model stayed the model of record. Post-training is a choice of what to optimize, and the evaluation decides which model to keep.

### CMU 11-768 A3: Group size, staleness and what RL actually changed
Number Search success at step 50 ([A3 README](https://github.com/xqzr2000/cmu-11-768-assignment-3/blob/main/README.md#recorded-results)), starting from 33% to 35.5% at step 0. Each configuration ran once.

| Run | Step 50 success |
| --- | ---: |
| Sync REINFORCE | 95.5% |
| Sync GRPO, group of 8 | 99.0% |
| Sync GRPO, group of 2 | 56.5% |
| Async GRPO, staleness 2 | 99.0% |
| Async GRPO, staleness 4, with importance weighting | 98.5% |
| Async GRPO, staleness 4, no weighting | 100.0% |

- **Why group size 2 learns slowly, by simple probability** ([report](https://github.com/xqzr2000/cmu-11-768-assignment-3/blob/main/docs/Report.md)): with success rate $p$, two attempts agree with probability $p^2 + (1-p)^2$. At $p = 0.35$ that is 0.55, so more than half the groups carry no signal. The log agrees: the group-of-2 run discarded 53% to 64% of its groups. A group of 8 is almost never all-same early on.
- **The same problem returns at the end.** Once the group-of-8 run succeeded 99% of the time, 97.5% of its groups were all-success and 18 of its 50 steps were skipped. GRPO learns most from tasks the model solves *sometimes*.
- **Async halves the clock.** Sync and async GRPO reached the same 99.0%, in 49.0 versus 24.6 minutes, because the sync learner spent two thirds of its time waiting for data. The price: 12% of the async groups were dropped as too stale.
- **At this scale, importance weighting made no measurable difference.** All three async runs finished within 1.5 points. The unweighted run did show a wider spread of importance ratios.
- **What TextCraft training changed:** the base model wasted 64% of its turns on output the environment couldn't act on. By step 30 that was 29%, and successful crafts rose from 10% to 34% of turns. Evaluated outside the training server, the step-41 adapter reached 53.5% per-attempt success and 68% pass@4, against the base model's 6.5% and 14%. RL mostly taught the agent to make usable tool calls; craft accuracy improved less (62% to 71% of craft calls worked).

### SmolOCR: Plumbing first, accuracy later
- So far SmolOCR has proved its plumbing, not its OCR. The three L4 updates recorded losses of 3.65, 7.31 and 7.95 on three different inputs, with 5.72 GiB of peak allocated memory. Each step used a different example, the notebook supplied the answers, and the model was never asked to read an image alone, so the losses say nothing about reading.
- The Colab review also found that the prototype data generator gave every training formula the same "sum" family, because the same remainder picked both the task and the template. The revised generator rotates families. A clean-looking summary can hide a data bug, which is why SmolOCR keeps its records and has them checked independently.

---

## 6. Putting All Three Together: The Modern Post-Training Map

These projects fit together like chapters of one curriculum:

1. **CS336 Track 2 (SST-5):** *how to probe and adapt a pretrained backbone for a new output space* (probe vs. LoRA vs. full fine-tuning).
2. **CS336 Track 3 (SFT + DPO):** *how to turn a base text LM into an assistant* with masked next-token SFT and offline preference optimization, and why the evaluation, not the training loss, picks the model.
3. **CMU 11-768 A3 (REINFORCE / GRPO):** *how to improve beyond fixed demonstrations* with online rollouts, verifiable rewards and LoRA RL systems.
4. **SmolOCR (Stage 1 → Stage 2):** *how to attach a new modality (vision) to a pretrained text LM* by training a random-init bridge against frozen backbones first, then fine-tuning all three parts with per-module learning rates.

A simple way to place any post-training method on this map is to ask four questions:

| Question | CS336 SFT | CS336 DPO | 11-768 GRPO | SmolOCR |
| --- | --- | --- | --- | --- |
| Where does the target come from? | Gold answers | Ranked answer pairs | The model's own attempts, scored by the environment | Gold transcripts |
| Is the data fixed before training? | Yes | Yes | No, the policy generates it | Yes |
| Which weights move? | All | All | LoRA only | Bridge, then all |
| What stops it drifting too far? | Small, decaying LR | `π_ref` and `β` | LoRA, PPO clipping, staleness limit | Frozen backbones, then a 0.1× encoder LR |

> [!TIP]
> **Our own idea for later, not in any plan yet:** SmolOCR uses **SFT only**. But OCR output has **verifiable metrics**: edit distance, valid HTML scored with TEDS, LaTeX that compiles. That makes it a natural fit for **RL with verifiable rewards**: a "Stage 3" could take the group-relative loop from 11-768 A3 and run it on SmolOCR's Stage 2 checkpoint with TEDS or edit-distance rewards. A3's lesson would apply directly: rewards must vary within a group, so the training tasks would have to be ones the model gets right only sometimes.

---

## 7. Ten Self-Check Questions

1. **Caching check:** In CS336 Track 2's linear probe, the frozen LLM's hidden states could be computed once and saved. Why doesn't that work in SmolOCR Stage 1, even though SmolLM2 is also frozen?
2. **Optimizer check:** Why does SmolOCR's [`Runner`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/runner.py) use AdamW for the adapter but plain SGD (no momentum, no weight decay) for the 65 tag rows?
3. **Stage-order check:** What could go wrong if SmolOCR skipped Stage 1 and unfroze SigLIP2, the adapter and SmolLM2 together from the start?
4. **Zero-signal check:** If an untrained model gets 0% on a batch of tasks, why does SFT still learn immediately while GRPO gets stuck on degenerate groups?
5. **LR check:** In SmolOCR Stage 2 ([`stage2.yaml`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/configs/stage2.yaml)), why is SigLIP2's learning rate `0.1×` the LLM's (`1e-6` vs. `1e-5`)?
6. **DPO sanity check:** Why must the DPO validation loss be exactly $\log 2 \approx 0.6931$ at step 0?
7. **Metric check:** DPO raised held-out preference accuracy to 70.6%, yet ChatCORE fell. Which model should you keep, and why?
8. **Group-size check:** With a success rate of 0.5, what fraction of groups of 2 carry no signal? What about groups of 8?
9. **Ratio check:** The synchronous GRPO runs never use stale data. Why do they still use an importance ratio?
10. **Masking check:** In CS336 SFT, calculator *calls* are trained but calculator *outputs* are masked. Why the difference?

<details>
<summary><strong>Check answers</strong></summary>

1. The linear probe sits **after** the frozen LLM, so gradients stop at the head and its inputs never change. SmolOCR's adapter and tags sit **before** the frozen LLM, so every step has to backpropagate through all 24 SmolLM2 layers, and the LLM's hidden states change whenever the adapter does, so there is nothing fixed to cache.
2. Only tags present in a batch get non-zero gradients. AdamW's weight decay or leftover momentum would drift or shrink **absent** tag rows, such as the multi-tile tags during a one-tile batch.
3. The random adapter would feed meaningless vectors into SmolLM2, producing large, noisy gradients that could damage SmolLM2's and SigLIP2's pretrained weights before the bridge aligns the two spaces.
4. SFT uses **teacher forcing** on exact gold tokens, so a wrong prediction still gets a large, well-directed gradient toward the right token. GRPO compares rewards *within* a group of the model's own attempts. If every attempt scores 0, $r_i - \text{mean}(r) = 0$ for all $i$, so the gradient is zero.
5. SigLIP2 already has strong general visual features. A smaller LR lets it sharpen on fine document typography without forgetting them, and without suddenly changing the visual inputs the LLM depends on.
6. At step 0 the policy and the reference are the same model, so both log-ratios are 0, the margin is 0, and $-\log \sigma(0) = \log 2$. If the first validation loss isn't 0.6931, the reference or the log-probabilities are wrong.
7. The SFT model, as the project chose. The preference accuracy shows DPO learned UltraFeedback's taste; ChatCORE measures the tasks the model is for, and GSM8K got clearly worse. Keep the model that does the job.
8. With $p = 0.5$, two attempts agree with probability $0.5^2 + 0.5^2 = 0.5$, so half the groups are wasted. Eight attempts all agree with probability $2 \times 0.5^8 \approx 0.008$, under 1%.
9. vLLM samples the tokens and Megatron computes the update, and the two engines can give slightly different probabilities for the same token. The ratio corrects for that mismatch, and PPO's clipping limits how far one update can move.
10. The model writes the calculator call, so it should learn to write it. Python writes the output, so predicting it would teach the model to imitate a calculator instead of using one.

</details>
