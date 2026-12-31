# Post-Training Study Notes: CS336 vs. CMU 11-768 A3 vs. SmolOCR

*Written December 30, 2026.*

Across three projects, we have worked through almost the entire modern **post-training** landscape:

1. **[Stanford CS336 Llama Adaptation](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation)**
   - **Track 2 ([SST-5](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/docs/SST5-Plan.md)):** adapting a pretrained 124.7M base LLM into a 5-class classifier (zero-shot, linear probe, LoRA, full fine-tuning).
   - **Track 3 (Chat SFT & DPO):** post-training a 1.38B base LLM into a chat model via full-parameter SFT ([`track3/sft.py`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/track3/sft.py)) and offline DPO ([`track3/dpo.py`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/track3/dpo.py)).
2. **[CMU 11-768 Assignment 3](https://github.com/xqzr2000/cmu-11-768-assignment-3)** (ScottyRL)
   - Post-training pretrained `Qwen3.5-4B` with a **rank-32 LoRA adapter** using **online reinforcement learning** (REINFORCE and Dr.GRPO) on multi-turn agent environments (Number Search and TextCraft).
3. **[SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR)**
   - Post-training a **3-part Vision-Language Model** — **SigLIP2** (eyes) + **MLP Adapter & input-only spatial tags** (bridge) + **SmolLM2-1.7B** (writer) — in **two stages**: Stage 1 (bridge only, frozen backbones) and planned Stage 2 (all 3 parts jointly with differential learning rates).

> [!NOTE]
> **Status distinction:** CS336 (Track 2 SST-5, Track 3 SFT/DPO) and CMU 11-768 A3 have completed GPU runs and recorded scores. In SmolOCR, the CPU connection proofs, preprocessing contracts, and bounded Colab L4 updates are verified; full Stage 1 alignment and Stage 2 joint SFT on H100s remain planned and unrun.

---

## 1. The Big Picture at a Glance

All three projects start after pretraining has already done the expensive representation learning, then reshape the model for a target job. The **plumbing** (causal shift, token masking, protecting pretrained weights) is largely the same; the **model layout, supervision signal, gradient flow, and data source** are what change.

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
        R_loss["Policy gradient / PPO-clipped GRPO<br/>(Reward advantage A on action tokens only)"]
        R_in --> R_m --> R_loss
        R_loss -. "Updated policy generates<br/>next batch of episodes" .-> R_in
    end

    subgraph OCR["3. SmolOCR · Multimodal VLM SFT (3 Parts)"]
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
| **Model parts** | 1 LLM (124.7M) + new 5-class linear head | 1 LLM (1.38B); DPO adds frozen reference copy `π_ref` | 1 LLM (`Qwen3.5-4B`) + rank-32 LoRA adapters | **3 parts:** SigLIP2 (400M) + MergeMLP Adapter (~14M) & 65 spatial tags + SmolLM2-1.7B (1.71B) |
| **Input modality** | Text only (single sentence) | Text only (multi-turn chat) | Text only (multi-turn env & tool observations) | **Image pixels (512×512 tiles) + text** |
| **Output** | 1 discrete class (0–4) | Free-form chat text | Multi-turn tool calls & actions | Long structured text, HTML tables, LaTeX |
| **What starts random?** | 768→5 head (3,845 params) + optional LoRA `B`/`A` | Nothing (all weights pretrained) | LoRA `B`/`A` matrices (initialized to zero net change) | **Adapter (`LayerNorm` + 2-layer MLP) + 65 spatial tag rows** |
| **What is trainable?** | Probe: head only · LoRA: Q/V + head · Full: all | All 1.38B weights (both SFT and DPO) | **LoRA adapters only** (base Qwen frozen) | **Stage 1:** Adapter + present tag rows only · **Stage 2:** All ~2.1B weights |
| **Data source** | Static labeled dataset (`SetFit/sst5`) | Static offline datasets (SmolTalk/MMLU/GSM8K; UltraFeedback pairs) | **Online self-generated rollouts** from live environments | Static offline image–text pairs (synthetic + document datasets) |
| **Supervision signal** | Exact class label per sentence | Exact gold tokens (SFT) or human/LLM preference pair (DPO) | **Sparse episode reward** (`r`) from environment verifier | Exact gold OCR transcript / HTML / LaTeX tokens |
| **Loss function** | 5-class cross-entropy at last token | SFT: masked next-token CE · DPO: pairwise log-sigmoid margin | Masked policy gradient (`ppo`, `importance_sampling`, or advantage-weighted CE) | Masked next-token cross-entropy ([`causal_loss`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/preprocessing/loss.py)) |
| **What gets masked out?** | N/A (only last real token scored) | User turns, markers, padding (`-1`) | Prompt + environment observation tokens (`mask = 0`) | Visual placeholders, spatial tags, task prompt, padding (`-100`) |
| **Optimizer & LR** | AdamW, tuned per method on dev | Muon (2D matrices) + AdamW (embeddings/scalars); flat→linear decay | Megatron backend optimizer on LoRA; importance weighting for async staleness | **Stage 1 ([`runner.py`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/runner.py)):** AdamW on adapter (`3e-4` provisional) + plain SGD on tags (`1e-3`, 0 momentum/decay) · **Stage 2 ([`stage2.yaml`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/configs/stage2.yaml)):** all params `1e-5`, encoder at `0.1×` (`1e-6`) |
| **Compute & Stack** | Colab T4, local PyTorch | Modal 8×H100 DDP, custom PyTorch (USD 29.46 for Phase 6 chat) | Modal 2–4×H100, **split** vLLM (sampling) + Megatron (training) via Tinker/SkyRL (~USD 262) | Colab CPU/L4/A100 rehearsals → planned single Modal H100, custom PyTorch (USD 0 H100 spent so far) |

---

## 3. What Is the SAME (The 6 Shared Foundations)

Even though chat alignment, RL agents, and document OCR feel like completely different worlds, six core ideas stay identical across all of them.

### 1. Pretraining Does the Heavy Lifting; Post-Training Redirects It
Pretraining teaches general world knowledge, grammar, or visual texture from billions or trillions of examples (`SmolLM2-1.7B` saw 11 trillion tokens; `Qwen3.5-4B` was pretrained at frontier scale). Post-training uses orders of magnitude fewer samples to **unlock, steer, or wire up** those existing capabilities for a concrete task.

### 2. The Exact Same Next-Token Causal Shift (`t → t+1`)
Every generative post-training setup — CS336 SFT, CS336 DPO, CMU 11-768 RL, and SmolOCR — feeds `tokens[:-1]` as input and compares the model's logits at position `t` against target token `tokens[t + 1]`:
- **CS336 DPO ([`track3/dpo.py`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/track3/dpo.py)):** `x = ids[:-1]`, `tgt = ids[1:]`.
- **CMU 11-768 ([`scottyrl/tinker_adapter.py`](https://github.com/xqzr2000/cmu-11-768-assignment-3/blob/main/scottyrl/tinker_adapter.py)):** `model_input = seq.tokens[:-1]`, `targets = seq.tokens[1:]`.
- **SmolOCR ([`connection.py`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/connection.py), [`loss.py`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/preprocessing/loss.py)):** `hidden[:, :-1][active]` predicts `batch.labels[:, 1:][active]`.

Getting this 1-position shift wrong (or shifting twice) silently ruins training in *all three* projects. That is why both the 11-768 Day 1 tests and SmolOCR's `prediction_mask` explicitly unit-test the shift boundary.

### 3. Loss Masking: "Only Grade What the Model Is Supposed to Write"
During **pretraining**, every token in the document gets a loss. During **post-training**, only the model's own target tokens are graded — everything given *to* the model is context, not something to predict:

| Project | Context (Ignored in Loss) | Target (Graded in Loss) |
| --- | --- | --- |
| **CS336 Track 3 SFT / DPO** | User message, system/role markers, padding (`-1`) | Assistant reply tokens + end marker |
| **CMU 11-768 A3 RL** | Task prompt, environment feedback / tool outputs (`mask = 0`) | Agent's own thought / action / tool-call tokens (`mask = 1`) |
| **SmolOCR SFT** | `<\|bos\|>`, spatial tags, 256 visual placeholders per tile, `OCR:`/`Table:`/`Formula:` prompt, padding (`-100`) | Answer text / HTML / LaTeX tokens + `<\|eos\|>` |

The shared bug risk is the same everywhere: forgetting to mask environment output in 11-768 trains the agent to predict the simulator; forgetting to mask prompts or tags in SmolOCR wastes capacity predicting fixed markers.

### 4. The Output Head Still Only Speaks Base Text Tokens
Except for CS336 Track 2's SST-5 classifier (which swapped in a 5-class head), every project keeps the LLM's autoregressive text output head intact:
- In **SmolOCR**, images are **input-only**. Even though the tokenizer registers 66 markers (`49,218` IDs), [`Connection`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/connection.py) deliberately keeps SmolLM2's original tied output head **frozen and 49,152-wide** so the model can never score or generate an image marker.

### 5. Protecting Pretrained Weights From Catastrophic Forgetting
Updating a pretrained neural network too aggressively destroys the knowledge it started with. Every project solves this, just with a different tool:
- **CS336 Track 2:** linear probe / small LR / LoRA rank 8.
- **CS336 Track 3 DPO:** explicit KL anchor via frozen reference model $\pi_{\text{ref}}$ and $\beta = 0.1$.
- **CMU 11-768 A3:** freeze base `Qwen3.5-4B` completely, train only rank-32 LoRA, plus PPO ratio clipping.
- **SmolOCR:** freeze both backbones in Stage 1 ([`connection.py`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/connection.py)), then in Stage 2 ([`stage2.yaml`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/configs/stage2.yaml)) drop LR to `1e-5` and keep the SigLIP2 vision encoder at `0.1×` LR (`1e-6`).

### 6. Task Metrics Beat Training Loss
In every project, training loss alone cannot prove real capability:
- **CS336:** accuracy on held-out SST-5 test split; ChatCORE plus actual transcripts (which revealed fluent but factually wrong answers).
- **CMU 11-768:** task success rate, `pass@4`, and transcript analysis (e.g., unusable tool calls dropping from 64% to 29%).
- **SmolOCR:** normalized edit distance (text), TEDS / TEDS-S (HTML tables), LaTeX accuracy — plus visual controls (blank/mismatched images) to prove the model is actually *looking* at the image rather than memorizing text patterns.

---

## 4. What Is DIFFERENT (The 6 Key Conceptual Shifts)

### Difference 1: One Pretrained Model vs. Stitching Three Parts From Two Worlds
In CS336 and 11-768 A3, the starting model is already a **single coherent text Transformer**. Its embeddings, attention layers, and output head already share the same vector space.

In **SmolOCR**, we are joining **three separate parts**:
1. **SigLIP2-So400m** (eyes): a bidirectional Vision Transformer producing `1,152`-wide patch vectors in *SigLIP2's* space.
2. **Adapter + Spatial Tags** (bridge): [`MergeMLPConnector`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/connector.py) (`LayerNorm(1152)` → `2×2` patch merge to `4,608` → 2-layer GELU MLP to `2,048`) plus 65 input-only spatial tag vectors in [`Connection`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/connection.py). **Both start from random weights.**
3. **SmolLM2-1.7B** (writer): a causal decoder expecting `2,048`-wide vectors in *SmolLM2's* space.

**Why this forces a two-stage post-training schedule (Stage 1 → Stage 2):**
- At step 0, the random adapter feeds **meaningless noise vectors** into SmolLM2.
- If SmolLM2 and SigLIP2 were unfrozen immediately, the loss would be huge, and the first few hundred steps of noisy gradients would **scramble** SmolLM2's pretrained weights before the adapter ever learned to translate visual features.
- Therefore:
  - **Stage 1 (Alignment):** freeze eyes + writer; train *only* the bridge (`1e-3` / `3e-4`) until visual vectors land cleanly inside SmolLM2's representation space.
  - **Stage 2 (Joint SFT):** unfreeze all 3 parts at a gentle LR (`1e-5`, with SigLIP2 at `0.1×` = `1e-6`) so the vision encoder sharpens on small text/formulas and the LLM adapts to reading visual tokens.

> [!TIP]
> **Direct parallel to CS336 Track 2:** SmolOCR's Stage 1 → Stage 2 is the multimodal cousin of doing a **linear probe** (warm up a random head while keeping the backbone frozen) before **full fine-tuning**.

---

### Difference 2: Where Gradients Flow Through Frozen Layers
Just saying "the LLM is frozen" hides a major structural difference between **CS336 Track 2 (Linear Probe)**, **CMU 11-768 (LoRA)**, and **SmolOCR (Stage 1)**:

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
1. **CS336 Linear Probe:** Because the trainable layer is at the *end*, the frozen LLM's hidden states could be computed **once**, cached, and used to train the head in seconds without ever running backprop through the LLM.
2. **SmolOCR Stage 1:** The trainable adapter and spatial tags sit at the **input** of the frozen LLM. Even though SmolLM2 has `requires_grad = False` (so its weights stay bitwise unchanged), PyTorch still has to keep SmolLM2's activations in GPU memory and backpropagate gradients **all the way through all 24 frozen LLM layers** to update the adapter and tags.
   - Meanwhile, SigLIP2 sits *before* the adapter and is frozen in Stage 1, so no gradients need to enter SigLIP2 until Stage 2.
3. **SmolOCR's Dual-Optimizer Detail ([`runner.py`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/runner.py)):**
   - Why use **AdamW** for `adapter` (`3e-4`) but **plain SGD with `momentum=0, weight_decay=0`** for `tags` (`1e-3`)?
   - Because in any batch, only *some* spatial tags appear (for instance, a 1-tile image only uses `<|global_image|>`, never `<row_2_col_2>`). With AdamW, weight decay or leftover momentum would silently modify **absent** tag rows whose gradient is zero. Plain zero-momentum, zero-decay SGD guarantees that **only tags actually present in the batch move**.

---

### Difference 3: The Math of the Loss — One Primitive, Three Objectives
Every generative post-training method here is built from the **exact same building block**: the log-probability of token $y_t$ given everything before it, $\log \pi_\theta(y_t \mid x, y_{<t})$. What changes is **which tokens $y$** are plugged in and **what weight** multiplies them:

1. **SFT (CS336 Track 3 SFT & SmolOCR Stage 1/2)** — *Imitate gold tokens with weight $+1$:*
   $$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{T} \sum_{t \in \text{answer}} 1 \cdot \log \pi_\theta(y_t^* \mid x, y_{<t}^*)$$
   - Every gold token $y_t^*$ gets pulled **up**. The model never sees its own mistakes during training (**teacher forcing**).

2. **DPO (CS336 Track 3 [`track3/dpo.py`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/track3/dpo.py))** — *Push chosen up, push rejected down, anchored to $\pi_{\text{ref}}$:*
   $$\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma\!\left(\beta \left[ \left(\log \pi_\theta(c \mid x) - \log \pi_{\text{ref}}(c \mid x)\right) - \left(\log \pi_\theta(r \mid x) - \log \pi_{\text{ref}}(r \mid x)\right) \right]\right)$$
   - Uses **contrastive** signal (both positive and negative examples) without training a separate reward model, still purely **offline**.

3. **Policy-Gradient RL (CMU 11-768 A3 [`scottyrl/advantages.py`](https://github.com/xqzr2000/cmu-11-768-assignment-3/blob/main/scottyrl/advantages.py) & [`scottyrl/tinker_adapter.py`](https://github.com/xqzr2000/cmu-11-768-assignment-3/blob/main/scottyrl/tinker_adapter.py))** — *Weight the model's OWN sampled tokens by advantage $A_i$:*
   - In Dr.GRPO, for a group of $G$ rollouts on the same task with verifier rewards $r_1, \dots, r_G$:
     $$A_i = r_i - \frac{1}{G}\sum_{j=1}^{G} r_j$$
   - Unweighted / cross-entropy form (`loss_fn="cross_entropy"`):
     $$\mathcal{L}_{\text{PG}}(\theta) = -\frac{1}{T} \sum_{i, t \in \text{action}} A_i \cdot \log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t})$$
   - Importance-weighted / PPO-clipped form (`loss_fn="importance_sampling"` or `"ppo"`): replaces $\log \pi_\theta$ with the importance ratio $\rho_{i,t} = \frac{\pi_\theta(y_{i,t} \mid \dots)}{\pi_{\text{sample}}(y_{i,t} \mid \dots)}$ (clipped to $[1-\epsilon, 1+\epsilon]$ in PPO) to correct for async staleness.

**The deep contrast:**
- In **SmolOCR SFT**, even if the untrained model gets *every single token wrong*, the gradient is **always strong and clean**, because the loss hands it the exact ground-truth token $y_t^*$.
- In **11-768 GRPO**, if all $G$ rollouts fail (all rewards $= 0$) or all succeed (all rewards $= 1$), then $A_i = 0$ everywhere — a **degenerate group** (`compute_group_advantages` returns `None`) with **zero learning signal**. That is why group size 2 learned much slower than group size 8 on Number Search (56.5% vs. 99.0%).

---

### Difference 4: Offline Teacher Forcing vs. Online Interactive Rollouts
- **CS336 SFT & SmolOCR:** The dataset is fixed before training starts. During a forward pass, the model is fed the **ground-truth prefix** $y_{<t}^*$ (teacher forcing), not its own guesses. Training is a deterministic data-loader loop — fast, stable, easy to reproduce bit-for-bit.
  - *Downside:* **Exposure bias** — at test time (e.g., generating a 500-token HTML table in SmolOCR), the model conditions on its own previously generated tokens, so one broken `<td>` tag can derail the rest of the table.
- **CMU 11-768 A3:** There are **no gold trajectories**. The model explores the environment itself (Number Search / TextCraft), receives real simulator feedback, and learns from what actually worked.
  - *Downside:* Much harder systems engineering — it requires an inference engine (`vLLM`) generating rollouts, a training engine (`Megatron`) updating weights, synchronization or staleness controls, and guards against malformed tool calls and stalled servers.

---

### Difference 5: Pure Discrete Token IDs vs. Continuous Visual Vectors + Context Budget
- In **CS336** and **11-768**, every input is an integer token ID looked up in the embedding matrix.
- In **SmolOCR**, image patches **never get token IDs** ([`how-a-vlm-reads-an-image.md`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/docs/how-a-vlm-reads-an-image.md)):
  - A crop is split into 512×512 tiles (+ 1 global overview tile).
  - SigLIP2 turns each tile into $32 \times 32 = 1,024$ patch vectors (`1,152`-wide), contextualized with **bidirectional** attention and a learned 2D grid position.
  - The connector merges each `2×2` block into **256 continuous vectors** (`2,048`-wide), which overwrite `<|image|>` placeholder slots in `inputs_embeds` ([`insert_visual`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/preprocessing/loss.py)).
  - **New bottleneck that text-only post-training does not have:** visual tokens and text answer tokens **compete for the same 4,096-token context window**. Five tiles already spend $5 \times 256 + 5 = 1,285$ positions before the prompt or a single OCR token begins.

---

### Difference 6: Where the Hard Engineering Work Lives

| Project | Hardest Bottleneck | Typical Failure Mode Observed / Guarded Against |
| --- | --- | --- |
| **CS336 Track 2 & 3** | Data quality, optimizer/schedule tuning, compute budget | Undertrained base knowledge (fluent hallucinations), overfitting small SST-5 dev set |
| **CMU 11-768 A3** | Distributed online RL systems (inference ↔ training loop) | Degenerate zero-variance groups, async staleness drift, malformed tool calls, server stalls/timeouts |
| **SmolOCR** | Data provenance/contamination, multimodal geometry & exact masking, output-format evaluation | Wrapper formatting breaking table scorers (0/17 → 16/17), mismatched image/label pairs, PAD=EOS=0 mask bugs, context overflow, unseen spatial tags |

---

## 5. Putting All Three Together: The Modern Post-Training Map

These projects fit together like chapters of one curriculum:

1. **CS336 Track 2 (SST-5):** *How to probe and adapt a pretrained backbone for a new output space* (Probe vs. LoRA vs. Full FT).
2. **CS336 Track 3 (SFT + DPO):** *How to turn a base text LM into an assistant* using masked next-token SFT and offline preference alignment.
3. **CMU 11-768 A3 (REINFORCE / GRPO):** *How to improve beyond static demonstrations* using online rollouts, verifiable rewards, and LoRA RL systems.
4. **SmolOCR (Stage 1 → Stage 2):** *How to bolt a new modality (vision) onto a pretrained text LM* by training a random-init bridge against frozen backbones first, then jointly fine-tuning all three parts with per-module learning rates.

> [!TIP]
> **Looking ahead — how 11-768 A3 and SmolOCR connect:**
> Right now, SmolOCR uses **SFT only** (cross-entropy on gold text/HTML/LaTeX). Notice that OCR actually has **verifiable metrics** (edit distance, valid HTML + TEDS, compilable LaTeX). In frontier multimodal labs, a natural "Stage 3" after SmolOCR's Stage 2 SFT would be **RLVR / GRPO** — taking the exact group-relative RL loop from CMU 11-768 A3 and applying it on top of SmolOCR's Stage 2 checkpoint using TEDS or edit-distance rewards.

---

## 6. Five Self-Check Questions

1. **Caching check:** In CS336 Track 2's linear probe, the frozen LLM's hidden states could be precomputed once and cached. Why does that not work in SmolOCR Stage 1, even though SmolLM2 is also frozen?
2. **Optimizer check:** Why does SmolOCR's [`Runner`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/src/smolocr/model/runner.py) use AdamW for the adapter but plain SGD (zero momentum, zero weight decay) for the 65 spatial tag rows?
3. **Stage-order check:** What goes wrong if SmolOCR skips Stage 1 and jumps straight to unfreezing SigLIP2 + Adapter + SmolLM2 all together?
4. **Zero-signal check:** If an untrained model gets 0% accuracy on a batch of tasks, why does SmolOCR SFT still learn immediately while CMU 11-768 GRPO gets stuck on degenerate groups?
5. **LR check:** In SmolOCR Stage 2 ([`stage2.yaml`](https://github.com/xqzr2000/Russells_SmolOCR/blob/main/configs/stage2.yaml)), why is SigLIP2's learning rate `0.1×` the LLM's learning rate (`1e-6` vs `1e-5`)?

<details>
<summary><strong>Check answers</strong></summary>

1. Because the linear probe sits **after** the frozen LLM (gradients stop at the head), whereas SmolOCR's adapter and spatial tags sit **before** the frozen LLM — gradients must backpropagate through all 24 frozen SmolLM2 layers on every step.
2. Only tags present in a batch get non-zero gradients; AdamW's weight decay or carried-over momentum would silently drift or shrink **absent** tag rows (like multi-tile tags during a single-tile batch).
3. The random-init adapter outputs meaningless vectors into SmolLM2, producing large noisy gradients that damage SmolLM2's and SigLIP2's pretrained weights before the bridge aligns the two spaces.
4. SFT uses **teacher forcing** on exact gold tokens (so wrong predictions produce a large, well-directed cross-entropy gradient). GRPO compares rewards *within* a group of the model's own rollouts — if every rollout scores 0, `r_i - mean(r) = 0` for all $i$, giving zero gradient.
5. SigLIP2 already has strong, general visual representations learned on massive image-text pretraining; a smaller `0.1×` LR lets it gently sharpen on fine document typography without forgetting its visual features or destabilizing the visual inputs the LLM depends on.

</details>
