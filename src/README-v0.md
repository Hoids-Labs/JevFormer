# Info

Focusing specifically on **open-ended text generation** (e.g., creative writing, open-domain QA, story continuation) requires shifting the experimental priorities. Unlike structured extraction, open-ended text has high entropy, massive total correlation across tokens, and lacks a single "ground truth," making it highly susceptible to the "mashup" problem (blending two valid narrative paths into ungrammatical gibberish).

Here is the step-by-step action plan for designing, training, and evaluating this paradigm for open-ended text.

---

## Phase A: Data & Task Formulation

**Goal:** Create a training and evaluation setup that stresses narrative coherence and diversity.

1. **Select Datasets:** Use datasets with multi-sentence, high-diversity targets.
   * *Training:* A filtered subset of C4 or The Pile (e.g., Wikipedia articles, BookCorpus) formatted as prompt-continuation pairs.
   * *Evaluation:* WritingPrompts (story generation), Alpaca/OpenAssistant (open-ended explanations), and a custom held-out set of diverse prompts.
2. **Define Sequence Length ($N$):**
   * Set a fixed block size of **$N = 128$ or $256$ tokens**. Open-ended text requires enough capacity for multi-sentence generation.
   * *Action:* Implement strict `<EOS>` handling. If the ground truth is shorter than $N$, pad with `<EOS>`. The model must learn that predicting `<EOS>` is a valid and necessary token.
3. **Prompt Design ($y$):** Ensure prompts are open-ended enough to allow multiple valid continuations (e.g., "Write a short story about a clockmaker who discovers time travel," rather than "What is the capital of France?").

## Phase B: Architecture & Infrastructure Setup

**Goal:** Adapt the Jeveration architecture to handle the massive LLM vocabulary and bidirectional decision tokens.

1. **Backbone & Masking:**
   * Load a frozen causal LLM (e.g., Llama-3-8B or Qwen2.5-7B).
   * *Action:* Inject LoRA adapters into all Attention and MLP layers.
   * *Action:* Implement a custom attention mask: Causal for the prompt prefix $y$ (to allow standard KV-caching), and **fully bidirectional** for the $N$ decision tokens.
2. **Dual-Branch Head Implementation:**
   * *Action:* Implement $f_{\text{cb}}$ by projecting the decision token hidden states into the LLM's hidden dimension and tying it to the frozen `lm_head`.
   * *Action:* Implement $f_{\text{wide}}$ as a zero-initialized 2-layer MLP projecting directly to the vocabulary size ($|V| \approx 128\text{k}$). This gives the model the capacity to learn parallel text distributions without destroying the pretrained unembedding geometry.
3. **Shared Random State ($\xi$) Generator:**
   * *Action:* Write a dataloader transform that generates $\xi$ on the fly: mask $\rho=0.6$ of the target tokens, fill the rest with uniform random vocabulary samples, and add Gaussian noise ($\sigma=0.1$) to the embedding layer.

## Phase C: Phase 1 Training (Masked Language Modeling)

**Goal:** Train a strong conditional prior $p_\phi$ that understands both global structure and local grammar.

1. **Variable Mask Ratio Training:**
   * *Action:* For every batch, sample a mask ratio $t \sim \mathcal{U}(0, 1]$. Mask exactly $\lceil tN \rceil$ tokens.
   * *Why this matters for open-ended text:* High $t$ (e.g., 0.9) forces the model to learn global narrative structure and topic adherence. Low $t$ (e.g., 0.1) forces it to learn local syntax and exact word choice.
2. **Loss Calculation ($\mathcal{L}_{\text{mask}}$):**
   * *Action:* Compute cross-entropy only on the masked tokens. Ensure `<EOS>` tokens are included in the loss calculation so the model learns when to stop generating.
3. **Checkpointing:** Save the Phase 1 model as the frozen reference $p_\phi$. Evaluate it iteratively (e.g., 4-8 steps of masked decoding) to establish your "upper bound" baseline.

## Phase D: Phase 2 Training (Jeveration Distillation)

**Goal:** Distill the multi-step masked model into a single-pass generator $\theta$ while preventing open-ended "mashups."

 1. **Initialize Generator and Tracker:**
    * *Action:* Initialize $\theta$ (the 1-step generator) and $\psi$ (the auxiliary tracker) from the Phase 1 checkpoint $p_\phi$.
 2. **Distribution Matching ($\mathcal{L}_{\text{DM}}$):**
    * *Action:* In the forward pass, generate $\hat{c}$ in one step using $\xi$. Re-mask a random subset $M$. Compute the gradient using the difference between $p_\psi$ and $p_\phi$.
    * *Open-ended tweak:* Because open-ended text has high total correlation, **increase the weight of $\mathcal{L}_{\text{DM}}$** relative to the image paper. This is the primary loss preventing the model from averaging out multiple valid story paths into a single nonsensical sentence.
 3. **Confidence-Guided Correction ($\mathcal{L}_{\text{corr}}$):**
    * *Action:* Identify the lowest-confidence 50% of tokens in $\hat{c}$.
    * *Action:* Run 4 iterative unmasking rounds using the frozen $p_\phi$ to generate a grammatically repaired target $c^{\text{ref}}$.
    * *Action:* Compute cross-entropy between $\theta$'s initial logits and $c^{\text{ref}}$. This teaches the 1-step generator to output "refinement-ready" tokens.

## Phase E: Inference & Decoding Pipeline

**Goal:** Generate high-quality open-ended text efficiently while mitigating parallel-decoding artifacts.

 1. **The 1-Step + Refinement Pipeline:**
    * *Action:* At inference, sample $\xi$ and run $\theta$ once to get $\hat{c}$.
    * *Action:* Calculate token confidence (max softmax probability). Mask the bottom 50% lowest-confidence tokens.
    * *Action:* Run 2 to 4 iterative unmasking steps using $p_\phi$ to finalize the text. *(Note: If the 1-step output is already highly coherent, you can skip this and just use the raw $\hat{c}$ to maintain the "single-pass" speed).*
 2. **Repetition & Stutter Mitigation:**
    * *Action:* Apply a strict repetition penalty (e.g., divide logits of previously generated tokens by 1.2) or use an unlikelihood loss during Phase 2 for adjacent identical tokens ($\hat{c}_i = \hat{c}_{i+1}$).
 3. **Length Truncation:**
    * *Action:* Post-process the output by truncating the text at the very first `<EOS>` token. Ignore any generated tokens after the first `<EOS>`.

## Phase F: Evaluation for Open-Ended Text

**Goal:** Measure success without relying on exact-match metrics.

 1. **Automated Metrics:**
    * *Perplexity:* Pass the generated texts through a strong, independent oracle LM (e.g., Llama-3-70B) to measure fluency.
    * *Diversity:* Calculate Distinct-n (n-gram diversity) and Self-BLEU (lower is better, measures intra-set diversity).
    * *Semantic Similarity:* Use Sentence-BERT to measure cosine similarity between the generated text and the prompt $y$ (measures relevance).
 2. **LLM-as-a-Judge:**
    * *Action:* Use GPT-4o or Llama-3-70B to score 500 generated samples on a 1-5 scale for:
        1. **Coherence:** (Did it suffer from the mashup problem?)
        2. **Relevance:** (Does it actually follow the prompt?)
        3. **Creativity/Interest:** (Is it engaging?)
 3. **Human Blind Evaluation:**
    * *Action:* Sample 100 prompts. Generate outputs using: (a) your Phase 2 1-step model, (b) the Phase 1 iterative baseline, and (c) standard autoregressive decoding. Have human annotators rank them blindly.

## Phase G: Debugging & Failure Mode Mitigation

**Goal:** Identify and fix specific issues unique to open-ended parallel text generation.

 1. **Diagnosing "Mashups" (Low Coherence):**
    * *Symptom:* LLM-as-a-judge scores poorly on Coherence; text reads like two different stories spliced together.
    * *Fix:* Increase the weight of $\mathcal{L}_{\text{DM}}$ in Phase 2. Increase the number of refinement steps in $\mathcal{L}_{\text{corr}}$ from 4 to 6.
 2. **Diagnosing "Repetitions" (Low Diversity):**
    * *Symptom:* High Self-BLEU; outputs contain "the the", "and and", or looping phrases.
    * *Fix:* Lower the sampling temperature $\tau$ (e.g., to 0.8) during Phase 2 inference. Add an explicit adjacent-token unlikelihood penalty to the Phase 2 loss.
 3. **Diagnosing "Infinite Generation" (Failure to stop):**
    * *Symptom:* The model rarely predicts `<EOS>`, resulting in outputs that always hit the max $N$ limit and cut off mid-sentence.
    * *Fix:* Apply a higher loss weight specifically to `<EOS>` tokens during Phase 1. Ensure the Phase 2 $\mathcal{L}_{\text{corr}}$ target $c^{\text{ref}}$ preserves the original `<EOS>` positions.
