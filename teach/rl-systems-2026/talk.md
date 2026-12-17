---
title: "From Classical RL to Frontier LLMs"
author: "Nathan Lambert"
date: "December 2026"
fonts:
  heading: "Rubik"
  body: "Poppins"
bibliography: refs.bib
figure_captions: true
show_animations: true
footer:
  left: "rlhfbook.com"
  right: "Lambert {n}/{N}"
custom_css: talk.css
---

<!-- layout: title-sidebar -->
<!-- valign: bottom -->

# From Classical RL to Frontier LLMs

<div class="colloquium-title-eyebrow">December 2026</div>

<div class="colloquium-title-meta">
<p class="colloquium-title-name">Nathan Lambert</p>
<p>Executive Director, Trillium Labs</p>
<p>Online Lecture</p>
</div>

---

<!-- columns: 50/50 -->
<!-- valign: center -->

## Recommended watching: Before & after this lecture

**Before:** RL implementation basics

```iframe
src: https://www.youtube.com/embed/i-AIMpZHgeg?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y
title: "Lecture 4: RL Implementation & Practice"
height: 300
style: "border:none;display:block;width:100%;aspect-ratio:16/9;height:auto"
```

[**Lecture 4: RL Implementation & Practice**](https://www.youtube.com/watch?v=i-AIMpZHgeg&list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y&index=5) ([slides](https://rlhfbook.com/teach/course/lec4-chap6-p2/)) — PyTorch policy gradients, loss aggregation, and async basics.

|||

**Before or after:** Broader post-training context

```iframe
src: https://www.youtube.com/embed/Ud4sQz-5TOk
title: "Today's Most Impactful Post-Training Research Directions"
height: 300
style: "border:none;display:block;width:100%;aspect-ratio:16/9;height:auto"
```

[**Today's Most Impactful Post-Training Research Directions**](https://www.youtube.com/watch?v=Ud4sQz-5TOk) ([slides](https://natolambert.com/slides/2026/cornell-post-training/talk.html)) — high-level post-training overview and open research directions.

---

<!-- class: fig-below -->

## What is post-training

Post-training is a more complete set of techniques and best practices to make base, next-token language models more useful for downstream tasks.

Three optimization methods: **Supervised Finetuning (SFT)**, **preference finetuning / human feedback / RLHF**, and **Reinforcement Learning with Verifiable Rewards (RLVR)**.

<div class="fig">
<img src="assets/post-training-rounds.png" alt="Modern post-training: a base model is aligned over N rounds of new synthetic completions, scored by a reward model or LLM judge and optimized with DPO, PPO, or rejection sampling, before the final model">
<p class="fig-caption">Modern post-training with many rounds (<a href="https://rlhfbook.com/c/03-training-overview#canonical-training-recipes">RLHF Book, ch. 3</a>)</p>
</div>

---

## What is post-training

Post-training is a more complete set of techniques and best practices to make base, next-token language models more useful for downstream tasks.

Three optimization methods: **Supervised Finetuning (SFT)**, **preference finetuning / human feedback / RLHF**, and **Reinforcement Learning with Verifiable Rewards (RLVR)**.


The term originated at OpenAI and was first used publicly in a prominent fashion with the release of GPT-4 in 2023:

> "GPT-4 is a Transformer-based model pre-trained to predict the next token in a document. The post-training alignment process results in improved performance on measures of factuality and adherence to desired behavior."

---

## Training a model in three stages

<div class="train-pipeline">
<div class="train-stage">Pre-training</div>
<div class="train-arrow">→</div>
<div class="train-stage">Mid-training / SFT</div>
<div class="train-arrow">→</div>
<div class="train-stage">RL</div>
<div class="train-note train-note--pre">
<ul>
<li>Large-scale web text</li>
<li>Creates the <strong>base model</strong>: the foundation of knowledge</li>
</ul>
</div>
<div class="train-note train-note--mid">
<ul>
<li>Highest-quality web text, plus reasoning traces that start teaching chain-of-thought behavior; crucial to scaling RL well</li>
<li>Strongly overlaps with <strong>SFT</strong> (supervised finetuning), the first post-training stage, trained on full reasoning traces to prepare for RL</li>
<li>Unclear whether a "true base model" with minimal CoT ability still exists, publicly or inside labs</li>
</ul>
</div>
<div class="train-note train-note--rl">
<ul>
<li>Agentic RL across ~1M environments; big runs use 10K+ GPUs for weeks at a time</li>
<li>On balance RL now uses more compute than pre-training, much of it inference for rollouts: <a href="https://reflection.ai/blog/introducing-beam">Beam</a> pre-trained on 6,144 GB300s for under four weeks, then ran RL on 10.5K GB300s for four weeks with 100M+ rollouts</li>
</ul>
</div>
</div>

---

<!-- columns: 40/60 -->
<!-- class: fig-right -->

## InstructGPT (Mar. 2022) — the canonical 3 steps

- **SFT** on human demonstrations
- **Reward model** trained on human comparisons
- **PPO** against the reward model

|||

<div class="fig">
<img src="assets/instructgpt-recipe.png" alt="InstructGPT: SFT on demonstrations, then a reward model on comparisons, then PPO">
</div>

---

<!-- columns: 46/54 -->
<!-- valign: center -->
<!-- class: fig-right -->

## DeepSeek R1 (Jan. 2025) — the RL era

**The recipe:**

- **R1-Zero** — pure RL (GRPO) on the base, no SFT — used to **seed reasoning behaviors** for the full run
- **R1** — reasoning SFT/mid-training → reasoning RL → rejection-sampling SFT → final RL

|||

<div class="fig">
<img src="assets/deepseek-r1-recipe.png" alt="DeepSeek-R1 multi-stage pipeline: R1-Zero, then cold-start SFT, reasoning RL, rejection-sampling SFT, and final RL">
</div>

---

<!-- class: fig-below -->

## MOPD (2026) — specialization & on-policy distillation

**Stages:** Stage 1 SFT/reasoning foundation → Stage 2 train domain-specialist teachers (with older-style post-training recipes) → Stage 3 MOPD into a single student (final model).

Lineage: MiMo-V2-Flash introduced MOPD → DeepSeek V4, Nemotron 3 Ultra, and others use it as well (e.g. latest GPT models).

<div class="fig">
<img src="assets/mopd-recipe.png" alt="Specialist post-training with MOPD: a shared SFT model, N domain SFT teachers, N RL teachers, then multi-teacher on-policy distillation into the final model">
<p class="fig-caption">Specialist post-training with MOPD (<a href="https://rlhfbook.com/c/03-training-overview#canonical-training-recipes">RLHF Book, ch. 3</a>) [@mimo2025flash]</p>
</div>

---

<!-- class: project-timeline -->

## Three years of my post-training projects — bridging from replicating RLHF to the foundations of reasoning

<div class="htl">
<div class="htl-year" style="left: 10.54%"><span>2024</span></div>
<div class="htl-year" style="left: 42.18%"><span>2025</span></div>
<div class="htl-year" style="left: 73.73%"><span>2026</span></div>
<ul>
<li style="--x: 4.67%; --lift: 128px"><span class="tl-date">Oct 2023</span> <strong>Zephyr β</strong> <span class="tl-cite">[@tunstall2023zephyr]</span></li>
<li class="below" style="--x: 6.66%; --lift: 128px"><span class="tl-date">Nov 2023</span> <strong>Tülu 2</strong> <span class="tl-cite">[@ivison2023camels]</span></li>
<li style="--x: 13.22%; --lift: 40px"><span class="tl-date">Feb 2024</span> <strong>OLMo</strong> <span class="tl-cite">[@groeneveld2024olmo]</span></li>
<li class="below" style="--x: 17.37%; --lift: 40px"><span class="tl-date">Mar 2024</span> <strong>RewardBench</strong> <span class="tl-cite">[@lambert2024rewardbench]</span></li>
<li style="--x: 31.81%; --lift: 128px"><span class="tl-date">Sep 2024</span> <strong>OLMoE</strong> <span class="tl-cite">[@muennighoff2024olmoe]</span></li>
<li class="below" style="--x: 38.63%; --lift: 40px"><span class="tl-date">Nov 2024</span> <strong>Tülu 3</strong> <span class="tl-cite">[@lambert2024t]</span></li>
<li style="--x: 39.07%; --lift: 40px"><span class="tl-date">Nov 2024</span> <strong>OLMo 2</strong> <span class="tl-cite">[@olmo20242]</span></li>
<li style="--x: 55.32%; --lift: 40px"><span class="tl-date">Jun 2025</span> <strong>RewardBench 2</strong> <span class="tl-cite">[@malik2025rewardbench]</span></li>
<li class="below" style="--x: 70.1%; --lift: 40px"><span class="tl-date">Nov 2025</span> <strong>Olmo 3</strong> <span class="tl-cite">[@teamolmo2025olmo3]</span></li>
<li style="--x: 79.17%; --lift: 40px"><span class="tl-date">Mar 2026</span> <strong>Olmo Hybrid</strong> <span class="tl-cite">[@merrill2026olmohybrid]</span></li>
<li class="below left" style="--x: 92.05%; --lift: 128px"><span class="tl-date">Jun–Sep 2026</span> <span class="htl-row"><strong>TMax</strong> <span class="tl-cite">[@ivison2026tmax]</span></span> <span class="htl-row"><strong>Never Give Up</strong> <span class="tl-cite">[@noukhovitch2026ngu]</span></span> <span class="htl-row"><strong>Context LMs</strong> <span class="tl-cite">[@shao2026clm]</span></span></li>
</ul>
</div>

---

## Post-training (RL) now takes most of a frontier lab's compute

<!-- footnote-right: [SemiAnalysis, via OfficeChai](https://officechai.com/ai/while-share-of-inference-has-held-steady-over-the-last-2-years-pre-training-compute-has-moved-to-post-training-semi-analysis/) -->

<!-- img-align: center -->

![Share of combined Anthropic and OpenAI compute by workload, 1Q24 to 4Q26 (later quarters are estimates). Pretraining falls from 67% to 7%, while post-training and RL rise from 5% to 55%.](assets/semianalysis-compute-share.png)

---

## How the times have changed!

RL compute relative to pretraining compute for the same model, in GPU-hours:

<div class="compute-table">

| Model | Pretraining | RL | RL / pretraining |
|---|---|---|---|
| **DeepSeek R1** <small>Jan 2025<br>671B total, 37B active</small> | **2.66M** <small>H800 GPU-hours [@deepseekai2025deepseekv3technicalreport]</small> | **0.14M** <small>H800 GPU-hours [@guo2025deepseeknature]</small> | **~5%** |
| [**Beam**](https://reflection.ai/blog/introducing-beam) <small>Oct 2026<br>501B total, 23B active</small> | **< 4.1M** <small>6,144 GB300s for under 4 weeks</small> | **~7.1M** <small>10.5K GB300s for 4 weeks</small> | **> 1.7×** |
| [**Inkling 2 Small**](https://thinkingmachines.ai/news/inkling-2-small) <small>Nov 2026<br>594B total, 17B active</small> | **~0.11M\*** <small>~1.5K GPUs for under 3 days</small> | **~0.44M** <small>2,048 GPUs for 9 days</small> | **~4×\*** |

</div>

<div class="compute-note">*Estimated: Thinking Machines report the pretraining duration but not the GPU count. GPU-hours ignore utilization. RL spends much of its time sampling, so its share of FLOPs is smaller than its share of GPU-hours.</div>

---

<!-- valign: center -->
## What this lecture covers

How RL is approached with LLMs and what the challenges of RL are for frontier models.

RL is mostly an engineering, stability, and throughput problem at the frontier. The learning signal is important, and mostly comes through data engineering (not the focus of this lecture).

<!-- step -->

What we'll cover:

1. **Policy gradients in PyTorch (recap, Lecture 4).** Turning LLM log-probs and a surrogate loss into REINFORCE.
2. **Asynchronous RL systems.** Sync vs. async GPUs, long-tail rollouts, inflight weight updates, and the inference → training handoff.
3. **Training-inference mismatch (TIM).** Why separate engines disagree, why exact importance sampling breaks on long completions, TIS, and routing replay.
4. **Score centering & modern off-policy RL.** Deriving score centering, practical approximations (top-$k$ vs. token samples), Sampler Replay, and industry adoption (Tinker's StableReinforce, Ripple-65B).

---

## Notation in this lecture

<div class="notation-table">

| Symbol | Meaning | Book / lectures |
|--------|---------|-----------------|
| $x$ | Prompt | $s$ |
| $a = (a_1, \dots, a_T)$ | Completion, one token at a time | $a$ |
| $v \in \mathcal{V}$ | Any token in the vocabulary | $v$ |
| $p_\theta$ | **Learner**: the training framework's (e.g., FSDP) next-token distribution | $\pi_\theta^{\text{learner}}$ |
| $q$ | **Sampler**: the inference engine's (e.g., vLLM) next-token distribution (no gradient updates) | $\pi_\theta^{\text{sampler}}$ |
| $\boldsymbol{\xi}_v = \nabla_\theta \log p_v$ | Gradient "**score**" of token $v$ | $\boldsymbol{\xi}_v$ |
| $A$ | Advantage for the whole completion, e.g., $r - b(x)$ | $A$ |

</div>

$p_v$ and $q_v$ are shorthand for the probability of token $v$ at one position, given $x$ and the prefix $a_{<t}$.

---

<!-- layout: section-break -->

## Implementing RL basics with an LLM
## (See [Lecture 4](https://www.youtube.com/watch?v=i-AIMpZHgeg&list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y&index=5) for more)

---


<!-- columns: 50/50 -->
<!-- valign: center -->
## RL review: The agent–environment loop

**Classical RL**: agent in an MDP $(\mathcal{S}, \mathcal{A}, P, r, \gamma)$

- Reward is a known function from the environment per step
- Optimize cumulative return: $J(\pi) = \mathbb{E}_{\tau \sim p_\pi}\!\left[\sum_{t} \gamma^t r(s_t, a_t)\right]$

|||

![](assets/rl.png)

---

## Language models as an RL environment

| MDP concept | Language model |
|-------------|---------------|
| State $s_t$ | Prompt + tokens generated so far: $(x, a_{<t})$ |
| Action $a_t$ | Next token $a_t$ |
| Transition | Deterministic-ish: append token to sequence (tokens are sampled probabilistically) |
| Policy $\pi_\theta(a_t \mid s_t)$ | LM next-token distribution |
| Episode | One prompt → completion |
| Terminal reward | RM score, verifier output, judge-scores |
| $\gamma$ | Typically 1.0 (no discounting) |

Two implementation-level views of this MDP: **token-level** (each token is a separate action, used in PPO with GAE) vs. **sequence-level** (entire completion is one action, used in REINFORCE/GRPO).

---

<!-- class: diagram-md -->
## RL for LLMs formulation: RLVR

<!-- img-align: center -->

![](assets/rlvr-system.png)

---

<!-- class: diagram-md -->
## RL for LLMs formulation: Agentic RL

<!-- img-align: center -->

![](assets/tool_use_rl_loop.png)

---

## Recall: The policy gradient

The objective...

$$J(\theta) = \mathbb{E}_{\tau \sim p_\theta}[R(\tau)], \qquad \theta^* = \arg\max_\theta J(\theta)$$

and its gradient:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\!\left[\sum_{t=0}^{T} \Psi_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]$$

The gradient says: for each sampled token, compute the direction in parameter space that makes it more likely ($\nabla \log \pi$), then scale by how much better than expected it was ($\Psi_t$).

---

## Recall: Why losses are sums of log-probs

A language model generates one token at a time, so a trajectory's probability is a product of next-token probabilities. The next state is just the context plus the new token, so the dynamics add no terms that depend on $\theta$:

$$p_\theta(\tau) = \prod_{t=0}^{T} \pi_\theta(a_t \mid s_t)$$

<!-- step -->

The log turns the product into a sum, so its gradient is a sum of per-token terms:

$$\nabla_\theta \log p_\theta(\tau) = \nabla_\theta \sum_{t=0}^{T} \log \pi_\theta(a_t \mid s_t) = \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

---

## Recall: A loss whose gradient is the policy gradient

So we write a loss whose negative gradient is the policy gradient, treating each advantage $A_i$ as a constant across the trajectory:

$$
\begin{aligned}
L(\theta) &= -\frac{1}{N} \sum_{i=1}^{N} A_i \sum_{t} \log \pi_\theta(a_{i,t} \mid s_{i,t}) \\
-\nabla_\theta L(\theta) &= \frac{1}{N} \sum_{i=1}^{N} A_i \sum_{t} \nabla_\theta \log \pi_\theta(a_{i,t} \mid s_{i,t})
\end{aligned}
$$

Gradient descent on $L$ is gradient ascent on $J$.

**Reminder:** when implementing algorithms like this, we write code for the loss, and autodiff yields the gradients.

---

## From the loss to the gradient

In code, we compute the **log-probs** and let autodiff handle the gradient:

```python
seq_log_probs = (token_log_probs * completion_mask).sum(dim=-1)
loss = -(seq_log_probs * advantages.detach()).mean()
loss.backward()  # fills each parameter's .grad with ∇L
optimizer.step()  # θ ← θ - η ∇L
```

Line 2 implements the policy gradient:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\!\left[\sum_{t=0}^{T} A \, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]$$

`loss.backward()` runs backpropagation: it computes $\partial L / \partial \theta$ for every parameter. 
`optimizer.step()` applies the update. 
The loss values themselves are often weird in RL (e.g. zero-centered distributions, rather than nice decreasing accuracy metrics of pretraining)
Most RL algorithms used today are variations on this computation.

---

<!-- layout: section-break -->

## Challenges of distributed RL training

---

## Anatomy of a distributed RL system

<!-- columns: 50/50 -->

RL training has two jobs, generating and learning, split across two groups of GPUs:

- **Actors** (inference GPUs): generate completions using vLLM or similar
- **Learners** (training GPUs): compute policy gradient updates

A process management library (e.g., Ray) coordinates data flow between them. Model weights are synced periodically from learner → actor.

|||

![Distributed RL system with prompt and result queues between learner and actor GPUs.](assets/distributed-rl.png)

---

## Synchronous: Share generation and training

<!-- cite-right: noukhovitch2024asynchronous -->

The default implementation for policy-gradient algorithms is **on-policy** execution: every GPU generates completions, then switches to training on them before generating again.

<div class="rl-svg-wrap">
<svg viewBox="0 0 1120 330" width="100%" class="rl-svg" role="img" aria-label="Colocated synchronous RL timeline: GPU 1 and GPU 2 alternate Generate, Switch, and Train">
<defs>
<pattern id="s24-sw" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#fef3c7"/>
<rect width="5" height="10" fill="#fde68a"/>
</pattern>
<pattern id="s24-idle" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#f8fafc"/>
<rect width="5" height="10" fill="#e5e7eb"/>
</pattern>
<marker id="s24-arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
</marker>
<marker id="s24-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#3b73b9"/>
</marker>
<marker id="s24-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
</marker>
<marker id="s24-arr-coral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#e8676a"/>
</marker>
</defs>
<!-- Legend -->
<g font-size="14" fill="#6b7280">
<rect x="780" y="7" width="15" height="15" rx="4" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.8"/>
<text x="802" y="19">Generate</text>
<rect x="892" y="7" width="15" height="15" rx="4" fill="#fde8e8" stroke="#e8676a" stroke-width="1.8"/>
<text x="914" y="19">Train</text>
<rect x="974" y="7" width="15" height="15" rx="4" fill="url(#s24-sw)" stroke="#d97706" stroke-width="1.6"/>
<text x="996" y="19">Switch</text>
</g>
<!-- Outer board -->
<rect x="10" y="34" width="1100" height="252" rx="16" fill="#f8fafc" stroke="#e5e7eb" stroke-width="1.6"/>
<line x1="126" y1="54" x2="126" y2="266" stroke="#e5e7eb" stroke-width="1.6"/>
<!-- Lane labels -->
<g text-anchor="end">
<text x="112" y="114" font-family="Rubik,sans-serif" font-size="17" font-weight="700" fill="#16213e">GPU 1</text>
<text x="112" y="131" font-size="12.5" fill="#6b7280">shared</text>
<text x="112" y="196" font-family="Rubik,sans-serif" font-size="17" font-weight="700" fill="#16213e">GPU 2</text>
<text x="112" y="213" font-size="12.5" fill="#6b7280">shared</text>
</g>
<!-- Step 0: Gen 0 + Switch -->
<g>
<text x="264" y="68" text-anchor="middle" font-size="15.5" font-weight="600" fill="#1e4b85">θ<tspan dy="3.5" font-size="72%">0</tspan><tspan dy="-3.5">(x) → </tspan>y<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="144" y="82" width="240" height="68" rx="10" fill="#dbeafe" stroke="#3b73b9" stroke-width="2"/>
<text x="264" y="122" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#153a6b">Generate</text>
<rect x="144" y="164" width="240" height="68" rx="10" fill="#dbeafe" stroke="#3b73b9" stroke-width="2"/>
<text x="264" y="204" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#153a6b">Generate</text>
<rect x="392" y="82" width="54" height="68" rx="9" fill="url(#s24-sw)" stroke="#d97706" stroke-width="1.6"/>
<text x="419" y="121" text-anchor="middle" font-size="12.5" font-weight="600" fill="#92400e">Switch</text>
<rect x="392" y="164" width="54" height="68" rx="9" fill="url(#s24-sw)" stroke="#d97706" stroke-width="1.6"/>
<text x="419" y="203" text-anchor="middle" font-size="12.5" font-weight="600" fill="#92400e">Switch</text>
</g>
<!-- Step 1: Train 0 + Switch -->
<g class="fragment rl-svg-frag" data-colloquium-fragment="1">
<rect x="454" y="82" width="130" height="68" rx="10" fill="#fde8e8" stroke="#e8676a" stroke-width="2"/>
<text x="519" y="122" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#8f1d2c">Train</text>
<rect x="454" y="164" width="130" height="68" rx="10" fill="#fde8e8" stroke="#e8676a" stroke-width="2"/>
<text x="519" y="204" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#8f1d2c">Train</text>
<text x="519" y="261" text-anchor="middle" font-size="15.5" font-weight="600" fill="#b42336">∇<tspan dy="3.5" font-size="72%">θ<tspan dy="2" font-size="80%">0</tspan></tspan><tspan dy="-5.5"> → </tspan>θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="592" y="82" width="54" height="68" rx="9" fill="url(#s24-sw)" stroke="#d97706" stroke-width="1.6"/>
<text x="619" y="121" text-anchor="middle" font-size="12.5" font-weight="600" fill="#92400e">Switch</text>
<rect x="592" y="164" width="54" height="68" rx="9" fill="url(#s24-sw)" stroke="#d97706" stroke-width="1.6"/>
<text x="619" y="203" text-anchor="middle" font-size="12.5" font-weight="600" fill="#92400e">Switch</text>
</g>
<!-- Step 2: Gen 1 + Switch + Train 1 -->
<g class="fragment rl-svg-frag" data-colloquium-fragment="1">
<text x="774" y="68" text-anchor="middle" font-size="15.5" font-weight="600" fill="#1e4b85">θ<tspan dy="3.5" font-size="72%">1</tspan><tspan dy="-3.5">(x) → </tspan>y<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="654" y="82" width="240" height="68" rx="10" fill="#dbeafe" stroke="#3b73b9" stroke-width="2"/>
<text x="774" y="122" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#153a6b">Generate</text>
<rect x="654" y="164" width="240" height="68" rx="10" fill="#dbeafe" stroke="#3b73b9" stroke-width="2"/>
<text x="774" y="204" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#153a6b">Generate</text>
<rect x="902" y="82" width="54" height="68" rx="9" fill="url(#s24-sw)" stroke="#d97706" stroke-width="1.6"/>
<text x="929" y="121" text-anchor="middle" font-size="12.5" font-weight="600" fill="#92400e">Switch</text>
<rect x="902" y="164" width="54" height="68" rx="9" fill="url(#s24-sw)" stroke="#d97706" stroke-width="1.6"/>
<text x="929" y="203" text-anchor="middle" font-size="12.5" font-weight="600" fill="#92400e">Switch</text>
<rect x="964" y="82" width="126" height="68" rx="10" fill="#fde8e8" stroke="#e8676a" stroke-width="2"/>
<text x="1027" y="122" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#8f1d2c">Train</text>
<rect x="964" y="164" width="126" height="68" rx="10" fill="#fde8e8" stroke="#e8676a" stroke-width="2"/>
<text x="1027" y="204" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#8f1d2c">Train</text>
<text x="1027" y="261" text-anchor="middle" font-size="15.5" font-weight="600" fill="#b42336">∇<tspan dy="3.5" font-size="72%">θ<tspan dy="2" font-size="80%">1</tspan></tspan><tspan dy="-5.5"> → </tspan>θ<tspan dy="3.5" font-size="72%">2</tspan></text>
</g>
<!-- Time axis -->
<line x1="144" y1="308" x2="1052" y2="308" stroke="#94a3b8" stroke-width="2" marker-end="url(#s24-arr-gray)"/>
<text x="1064" y="313" font-size="13.5" fill="#6b7280">time</text>
</svg>
</div>

---

## Intermediate step: Separate GPUs, still on-policy

<!-- cite-right: noukhovitch2024asynchronous -->

Switching GPUs between training and inference carries meaningful fixed costs. What if we dedicate GPUs to each job while staying on-policy? **Clearly this is *not* an optimal end state.**

<div class="rl-svg-wrap">
<svg viewBox="0 0 1120 330" width="100%" class="rl-svg" role="img" aria-label="Split synchronous RL timeline: dedicated inference and training GPUs alternate active and idle">
<defs>
<pattern id="s25-sw" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#fef3c7"/>
<rect width="5" height="10" fill="#fde68a"/>
</pattern>
<pattern id="s25-idle" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#f8fafc"/>
<rect width="5" height="10" fill="#e5e7eb"/>
</pattern>
<marker id="s25-arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
</marker>
<marker id="s25-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#3b73b9"/>
</marker>
<marker id="s25-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
</marker>
<marker id="s25-arr-coral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#e8676a"/>
</marker>
</defs>
<!-- Legend -->
<g font-size="14" fill="#6b7280">
<rect x="798" y="7" width="15" height="15" rx="4" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.8"/>
<text x="820" y="19">Generate</text>
<rect x="910" y="7" width="15" height="15" rx="4" fill="#fde8e8" stroke="#e8676a" stroke-width="1.8"/>
<text x="932" y="19">Train</text>
<rect x="992" y="7" width="15" height="15" rx="4" fill="url(#s25-idle)" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="3,2"/>
<text x="1014" y="19">Idle</text>
</g>
<!-- Outer board -->
<rect x="10" y="34" width="1100" height="252" rx="16" fill="#f8fafc" stroke="#e5e7eb" stroke-width="1.6"/>
<line x1="126" y1="54" x2="126" y2="266" stroke="#e5e7eb" stroke-width="1.6"/>
<!-- Lane labels -->
<g text-anchor="end">
<text x="112" y="114" font-family="Rubik,sans-serif" font-size="17" font-weight="700" fill="#16213e">GPU 1</text>
<text x="112" y="131" font-size="12.5" fill="#6b7280">inference</text>
<text x="112" y="196" font-family="Rubik,sans-serif" font-size="17" font-weight="700" fill="#16213e">GPU 2</text>
<text x="112" y="213" font-size="12.5" fill="#6b7280">training</text>
</g>
<!-- Step 0: Slot 1 (Gen 0 / Idle) -->
<g>
<text x="244" y="68" text-anchor="middle" font-size="15.5" font-weight="600" fill="#1e4b85">θ<tspan dy="3.5" font-size="72%">0</tspan><tspan dy="-3.5">(x) → </tspan>y<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="144" y="82" width="200" height="68" rx="10" fill="#dbeafe" stroke="#3b73b9" stroke-width="2"/>
<text x="244" y="122" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#153a6b">Generate</text>
<rect x="144" y="164" width="200" height="68" rx="10" fill="url(#s25-idle)" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="6,4"/>
<text x="244" y="203" text-anchor="middle" font-size="14.5" font-style="italic" fill="#64748b">Idle</text>
</g>
<!-- Step 1: y0 handoff + Slot 2 (Idle / Train on y0) -->
<g class="fragment rl-svg-frag" data-colloquium-fragment="1">
<line x1="367" y1="86" x2="367" y2="226" stroke="#3b73b9" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#s25-arr-blue)"/>
<rect x="347" y="143" width="40" height="24" rx="12" fill="#eff6ff" stroke="#3b73b9" stroke-width="1.5"/>
<text x="367" y="159" text-anchor="middle" font-size="12" font-weight="700" fill="#1e4b85">y<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="390" y="82" width="200" height="68" rx="10" fill="url(#s25-idle)" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="6,4"/>
<text x="490" y="121" text-anchor="middle" font-size="14.5" font-style="italic" fill="#64748b">Idle</text>
<rect x="390" y="164" width="200" height="68" rx="10" fill="#fde8e8" stroke="#e8676a" stroke-width="2"/>
<text x="490" y="195" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#8f1d2c">Train</text>
<text x="490" y="215" text-anchor="middle" font-size="13" fill="#8f1d2c">on y<tspan dy="3.5" font-size="72%">0</tspan></text>
<text x="490" y="261" text-anchor="middle" font-size="15.5" font-weight="600" fill="#b42336">∇<tspan dy="3.5" font-size="72%">θ<tspan dy="2" font-size="80%">0</tspan></tspan><tspan dy="-5.5"> → </tspan>θ<tspan dy="3.5" font-size="72%">1</tspan></text>
</g>
<!-- Step 2: θ1 sync + Slot 3 + y1 handoff + Slot 4 -->
<g class="fragment rl-svg-frag" data-colloquium-fragment="1">
<line x1="613" y1="228" x2="613" y2="88" stroke="#d97706" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#s25-arr-amber)"/>
<rect x="593" y="143" width="40" height="24" rx="12" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
<text x="613" y="159" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<text x="736" y="68" text-anchor="middle" font-size="15.5" font-weight="600" fill="#1e4b85">θ<tspan dy="3.5" font-size="72%">1</tspan><tspan dy="-3.5">(x) → </tspan>y<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="636" y="82" width="200" height="68" rx="10" fill="#dbeafe" stroke="#3b73b9" stroke-width="2"/>
<text x="736" y="122" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#153a6b">Generate</text>
<rect x="636" y="164" width="200" height="68" rx="10" fill="url(#s25-idle)" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="6,4"/>
<text x="736" y="203" text-anchor="middle" font-size="14.5" font-style="italic" fill="#64748b">Idle</text>
<line x1="859" y1="86" x2="859" y2="226" stroke="#3b73b9" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#s25-arr-blue)"/>
<rect x="839" y="143" width="40" height="24" rx="12" fill="#eff6ff" stroke="#3b73b9" stroke-width="1.5"/>
<text x="859" y="159" text-anchor="middle" font-size="12" font-weight="700" fill="#1e4b85">y<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="882" y="82" width="200" height="68" rx="10" fill="url(#s25-idle)" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="6,4"/>
<text x="982" y="121" text-anchor="middle" font-size="14.5" font-style="italic" fill="#64748b">Idle</text>
<rect x="882" y="164" width="200" height="68" rx="10" fill="#fde8e8" stroke="#e8676a" stroke-width="2"/>
<text x="982" y="195" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#8f1d2c">Train</text>
<text x="982" y="215" text-anchor="middle" font-size="13" fill="#8f1d2c">on y<tspan dy="3.5" font-size="72%">1</tspan></text>
<text x="982" y="261" text-anchor="middle" font-size="15.5" font-weight="600" fill="#b42336">∇<tspan dy="3.5" font-size="72%">θ<tspan dy="2" font-size="80%">1</tspan></tspan><tspan dy="-5.5"> → </tspan>θ<tspan dy="3.5" font-size="72%">2</tspan></text>
</g>
<!-- Time axis -->
<line x1="144" y1="308" x2="1052" y2="308" stroke="#94a3b8" stroke-width="2" marker-end="url(#s25-arr-gray)"/>
<text x="1064" y="313" font-size="13.5" fill="#6b7280">time</text>
</svg>
</div>

---

## Asynchronous: Off-policy training

<!-- cite-right: noukhovitch2024asynchronous -->

The common solution is to run inference and training **simultaneously** on separate GPU groups. **The model used for generation is now 1–N steps behind the learner.**

<div class="rl-svg-wrap">
<svg viewBox="0 0 1120 340" width="100%" class="rl-svg" role="img" aria-label="Asynchronous off-policy RL timeline: actors and learners overlap with 1-step stale batches">
<defs>
<pattern id="s26-sw" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#fef3c7"/>
<rect width="5" height="10" fill="#fde68a"/>
</pattern>
<pattern id="s26-idle" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#f8fafc"/>
<rect width="5" height="10" fill="#e5e7eb"/>
</pattern>
<marker id="s26-arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
</marker>
<marker id="s26-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#3b73b9"/>
</marker>
<marker id="s26-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
</marker>
<marker id="s26-arr-coral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#e8676a"/>
</marker>
</defs>
<!-- Legend -->
<g font-size="14" fill="#6b7280">
<rect x="706" y="7" width="15" height="15" rx="4" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.8"/>
<text x="728" y="19">Generate</text>
<rect x="818" y="7" width="15" height="15" rx="4" fill="#fde8e8" stroke="#e8676a" stroke-width="1.8"/>
<text x="840" y="19">Train</text>
<line x1="904" y1="22" x2="904" y2="8" stroke="#d97706" stroke-width="2" stroke-dasharray="3,2" marker-end="url(#s26-arr-amber)"/>
<text x="916" y="19">Weight sync / stale</text>
</g>
<!-- Outer board -->
<rect x="10" y="34" width="1100" height="262" rx="16" fill="#f8fafc" stroke="#e5e7eb" stroke-width="1.6"/>
<line x1="126" y1="54" x2="126" y2="276" stroke="#e5e7eb" stroke-width="1.6"/>
<!-- Lane labels -->
<g text-anchor="end">
<text x="112" y="114" font-family="Rubik,sans-serif" font-size="17" font-weight="700" fill="#16213e">GPU 1</text>
<text x="112" y="131" font-size="12.5" fill="#6b7280">actors</text>
<text x="112" y="196" font-family="Rubik,sans-serif" font-size="17" font-weight="700" fill="#16213e">GPU 2</text>
<text x="112" y="213" font-size="12.5" fill="#6b7280">learners</text>
</g>
<!-- Step 0: Warmup -->
<g>
<text x="244" y="68" text-anchor="middle" font-size="15.5" font-weight="600" fill="#1e4b85">θ<tspan dy="3.5" font-size="72%">0</tspan><tspan dy="-3.5">(x) → </tspan>y<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="144" y="82" width="200" height="68" rx="10" fill="#dbeafe" stroke="#3b73b9" stroke-width="2"/>
<text x="244" y="122" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#153a6b">Generate</text>
<rect x="144" y="164" width="200" height="68" rx="10" fill="url(#s26-idle)" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="6,4"/>
<text x="244" y="203" text-anchor="middle" font-size="14.5" font-style="italic" fill="#64748b">Idle</text>
</g>
<!-- Step 1: First overlap (on-policy) -->
<g class="fragment rl-svg-frag" data-colloquium-fragment="1">
<line x1="367" y1="86" x2="367" y2="226" stroke="#3b73b9" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#s26-arr-blue)"/>
<rect x="347" y="143" width="40" height="24" rx="12" fill="#eff6ff" stroke="#3b73b9" stroke-width="1.5"/>
<text x="367" y="159" text-anchor="middle" font-size="12" font-weight="700" fill="#1e4b85">y<tspan dy="3.5" font-size="72%">0</tspan></text>
<text x="490" y="68" text-anchor="middle" font-size="15.5" font-weight="600" fill="#1e4b85">θ<tspan dy="3.5" font-size="72%">0</tspan><tspan dy="-3.5">(x) → </tspan>y<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="390" y="82" width="200" height="68" rx="10" fill="#dbeafe" stroke="#3b73b9" stroke-width="2"/>
<text x="490" y="122" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#153a6b">Generate</text>
<rect x="390" y="164" width="200" height="68" rx="10" fill="#fde8e8" stroke="#e8676a" stroke-width="2"/>
<text x="490" y="194" text-anchor="middle" font-family="Rubik,sans-serif" font-size="15.5" font-weight="600" fill="#8f1d2c">Train on y<tspan dy="3.5" font-size="72%">0</tspan></text>
<text x="490" y="215" text-anchor="middle" font-size="13" fill="#8f1d2c">θ<tspan dy="3.5" font-size="72%">0</tspan><tspan dy="-3.5"> → </tspan>θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="444" y="250" width="92" height="26" rx="13" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.3"/>
<text x="490" y="267" text-anchor="middle" font-size="12.5" font-weight="600" fill="#075985">on-policy</text>
</g>
<!-- Step 2: Steady state (1 step stale) -->
<g class="fragment rl-svg-frag" data-colloquium-fragment="1">
<line x1="613" y1="228" x2="613" y2="88" stroke="#d97706" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#s26-arr-amber)"/>
<rect x="593" y="143" width="40" height="24" rx="12" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
<text x="613" y="159" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<text x="736" y="68" text-anchor="middle" font-size="15.5" font-weight="600" fill="#1e4b85">θ<tspan dy="3.5" font-size="72%">1</tspan><tspan dy="-3.5">(x) → </tspan>y<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="636" y="82" width="200" height="68" rx="10" fill="#dbeafe" stroke="#3b73b9" stroke-width="2"/>
<text x="736" y="122" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#153a6b">Generate</text>
<rect x="636" y="164" width="200" height="68" rx="10" fill="#fde8e8" stroke="#d97706" stroke-width="2"/>
<text x="736" y="194" text-anchor="middle" font-family="Rubik,sans-serif" font-size="15.5" font-weight="600" fill="#8f1d2c">Train on y<tspan dy="3.5" font-size="72%">1</tspan></text>
<text x="736" y="215" text-anchor="middle" font-size="13" fill="#8f1d2c">θ<tspan dy="3.5" font-size="72%">1</tspan><tspan dy="-3.5"> → </tspan>θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="650" y="250" width="172" height="26" rx="13" fill="#fef3c7" stroke="#d97706" stroke-width="1.3"/>
<text x="736" y="267" text-anchor="middle" font-size="12.5" font-weight="600" fill="#92400e">1 step stale (y<tspan dy="3.5" font-size="72%">1</tspan><tspan dy="-3.5"> ~ </tspan>θ<tspan dy="3.5" font-size="72%">0</tspan><tspan dy="-3.5">)</tspan></text>
<line x1="859" y1="228" x2="859" y2="88" stroke="#d97706" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#s26-arr-amber)"/>
<rect x="839" y="143" width="40" height="24" rx="12" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
<text x="859" y="159" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<text x="982" y="68" text-anchor="middle" font-size="15.5" font-weight="600" fill="#1e4b85">θ<tspan dy="3.5" font-size="72%">2</tspan><tspan dy="-3.5">(x) → </tspan>y<tspan dy="3.5" font-size="72%">3</tspan></text>
<rect x="882" y="82" width="200" height="68" rx="10" fill="#dbeafe" stroke="#3b73b9" stroke-width="2"/>
<text x="982" y="122" text-anchor="middle" font-family="Rubik,sans-serif" font-size="16" font-weight="600" fill="#153a6b">Generate</text>
<rect x="882" y="164" width="200" height="68" rx="10" fill="#fde8e8" stroke="#d97706" stroke-width="2"/>
<text x="982" y="194" text-anchor="middle" font-family="Rubik,sans-serif" font-size="15.5" font-weight="600" fill="#8f1d2c">Train on y<tspan dy="3.5" font-size="72%">2</tspan></text>
<text x="982" y="215" text-anchor="middle" font-size="13" fill="#8f1d2c">θ<tspan dy="3.5" font-size="72%">2</tspan><tspan dy="-3.5"> → </tspan>θ<tspan dy="3.5" font-size="72%">3</tspan></text>
<rect x="896" y="250" width="172" height="26" rx="13" fill="#fef3c7" stroke="#d97706" stroke-width="1.3"/>
<text x="982" y="267" text-anchor="middle" font-size="12.5" font-weight="600" fill="#92400e">1 step stale (y<tspan dy="3.5" font-size="72%">2</tspan><tspan dy="-3.5"> ~ </tspan>θ<tspan dy="3.5" font-size="72%">1</tspan><tspan dy="-3.5">)</tspan></text>
</g>
<!-- Time axis -->
<line x1="144" y1="318" x2="1052" y2="318" stroke="#94a3b8" stroke-width="2" marker-end="url(#s26-arr-gray)"/>
<text x="1064" y="323" font-size="13.5" fill="#6b7280">time</text>
</svg>
</div>

---

<!-- columns: 42/58 -->
<!-- valign: center -->
## Synchronous vs. asynchronous training

<!-- cite-right: noukhovitch2024asynchronous -->

<div class="col-text-sm">

**Ideal / Theory (on-policy)**: generate → update → generate → update

Each batch of completions is scored and used for a short update window (one or a few epochs), then discarded.

**Reality (async)**: generation and training overlap on different GPU groups for better throughput. The model used for generation may be 1–N steps behind the training model.

**Tradeoff**: perfect on-policy is slow (GPUs idle during generation or training). Slight staleness (how off-policy the data is) is usually fine.

</div>

|||

<div class="rl-svg-wrap">
<svg viewBox="0 0 680 468" width="100%" class="rl-svg" role="img" aria-label="Comparison of colocated sync, split sync, and async off-policy RL over the same wall-clock window">
<defs>
<pattern id="s27-sw" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#fef3c7"/>
<rect width="5" height="10" fill="#fde68a"/>
</pattern>
<pattern id="s27-idle" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#f8fafc"/>
<rect width="5" height="10" fill="#e5e7eb"/>
</pattern>
<marker id="s27-arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
</marker>
<marker id="s27-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#3b73b9"/>
</marker>
<marker id="s27-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
</marker>
<marker id="s27-arr-coral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#e8676a"/>
</marker>
</defs>
<!-- Card 1: Colocated sync (y=4..148) -->
<rect x="4" y="4" width="672" height="142" rx="14" fill="#f8fafc" stroke="#e5e7eb" stroke-width="1.6"/>
<text x="20" y="32" font-family="Rubik,sans-serif" font-size="16.5" font-weight="700" fill="#16213e">1. Colocated sync</text>
<rect x="470" y="14" width="82" height="24" rx="12" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.2"/>
<text x="511" y="30" text-anchor="middle" font-size="11.5" font-weight="600" fill="#075985">On-policy</text>
<rect x="560" y="14" width="100" height="24" rx="12" fill="#fee2e2" stroke="#e8676a" stroke-width="1.2"/>
<text x="610" y="30" text-anchor="middle" font-size="11.5" font-weight="600" fill="#991b1b">Switch tax</text>
<text x="78" y="75" text-anchor="end" font-size="13" font-weight="600" fill="#6b7280">GPU 1</text>
<text x="78" y="117" text-anchor="end" font-size="13" font-weight="600" fill="#6b7280">GPU 2</text>
<!-- Colocated bars: gen 142, sw 28, tr 82, sw 28, gen 142, sw 28, tr 82 (gaps=6 -> total 568 inside 90..658) -->
<g font-size="12.5" font-weight="600" text-anchor="middle">
<!-- GPU 1 -->
<rect x="90" y="53" width="142" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="161" y="73" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="238" y="53" width="28" height="32" rx="6" fill="url(#s27-sw)" stroke="#d97706" stroke-width="1.2"/>
<rect x="272" y="53" width="82" height="32" rx="7" fill="#fde8e8" stroke="#e8676a" stroke-width="1.6"/>
<text x="313" y="73" fill="#8f1d2c">Train</text>
<rect x="360" y="53" width="28" height="32" rx="6" fill="url(#s27-sw)" stroke="#d97706" stroke-width="1.2"/>
<rect x="394" y="53" width="142" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="465" y="73" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="542" y="53" width="28" height="32" rx="6" fill="url(#s27-sw)" stroke="#d97706" stroke-width="1.2"/>
<rect x="576" y="53" width="82" height="32" rx="7" fill="#fde8e8" stroke="#e8676a" stroke-width="1.6"/>
<text x="617" y="73" fill="#8f1d2c">Train</text>
<!-- GPU 2 -->
<rect x="90" y="95" width="142" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="161" y="115" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="238" y="95" width="28" height="32" rx="6" fill="url(#s27-sw)" stroke="#d97706" stroke-width="1.2"/>
<rect x="272" y="95" width="82" height="32" rx="7" fill="#fde8e8" stroke="#e8676a" stroke-width="1.6"/>
<text x="313" y="115" fill="#8f1d2c">Train</text>
<rect x="360" y="95" width="28" height="32" rx="6" fill="url(#s27-sw)" stroke="#d97706" stroke-width="1.2"/>
<rect x="394" y="95" width="142" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="465" y="115" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="542" y="95" width="28" height="32" rx="6" fill="url(#s27-sw)" stroke="#d97706" stroke-width="1.2"/>
<rect x="576" y="95" width="82" height="32" rx="7" fill="#fde8e8" stroke="#e8676a" stroke-width="1.6"/>
<text x="617" y="115" fill="#8f1d2c">Train</text>
</g>
<!-- Card 2: Split sync (y=162..304) -->
<rect x="4" y="162" width="672" height="142" rx="14" fill="#f8fafc" stroke="#e5e7eb" stroke-width="1.6"/>
<text x="20" y="190" font-family="Rubik,sans-serif" font-size="16.5" font-weight="700" fill="#16213e">2. Split sync</text>
<rect x="470" y="172" width="82" height="24" rx="12" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.2"/>
<text x="511" y="188" text-anchor="middle" font-size="11.5" font-weight="600" fill="#075985">On-policy</text>
<rect x="560" y="172" width="100" height="24" rx="12" fill="#fee2e2" stroke="#e8676a" stroke-width="1.2"/>
<text x="610" y="188" text-anchor="middle" font-size="11.5" font-weight="600" fill="#991b1b">~50% idle</text>
<text x="78" y="233" text-anchor="end" font-size="13" font-weight="600" fill="#6b7280">Actors</text>
<text x="78" y="275" text-anchor="end" font-size="13" font-weight="600" fill="#6b7280">Learners</text>
<!-- 4 slots of w=136, gap=8 -> 568 inside 90..658 -->
<g font-size="12.5" font-weight="600" text-anchor="middle">
<rect x="90" y="211" width="136" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="158" y="231" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="234" y="211" width="136" height="32" rx="7" fill="url(#s27-idle)" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="5,3"/>
<text x="302" y="231" fill="#64748b" font-weight="500" font-style="italic">Idle</text>
<rect x="378" y="211" width="136" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="446" y="231" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="522" y="211" width="136" height="32" rx="7" fill="url(#s27-idle)" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="5,3"/>
<text x="590" y="231" fill="#64748b" font-weight="500" font-style="italic">Idle</text>
<rect x="90" y="253" width="136" height="32" rx="7" fill="url(#s27-idle)" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="5,3"/>
<text x="158" y="273" fill="#64748b" font-weight="500" font-style="italic">Idle</text>
<rect x="234" y="253" width="136" height="32" rx="7" fill="#fde8e8" stroke="#e8676a" stroke-width="1.6"/>
<text x="302" y="273" fill="#8f1d2c">Train (y<tspan dy="3.5" font-size="72%">0</tspan><tspan dy="-3.5">)</tspan></text>
<rect x="378" y="253" width="136" height="32" rx="7" fill="url(#s27-idle)" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="5,3"/>
<text x="446" y="273" fill="#64748b" font-weight="500" font-style="italic">Idle</text>
<rect x="522" y="253" width="136" height="32" rx="7" fill="#fde8e8" stroke="#e8676a" stroke-width="1.6"/>
<text x="590" y="273" fill="#8f1d2c">Train (y<tspan dy="3.5" font-size="72%">1</tspan><tspan dy="-3.5">)</tspan></text>
</g>
<!-- Card 3: Async off-policy (y=320..462) -->
<rect x="4" y="320" width="672" height="142" rx="14" fill="#fffafb" stroke="#e8676a" stroke-width="1.8"/>
<text x="20" y="348" font-family="Rubik,sans-serif" font-size="16.5" font-weight="700" fill="#16213e">3. Async off-policy</text>
<rect x="470" y="330" width="82" height="24" rx="12" fill="#fef3c7" stroke="#d97706" stroke-width="1.2"/>
<text x="511" y="346" text-anchor="middle" font-size="11.5" font-weight="600" fill="#92400e">1–N stale</text>
<rect x="560" y="330" width="100" height="24" rx="12" fill="#dcfce7" stroke="#16a34a" stroke-width="1.2"/>
<text x="610" y="346" text-anchor="middle" font-size="11.5" font-weight="600" fill="#166534">High util.</text>
<text x="78" y="391" text-anchor="end" font-size="13" font-weight="600" fill="#6b7280">Actors</text>
<text x="78" y="433" text-anchor="end" font-size="13" font-weight="600" fill="#6b7280">Learners</text>
<!-- 5 slots of w=106, gap=10 -> 570 inside 90..660; amber sync lines centered in gaps 317, 433, 549 -->
<g font-size="12.5" font-weight="600" text-anchor="middle">
<!-- Actors -->
<rect x="90" y="369" width="106" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="143" y="389" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="206" y="369" width="106" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="259" y="389" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="322" y="369" width="106" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="375" y="389" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="438" y="369" width="106" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="491" y="389" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="554" y="369" width="106" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="607" y="389" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">3</tspan></text>
<!-- Learners -->
<rect x="90" y="411" width="106" height="32" rx="7" fill="url(#s27-idle)" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="5,3"/>
<text x="143" y="431" fill="#64748b" font-weight="500" font-style="italic">Idle</text>
<rect x="206" y="411" width="106" height="32" rx="7" fill="#fde8e8" stroke="#e8676a" stroke-width="1.6"/>
<text x="259" y="431" fill="#8f1d2c">→ θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="322" y="411" width="106" height="32" rx="7" fill="#fde8e8" stroke="#d97706" stroke-width="1.6"/>
<text x="375" y="431" fill="#8f1d2c">→ θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="438" y="411" width="106" height="32" rx="7" fill="#fde8e8" stroke="#d97706" stroke-width="1.6"/>
<text x="491" y="431" fill="#8f1d2c">→ θ<tspan dy="3.5" font-size="72%">3</tspan></text>
<rect x="554" y="411" width="106" height="32" rx="7" fill="#fde8e8" stroke="#d97706" stroke-width="1.6"/>
<text x="607" y="431" fill="#8f1d2c">→ θ<tspan dy="3.5" font-size="72%">4</tspan></text>
<!-- Centered amber sync ticks in gaps -->
<line x1="317" y1="369" x2="317" y2="443" stroke="#d97706" stroke-width="2" stroke-dasharray="4,3"/>
<line x1="433" y1="369" x2="433" y2="443" stroke="#d97706" stroke-width="2" stroke-dasharray="4,3"/>
<line x1="549" y1="369" x2="549" y2="443" stroke="#d97706" stroke-width="2" stroke-dasharray="4,3"/>
</g>
</svg>
</div>

---

## Long-tail completions can dominate generation time (and cause more idle compute)

<!-- cite-right: teamolmo2025olmo3 -->

<div class="rl-svg-wrap">
<svg viewBox="0 0 1120 480" class="rl-svg" style="max-height:435px;width:auto;margin:0 auto;" role="img" aria-label="Zooming into one async generation block reveals static batching idle slots waiting on a long-tail straggler">
<defs>
<pattern id="s28-sw" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#fef3c7"/>
<rect width="5" height="10" fill="#fde68a"/>
</pattern>
<pattern id="s28-idle" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#f8fafc"/>
<rect width="5" height="10" fill="#e5e7eb"/>
</pattern>
<marker id="s28-arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
</marker>
<marker id="s28-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#3b73b9"/>
</marker>
<marker id="s28-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
</marker>
<marker id="s28-arr-coral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#e8676a"/>
</marker>
</defs>
<!-- Zoom cone connecting Gen θ1 (506..692, y=369) to top card (16..1104, y=292) -->
<polygon points="16,292 1104,292 692,366 506,366" fill="rgba(59, 115, 185, 0.08)"/>
<line x1="16" y1="292" x2="506" y2="354" stroke="#3b73b9" stroke-width="2" stroke-dasharray="6,4"/>
<line x1="1104" y1="292" x2="692" y2="354" stroke="#3b73b9" stroke-width="2" stroke-dasharray="6,4"/>
<!-- Top zoomed-in card -->
<rect x="10" y="6" width="1100" height="286" rx="16" fill="#ffffff" stroke="#3b73b9" stroke-width="2.2"/>
<text x="32" y="37" font-family="Rubik,sans-serif" font-size="17" font-weight="700" fill="#153a6b">Inside Gen θ<tspan dy="3.5" font-size="72%">1</tspan><tspan dy="-3.5"> — static batch of 5 sequences</tspan></text>
<!-- Card legend -->
<g font-size="13" fill="#6b7280">
<rect x="758" y="23" width="14" height="14" rx="3.5" fill="#fbcfe8" stroke="#db2777" stroke-width="1.4"/>
<text x="778" y="35">Prefill</text>
<rect x="832" y="23" width="14" height="14" rx="3.5" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.5"/>
<text x="852" y="35">Decoding</text>
<rect x="932" y="23" width="14" height="14" rx="3.5" fill="url(#s28-idle)" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="3,2"/>
<text x="952" y="35">Idle (slot blocked)</text>
</g>
<!-- 5 sequence rows -->
<text x="62" y="80" text-anchor="end" font-family="Rubik,sans-serif" font-size="14.5" font-weight="700" fill="#6b7280">S1</text>
<path d="M 79 58 H 104 V 92 H 79 Q 74 92 74 87 V 63 Q 74 58 79 58 Z" fill="#fbcfe8" stroke="#db2777" stroke-width="1.5"/>
<rect x="104" y="58" width="210" height="34" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.5"/>
<path d="M 314 58 H 351 Q 356 58 356 63 V 87 Q 356 92 351 92 H 314 Z" fill="#1e4b85"/>
<text x="335" y="79" text-anchor="middle" font-family="Rubik,sans-serif" font-size="11.5" font-weight="700" fill="#ffffff">EOS</text>
<rect x="362" y="58" width="722" height="34" rx="6" fill="url(#s28-idle)" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,3"/>
<text x="723.0" y="79" text-anchor="middle" font-size="12.5" font-style="italic" fill="#64748b">Idle — waiting for S4</text>
<text x="62" y="124" text-anchor="end" font-family="Rubik,sans-serif" font-size="14.5" font-weight="700" fill="#6b7280">S2</text>
<path d="M 79 102 H 104 V 136 H 79 Q 74 136 74 131 V 107 Q 74 102 79 102 Z" fill="#fbcfe8" stroke="#db2777" stroke-width="1.5"/>
<rect x="104" y="102" width="365" height="34" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.5"/>
<path d="M 469 102 H 506 Q 511 102 511 107 V 131 Q 511 136 506 136 H 469 Z" fill="#1e4b85"/>
<text x="490" y="123" text-anchor="middle" font-family="Rubik,sans-serif" font-size="11.5" font-weight="700" fill="#ffffff">EOS</text>
<rect x="517" y="102" width="567" height="34" rx="6" fill="url(#s28-idle)" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,3"/>
<text x="800.5" y="123" text-anchor="middle" font-size="12.5" font-style="italic" fill="#64748b">Idle — waiting for S4</text>
<text x="62" y="168" text-anchor="end" font-family="Rubik,sans-serif" font-size="14.5" font-weight="700" fill="#6b7280">S3</text>
<path d="M 79 146 H 104 V 180 H 79 Q 74 180 74 175 V 151 Q 74 146 79 146 Z" fill="#fbcfe8" stroke="#db2777" stroke-width="1.5"/>
<rect x="104" y="146" width="155" height="34" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.5"/>
<path d="M 259 146 H 296 Q 301 146 301 151 V 175 Q 301 180 296 180 H 259 Z" fill="#1e4b85"/>
<text x="280" y="167" text-anchor="middle" font-family="Rubik,sans-serif" font-size="11.5" font-weight="700" fill="#ffffff">EOS</text>
<rect x="307" y="146" width="777" height="34" rx="6" fill="url(#s28-idle)" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,3"/>
<text x="695.5" y="167" text-anchor="middle" font-size="12.5" font-style="italic" fill="#64748b">Idle — waiting for S4</text>
<text x="62" y="212" text-anchor="end" font-family="Rubik,sans-serif" font-size="14.5" font-weight="700" fill="#b42336">S4</text>
<path d="M 79 190 H 104 V 224 H 79 Q 74 224 74 219 V 195 Q 74 190 79 190 Z" fill="#fbcfe8" stroke="#db2777" stroke-width="1.5"/>
<rect x="104" y="190" width="938" height="34" fill="#bfdbfe" stroke="#1d4ed8" stroke-width="1.5"/>
<text x="116" y="212" font-size="13.5" font-weight="600" fill="#1e3a8a">Long-tail straggler (e.g., 32K tokens or 200 tool calls)</text>
<path d="M 1042 190 H 1079 Q 1084 190 1084 195 V 219 Q 1084 224 1079 224 H 1042 Z" fill="#b42336"/>
<text x="1063" y="211" text-anchor="middle" font-family="Rubik,sans-serif" font-size="11.5" font-weight="700" fill="#ffffff">EOS</text>
<text x="62" y="256" text-anchor="end" font-family="Rubik,sans-serif" font-size="14.5" font-weight="700" fill="#6b7280">S5</text>
<path d="M 79 234 H 104 V 268 H 79 Q 74 268 74 263 V 239 Q 74 234 79 234 Z" fill="#fbcfe8" stroke="#db2777" stroke-width="1.5"/>
<rect x="104" y="234" width="445" height="34" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.5"/>
<path d="M 549 234 H 586 Q 591 234 591 239 V 263 Q 591 268 586 268 H 549 Z" fill="#1e4b85"/>
<text x="570" y="255" text-anchor="middle" font-family="Rubik,sans-serif" font-size="11.5" font-weight="700" fill="#ffffff">EOS</text>
<rect x="597" y="234" width="487" height="34" rx="6" fill="url(#s28-idle)" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,3"/>
<text x="840.5" y="255" text-anchor="middle" font-size="12.5" font-style="italic" fill="#64748b">Idle — waiting for S4</text>
<!-- Batch barrier -->
<line x1="1086" y1="54" x2="1086" y2="272" stroke="#e8676a" stroke-width="2.2" stroke-dasharray="5,4"/>
<!-- Bottom async strip -->
<rect x="10" y="350" width="1100" height="124" rx="14" fill="#fffafb" stroke="#e8676a" stroke-width="1.8"/>
<text x="100" y="391" text-anchor="end" font-size="13.5" font-weight="600" fill="#6b7280">Actors</text>
<text x="100" y="431" text-anchor="end" font-size="13.5" font-weight="600" fill="#6b7280">Learners</text>
<text x="28" y="462" font-family="Rubik,sans-serif" font-size="13.5" font-weight="700" fill="#16213e">Async off-policy (from previous slide)</text>
<!-- Crisp blue bracket sitting right above Gen θ1 (506..692) -->
<path d="M 506 367 V 357 H 692 V 367" fill="none" stroke="#1d4ed8" stroke-width="2.4"/>
<!-- 5 bars: w=186, gap=10 -> x=114, 310, 506, 702, 898 -->
<g font-size="13" font-weight="600" text-anchor="middle">
<!-- Actors -->
<rect x="114" y="369" width="186" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="207" y="390" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="310" y="369" width="186" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="403" y="390" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="506" y="369" width="186" height="32" rx="7" fill="#bfdbfe" stroke="#1d4ed8" stroke-width="2.4"/>
<text x="599" y="390" fill="#1e3a8a">Gen θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="702" y="369" width="186" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="795" y="390" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="898" y="369" width="186" height="32" rx="7" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.6"/>
<text x="991" y="390" fill="#153a6b">Gen θ<tspan dy="3.5" font-size="72%">3</tspan></text>
<!-- Learners -->
<rect x="114" y="409" width="186" height="32" rx="7" fill="url(#s28-idle)" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="5,3"/>
<text x="207" y="430" fill="#64748b" font-weight="500" font-style="italic">Idle</text>
<rect x="310" y="409" width="186" height="32" rx="7" fill="#fde8e8" stroke="#e8676a" stroke-width="1.6"/>
<text x="403" y="430" fill="#8f1d2c">Train → θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="506" y="409" width="186" height="32" rx="7" fill="#fde8e8" stroke="#d97706" stroke-width="1.6"/>
<text x="599" y="430" fill="#8f1d2c">Train → θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="702" y="409" width="186" height="32" rx="7" fill="#fde8e8" stroke="#d97706" stroke-width="1.6"/>
<text x="795" y="430" fill="#8f1d2c">Train → θ<tspan dy="3.5" font-size="72%">3</tspan></text>
<rect x="898" y="409" width="186" height="32" rx="7" fill="#fde8e8" stroke="#d97706" stroke-width="1.6"/>
<text x="991" y="430" fill="#8f1d2c">Train → θ<tspan dy="3.5" font-size="72%">4</tspan></text>
<!-- Sync ticks cleanly centered in gaps (501, 697, 893) -->
<line x1="501" y1="369" x2="501" y2="441" stroke="#d97706" stroke-width="2" stroke-dasharray="4,3"/>
<line x1="697" y1="369" x2="697" y2="441" stroke="#d97706" stroke-width="2" stroke-dasharray="4,3"/>
<line x1="893" y1="369" x2="893" y2="441" stroke="#d97706" stroke-width="2" stroke-dasharray="4,3"/>
</g>
</svg>
</div>

---


<!-- columns: 45/55 -->
<!-- valign: center -->
## The long-tail generations cause idle GPUs

<!-- cite-right: teamolmo2025olmo3 -->

With **static batching**, each actor generates a whole batch and returns it only when the longest sequence finishes.

- Wasted compute is (max length − mean length) / max length.
- Olmo 3 at a 32K limit: mean generation length 14,628, so up to **54%** of compute would be wasted.
- Agentic RL is worse: one trajectory makes 2 tool calls, another makes 200. Tool calls add additional lag and complexity.

|||

![Static batching. Pink: prefill, green: decoding, dark green: EOS, grey: idle until the batch finishes.](assets/olmo3-static-batching.png)

---


<!-- columns: 45/55 -->
<!-- valign: center -->
## Solution: Update inference model weights on the fly

<!-- cite-right: teamolmo2025olmo3 -->

<div class="col-text-sm">

| Olmo 3 RL infrastructure | Tokens/s |
|---|---:|
| Olmo 2 baseline | 881 |
| + continuous batching | 975 |
| + better threading | 1,358 |
| + inflight updates | **2,949** |

**Continuous batching:** start a new prompt as soon as a sequence finishes.

**Inflight updates:** load new weights without pausing generation or dropping the KV cache. The biggest speedup, but tokens in one completion now come from different weights.

</div>

|||

![Continuous batching backfills finished rows immediately (S5–S7), so no slot sits idle.](assets/olmo3-continuous-batching.png)

---


<!-- columns: 62/38 -->
<!-- valign: center -->
## Inflight updates canonical reference: PipelineRL

The canonical reference for inflight weight updates is **PipelineRL** [@piche2025pipelinerl].

[arxiv.org/abs/2509.19128](https://arxiv.org/abs/2509.19128)

|||

![](assets/pipelinerl-paper-2025.png)

---

## Inflight updates in practice: Actors and learners out of sync

<!-- cite-right: piche2025pipelinerl -->

Generations are packed -- usually as tokens -- until the next RL step can be taken. After that step, the weights are synced. Hence, the name, asynchronous RL. Batches are continually filled by completions over time. Learning steps are taken once a full batch is created.

<div class="rl-svg-wrap">
<svg viewBox="0 0 1120 358" width="100%" class="rl-svg" role="img" aria-label="Inflight updates: continuous-batching actor slots pack rollouts like bricks while async learners broadcast weight updates mid-sequence">
<defs>
<pattern id="s32-idle" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#f8fafc"/>
<rect width="5" height="10" fill="#e5e7eb"/>
</pattern>
<marker id="s32-arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
</marker>
<marker id="s32-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
</marker>
<clipPath id="s32-b0"><rect x="124" y="72" width="404" height="30" rx="6"/></clipPath>
<clipPath id="s32-b1"><rect x="536" y="72" width="294" height="30" rx="6"/></clipPath>
<clipPath id="s32-b2"><rect x="838" y="72" width="252" height="30" rx="6"/></clipPath>
<clipPath id="s32-b3"><rect x="124" y="110" width="184" height="30" rx="6"/></clipPath>
<clipPath id="s32-b4"><rect x="316" y="110" width="706" height="30" rx="6"/></clipPath>
<clipPath id="s32-b5"><rect x="1030" y="110" width="60" height="30" rx="6"/></clipPath>
<clipPath id="s32-b6"><rect x="124" y="148" width="330" height="30" rx="6"/></clipPath>
<clipPath id="s32-b7"><rect x="462" y="148" width="298" height="30" rx="6"/></clipPath>
<clipPath id="s32-b8"><rect x="768" y="148" width="322" height="30" rx="6"/></clipPath>
<clipPath id="s32-b9"><rect x="124" y="186" width="134" height="30" rx="6"/></clipPath>
<clipPath id="s32-b10"><rect x="266" y="186" width="336" height="30" rx="6"/></clipPath>
<clipPath id="s32-b11"><rect x="610" y="186" width="358" height="30" rx="6"/></clipPath>
<clipPath id="s32-b12"><rect x="976" y="186" width="114" height="30" rx="6"/></clipPath>
</defs>
<!-- Legend (with proper dashed-arrow swatch for Inflight sync!) -->
<g font-size="13.5" fill="#6b7280">
<rect x="614" y="7" width="15" height="15" rx="4" fill="#dbeafe" stroke="#3b73b9" stroke-width="1.5"/>
<text x="635" y="19">θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="668" y="7" width="15" height="15" rx="4" fill="#bae6fd" stroke="#0284c7" stroke-width="1.5"/>
<text x="689" y="19">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="722" y="7" width="15" height="15" rx="4" fill="#c7d2fe" stroke="#4f46e5" stroke-width="1.5"/>
<text x="743" y="19">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="776" y="7" width="15" height="15" rx="4" fill="#ddd6fe" stroke="#7c3aed" stroke-width="1.5"/>
<text x="797" y="19">θ<tspan dy="3.5" font-size="72%">3</tspan></text>
<rect x="836" y="7" width="15" height="15" rx="4" fill="#fde8e8" stroke="#e8676a" stroke-width="1.6"/>
<text x="857" y="19">Train</text>
<line x1="922" y1="22" x2="922" y2="8" stroke="#d97706" stroke-width="2" stroke-dasharray="3,2" marker-end="url(#s32-arr-amber)"/>
<text x="933" y="19">Inflight weight sync</text>
</g>
<!-- Outer board -->
<rect x="10" y="34" width="1100" height="284" rx="16" fill="#f8fafc" stroke="#e5e7eb" stroke-width="1.6"/>
<line x1="110" y1="50" x2="110" y2="304" stroke="#e5e7eb" stroke-width="1.6"/>
<!-- Left labels -->
<g text-anchor="end">
<text x="98" y="61" font-family="Rubik,sans-serif" font-size="14.5" font-weight="700" fill="#16213e">Actors</text>
<text x="98" y="92" font-size="13" fill="#6b7280">Slot 1</text>
<text x="98" y="130" font-size="13" fill="#6b7280">Slot 2</text>
<text x="98" y="168" font-size="13" fill="#6b7280">Slot 3</text>
<text x="98" y="206" font-size="13" fill="#6b7280">Slot 4</text>
<text x="98" y="276" font-family="Rubik,sans-serif" font-size="15.5" font-weight="700" fill="#16213e">Learners</text>
<text x="98" y="293" font-size="12" fill="#6b7280">async</text>
</g>
<!-- Callout pill for Slot 2 multi-weight rollout -->
<rect x="316" y="43" width="384" height="22" rx="11" fill="#fff1f2" stroke="#e8676a" stroke-width="1.2"/>
<text x="508" y="58" text-anchor="middle" font-size="12" font-weight="600" fill="#991b1b">Slot 2 rollout spans θ<tspan dy="3.5" font-size="72%">0</tspan><tspan dy="-3.5"> → </tspan>θ<tspan dy="3.5" font-size="72%">1</tspan><tspan dy="-3.5"> → </tspan>θ<tspan dy="3.5" font-size="72%">2</tspan><tspan dy="-3.5"> → </tspan>θ<tspan dy="3.5" font-size="72%">3</tspan><tspan dy="-3.5"> (shared KV cache)</tspan></text>
<!-- Actor bricks -->
<g clip-path="url(#s32-b0)">
<rect x="124.0" y="72" width="272.0" height="30" fill="#dbeafe"/>
<text x="260.0" y="91.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e3a8a">θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="396.0" y="72" width="132.0" height="30" fill="#bae6fd"/>
<text x="462.0" y="91.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0c4a6e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
</g>
<rect x="124" y="72" width="404" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s32-b1)">
<rect x="536.0" y="72" width="126.0" height="30" fill="#bae6fd"/>
<text x="599.0" y="91.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0c4a6e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="662.0" y="72" width="168.0" height="30" fill="#c7d2fe"/>
<text x="746.0" y="91.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#312e81">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
</g>
<rect x="536" y="72" width="294" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s32-b2)">
<rect x="838.0" y="72" width="72.0" height="30" fill="#c7d2fe"/>
<text x="874.0" y="91.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#312e81">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="910.0" y="72" width="180.0" height="30" fill="#ddd6fe"/>
<text x="1000.0" y="91.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4c1d95">θ<tspan dy="3.5" font-size="72%">3</tspan></text>
</g>
<rect x="838" y="72" width="252" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s32-b3)">
<rect x="124.0" y="110" width="184.0" height="30" fill="#dbeafe"/>
<text x="216.0" y="129.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e3a8a">θ<tspan dy="3.5" font-size="72%">0</tspan></text>
</g>
<rect x="124" y="110" width="184" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s32-b4)">
<rect x="316.0" y="110" width="80.0" height="30" fill="#dbeafe"/>
<text x="356.0" y="129.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e3a8a">θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="396.0" y="110" width="266.0" height="30" fill="#bae6fd"/>
<text x="529.0" y="129.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0c4a6e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="662.0" y="110" width="248.0" height="30" fill="#c7d2fe"/>
<text x="786.0" y="129.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#312e81">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="910.0" y="110" width="112.0" height="30" fill="#ddd6fe"/>
<text x="966.0" y="129.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4c1d95">θ<tspan dy="3.5" font-size="72%">3</tspan></text>
</g>
<rect x="316" y="110" width="706" height="30" rx="6" fill="none" stroke="#b42336" stroke-width="2.2"/>
<g clip-path="url(#s32-b5)">
<rect x="1030.0" y="110" width="60.0" height="30" fill="#ddd6fe"/>
<text x="1060.0" y="129.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4c1d95">θ<tspan dy="3.5" font-size="72%">3</tspan></text>
</g>
<rect x="1030" y="110" width="60" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s32-b6)">
<rect x="124.0" y="148" width="272.0" height="30" fill="#dbeafe"/>
<text x="260.0" y="167.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e3a8a">θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="396.0" y="148" width="58.0" height="30" fill="#bae6fd"/>
<text x="425.0" y="167.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0c4a6e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
</g>
<rect x="124" y="148" width="330" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s32-b7)">
<rect x="462.0" y="148" width="200.0" height="30" fill="#bae6fd"/>
<text x="562.0" y="167.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0c4a6e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="662.0" y="148" width="98.0" height="30" fill="#c7d2fe"/>
<text x="711.0" y="167.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#312e81">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
</g>
<rect x="462" y="148" width="298" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s32-b8)">
<rect x="768.0" y="148" width="142.0" height="30" fill="#c7d2fe"/>
<text x="839.0" y="167.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#312e81">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="910.0" y="148" width="180.0" height="30" fill="#ddd6fe"/>
<text x="1000.0" y="167.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4c1d95">θ<tspan dy="3.5" font-size="72%">3</tspan></text>
</g>
<rect x="768" y="148" width="322" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s32-b9)">
<rect x="124.0" y="186" width="134.0" height="30" fill="#dbeafe"/>
<text x="191.0" y="205.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e3a8a">θ<tspan dy="3.5" font-size="72%">0</tspan></text>
</g>
<rect x="124" y="186" width="134" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s32-b10)">
<rect x="266.0" y="186" width="130.0" height="30" fill="#dbeafe"/>
<text x="331.0" y="205.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e3a8a">θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="396.0" y="186" width="206.0" height="30" fill="#bae6fd"/>
<text x="499.0" y="205.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0c4a6e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
</g>
<rect x="266" y="186" width="336" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s32-b11)">
<rect x="610.0" y="186" width="52.0" height="30" fill="#bae6fd"/>
<text x="636.0" y="205.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0c4a6e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="662.0" y="186" width="248.0" height="30" fill="#c7d2fe"/>
<text x="786.0" y="205.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#312e81">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="910.0" y="186" width="58.0" height="30" fill="#ddd6fe"/>
<text x="939.0" y="205.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4c1d95">θ<tspan dy="3.5" font-size="72%">3</tspan></text>
</g>
<rect x="610" y="186" width="358" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s32-b12)">
<rect x="976.0" y="186" width="114.0" height="30" fill="#ddd6fe"/>
<text x="1033.0" y="205.8" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4c1d95">θ<tspan dy="3.5" font-size="72%">3</tspan></text>
</g>
<rect x="976" y="186" width="114" height="30" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<!-- Learners row (y=258..302) -->
<g font-size="13.5" font-weight="600" text-anchor="middle">
<rect x="124" y="258" width="92" height="44" rx="8" fill="url(#s32-idle)" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,3"/>
<text x="170" y="285" fill="#64748b" font-weight="500" font-style="italic">Idle</text>
<rect x="224" y="258" width="166" height="44" rx="8" fill="#fde8e8" stroke="#e8676a" stroke-width="1.8"/>
<text x="307" y="285" font-family="Rubik,sans-serif" fill="#8f1d2c">Train → θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="402" y="258" width="254" height="44" rx="8" fill="#fde8e8" stroke="#e8676a" stroke-width="1.8"/>
<text x="529" y="285" font-family="Rubik,sans-serif" fill="#8f1d2c">Train → θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="668" y="258" width="236" height="44" rx="8" fill="#fde8e8" stroke="#e8676a" stroke-width="1.8"/>
<text x="786" y="285" font-family="Rubik,sans-serif" fill="#8f1d2c">Train → θ<tspan dy="3.5" font-size="72%">3</tspan></text>
<rect x="916" y="258" width="174" height="44" rx="8" fill="#fde8e8" stroke="#e8676a" stroke-width="1.8"/>
<text x="1003" y="285" font-family="Rubik,sans-serif" fill="#8f1d2c">Train → θ<tspan dy="3.5" font-size="72%">4</tspan></text>
</g>
<!-- Vertical inflight sync arrows cleanly centered in gaps (396, 662, 910) -->
<g>
<line x1="396" y1="302" x2="396" y2="70" stroke="#d97706" stroke-width="2" stroke-dasharray="5,3" marker-end="url(#s32-arr-amber)"/>
<rect x="374" y="226" width="44" height="24" rx="12" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
<text x="396" y="242" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<line x1="662" y1="302" x2="662" y2="70" stroke="#d97706" stroke-width="2" stroke-dasharray="5,3" marker-end="url(#s32-arr-amber)"/>
<rect x="640" y="226" width="44" height="24" rx="12" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
<text x="662" y="242" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<line x1="910" y1="302" x2="910" y2="70" stroke="#d97706" stroke-width="2" stroke-dasharray="5,3" marker-end="url(#s32-arr-amber)"/>
<rect x="888" y="226" width="44" height="24" rx="12" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
<text x="910" y="242" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">θ<tspan dy="3.5" font-size="72%">3</tspan></text>
</g>
<!-- Time axis -->
<line x1="124" y1="338" x2="1052" y2="338" stroke="#94a3b8" stroke-width="2" marker-end="url(#s32-arr-gray)"/>
<text x="1064" y="343" font-size="13.5" fill="#6b7280">time</text>
</svg>
</div>

---

## One training step in code

```python
# 1. Sample completions on the inference engine (pseudocode)
#    Optional: keep the sampler's per-token log-probs (no gradients)
input_ids, completion_mask, sampler_logprobs = sampler.generate(prompts, n=G)

# 2. Score them, then center within each group
rewards = verifier(prompts, input_ids)                  # (B*G,)
advantages = group_center(rewards, G)                   # (B*G,)

# 3. Recompute log-probs on the trainer, this time with gradients
logits = model(input_ids).logits[:, :-1, :]
token_logprobs = logits.log_softmax(-1).gather(
    -1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
seq_logprobs = (token_logprobs * completion_mask[:, 1:]).sum(-1)

# 4. Update, then sync the new weights back to the sampler
(-(advantages * seq_logprobs).mean()).backward()
optimizer.step()
sampler.load_weights(model)
```

---

## The inference → training handoff

<div class="rl-svg-wrap rl-svg-wrap--anchor">
<svg viewBox="0 0 1120 132" width="100%" class="rl-svg" role="img" aria-label="Inflight async timeline pinpointing rollout handoff 1 into a new training step and weight sync 2 back to actors">
<defs>
<pattern id="s34-idle" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
<rect width="10" height="10" fill="#f8fafc"/>
<rect width="5" height="10" fill="#e5e7eb"/>
</pattern>
<marker id="s34-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>
</marker>
<marker id="s34-arr-coral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#e8676a"/>
</marker>
<clipPath id="s34-a0"><rect x="104" y="16" width="334" height="22" rx="6"/></clipPath>
<clipPath id="s34-a1"><rect x="446" y="16" width="424" height="22" rx="6"/></clipPath>
<clipPath id="s34-a2"><rect x="878" y="16" width="218" height="22" rx="6"/></clipPath>
<clipPath id="s34-a3"><rect x="104" y="42" width="152" height="22" rx="6"/></clipPath>
<clipPath id="s34-a4"><rect x="264" y="42" width="710" height="22" rx="6"/></clipPath>
<clipPath id="s34-a5"><rect x="982" y="42" width="114" height="22" rx="6"/></clipPath>
</defs>
<rect x="4" y="4" width="1112" height="124" rx="14" fill="#f8fafc" stroke="#e5e7eb" stroke-width="1.6"/>
<line x1="92" y1="16" x2="92" y2="116" stroke="#e5e7eb" stroke-width="1.5"/>
<text x="80" y="44" text-anchor="end" font-family="Rubik,sans-serif" font-size="14" font-weight="700" fill="#16213e">Actors</text>
<text x="80" y="109" text-anchor="end" font-family="Rubik,sans-serif" font-size="14" font-weight="700" fill="#16213e">Learners</text>
<!-- Actor bricks -->
<g clip-path="url(#s34-a0)">
<rect x="104.0" y="16" width="258.0" height="22" fill="#dbeafe"/>
<text x="233.0" y="30.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e3a8a">θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="362.0" y="16" width="76.0" height="22" fill="#bae6fd"/>
<text x="400.0" y="30.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0c4a6e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
</g>
<rect x="104" y="16" width="334" height="22" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s34-a1)">
<rect x="446.0" y="16" width="288.0" height="22" fill="#bae6fd"/>
<text x="590.0" y="30.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0c4a6e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="734.0" y="16" width="136.0" height="22" fill="#c7d2fe"/>
<text x="802.0" y="30.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#312e81">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
</g>
<rect x="446" y="16" width="424" height="22" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s34-a2)">
<rect x="878.0" y="16" width="138.0" height="22" fill="#c7d2fe"/>
<text x="947.0" y="30.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#312e81">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="1016.0" y="16" width="80.0" height="22" fill="#ddd6fe"/>
<text x="1056.0" y="30.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4c1d95">θ<tspan dy="3.5" font-size="72%">3</tspan></text>
</g>
<rect x="878" y="16" width="218" height="22" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s34-a3)">
<rect x="104.0" y="42" width="152.0" height="22" fill="#dbeafe"/>
<text x="180.0" y="56.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e3a8a">θ<tspan dy="3.5" font-size="72%">0</tspan></text>
</g>
<rect x="104" y="42" width="152" height="22" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s34-a4)">
<rect x="264.0" y="42" width="98.0" height="22" fill="#dbeafe"/>
<text x="313.0" y="56.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e3a8a">θ<tspan dy="3.5" font-size="72%">0</tspan></text>
<rect x="362.0" y="42" width="372.0" height="22" fill="#bae6fd"/>
<text x="548.0" y="56.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0c4a6e">θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="734.0" y="42" width="240.0" height="22" fill="#c7d2fe"/>
<text x="854.0" y="56.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#312e81">θ<tspan dy="3.5" font-size="72%">2</tspan></text>
</g>
<rect x="264" y="42" width="710" height="22" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<g clip-path="url(#s34-a5)">
<rect x="982.0" y="42" width="34.0" height="22" fill="#c7d2fe"/>
<rect x="1016.0" y="42" width="80.0" height="22" fill="#ddd6fe"/>
<text x="1056.0" y="56.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4c1d95">θ<tspan dy="3.5" font-size="72%">3</tspan></text>
</g>
<rect x="982" y="42" width="114" height="22" rx="6" fill="none" stroke="#335c91" stroke-width="1.4"/>
<!-- Subtle sync lines at θ1 (362) and θ3 (1016) -->
<line x1="362" y1="118" x2="362" y2="16" stroke="#d97706" stroke-width="1.5" stroke-dasharray="4,3" opacity="0.55"/>
<line x1="1016" y1="118" x2="1016" y2="16" stroke="#d97706" stroke-width="1.5" stroke-dasharray="4,3" opacity="0.55"/>
<!-- Learners row (y=90..118) -->
<g font-size="13" font-weight="600" text-anchor="middle">
<rect x="104" y="90" width="60" height="28" rx="6" fill="url(#s34-idle)" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="4,3"/>
<rect x="172" y="90" width="184" height="28" rx="6" fill="#fde8e8" stroke="#e8676a" stroke-width="1.5"/>
<text x="264" y="109" font-family="Rubik,sans-serif" fill="#8f1d2c">Train → θ<tspan dy="3.5" font-size="72%">1</tspan></text>
<rect x="448" y="90" width="280" height="28" rx="6" fill="#fde8e8" stroke="#e8676a" stroke-width="2.2"/>
<text x="588" y="109" font-family="Rubik,sans-serif" fill="#8f1d2c">New step: Train → θ<tspan dy="3.5" font-size="72%">2</tspan></text>
<rect x="742" y="90" width="268" height="28" rx="6" fill="#fde8e8" stroke="#e8676a" stroke-width="1.5"/>
<text x="876" y="109" font-family="Rubik,sans-serif" fill="#8f1d2c">Train → θ<tspan dy="3.5" font-size="72%">3</tspan></text>
<rect x="1024" y="90" width="72" height="28" rx="6" fill="#fde8e8" stroke="#e8676a" stroke-width="1.5"/>
</g>
<!-- Pin 1: Rollouts enter New step (x=442, arrow down) -->
<line x1="442" y1="16" x2="442" y2="85" stroke="#1d4ed8" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#s34-arr-blue)"/>
<rect x="401" y="67" width="82" height="20" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.4"/>
<circle cx="412" cy="77" r="7.5" fill="#1d4ed8"/>
<text x="412" y="81" text-anchor="middle" font-family="Rubik,sans-serif" font-size="10.5" font-weight="700" fill="#ffffff">1</text>
<text x="424" y="81" font-size="11.5" font-weight="700" fill="#1e3a8a">rollouts</text>
<!-- Pin 2: Weight sync θ2 up to Actors (x=734, arrow up) -->
<line x1="734" y1="118" x2="734" y2="21" stroke="#e8676a" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#s34-arr-coral)"/>
<rect x="692" y="67" width="84" height="20" rx="10" fill="#fff1f2" stroke="#e8676a" stroke-width="1.4"/>
<circle cx="703" cy="77" r="7.5" fill="#e8676a"/>
<text x="703" y="81" text-anchor="middle" font-family="Rubik,sans-serif" font-size="10.5" font-weight="700" fill="#ffffff">2</text>
<text x="715" y="81" font-size="11.5" font-weight="700" fill="#991b1b">sync θ<tspan dy="3.5" font-size="72%">2</tspan></text>
</svg>
</div>

<div class="handoff-grid">
<div class="handoff-box">
<h3>Inference GPUs</h3>
<p class="handoff-sub">vLLM / SGLang &middot; sampler <span class="math inline">q</span></p>
<ul>
<li>Decodes completions under <code>no_grad</code> with a paged KV cache</li>
<li>Discards activations — cannot run backprop</li>
<li>Optionally records scalar <span class="math inline">\log q(a_t)</span> (or top-<span class="math inline">k</span>) alongside tokens</li>
</ul>
</div>

<div class="handoff-arrows">
<div class="handoff-arrow">
<div class="arrow-glyph"><span class="handoff-badge handoff-badge--1">1</span> ⟶</div>
<strong>tokens + rewards</strong><br>
+ optional <span class="math inline">\log q</span><br>
<small>(never activations)</small>
</div>
<div class="handoff-arrow handoff-arrow--back">
<div class="arrow-glyph"><span class="handoff-badge handoff-badge--2">2</span> ⟵</div>
<strong>updated weights <span class="math inline">\theta</span></strong><br>
<small>(periodic / inflight NCCL)</small>
</div>
</div>

<div class="handoff-box handoff-box--train">
<h3>Training GPUs</h3>
<p class="handoff-sub">FSDP / Megatron &middot; learner <span class="math inline">p_\theta</span></p>
<ul>
<li>Runs a full <strong>forward pass</strong> over each completion to <strong>recompute <span class="math inline">\log p_\theta(a_t)</span></strong> with autograd</li>
<li>Rebuilds activations needed for backprop</li>
<li>Compares <span class="math inline">\log p_\theta</span> vs. handed-off <span class="math inline">\log q</span> for off-policy corrections</li>
</ul>
</div>
</div>

<div class="handoff-takeaway">
<strong>Two choices in async RL:</strong> (1) <em>Recompute only</em> — simplest, ships only token IDs + rewards, but leaves the trainer blind to staleness and engine drift. (2) <em>Handoff <span class="math inline">\log q</span> + recompute <span class="math inline">\log p_\theta</span></em> — small extra payload per token, but gives the exact sampling probabilities needed for TIS/MIS and score centering.
</div>

---

<!-- columns: 46/54 -->
<!-- valign: center -->
## Same weights, but different numerics

<!-- footnote-right: [He, Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) · [Wang](https://yichuan-w.github.io/asset/talks/rl-reinforce-to-score-centering.html#11) -->

Recall: RL runs on **two engines**: the trainer (TorchTitan / Megatron / FSDP) recomputes $\log p$, while the sampler (vLLM / SGLang) reports $\log q$ (more notation later).

- Even with the **same weights** and the **same tokens**, $\log p$ and $\log q$ still disagree.
- **Why small errors hurt:** the ratio in the policy-gradient $p/q = \exp(\log p - \log q)$ amplifies log-prob gaps exponentially (a $0.1$ gap is $\sim 10\%$ in $p/q$, half of PPO's $\pm 0.2$ clip), and in MoE models small logit shifts can flip expert routing.

|||

**Why the same weights produce different probs:**

<div class="mismatch-stack">
<div class="mismatch-card">
<div class="mismatch-card-head"><span class="mismatch-num">3</span><strong>Separate engines</strong></div>
<p>Trainer and sampler are different codebases — different parallelism, precision, and paged KV cache.</p>
</div>
<div class="mismatch-card">
<div class="mismatch-card-head"><span class="mismatch-num">2</span><strong>Batch-dependent kernels</strong></div>
<p>GPU kernels choose reduction order from batch shape (decode batch vs. packed training batch).</p>
</div>
<div class="mismatch-card">
<div class="mismatch-card-head"><span class="mismatch-num">1</span><strong>Non-associative floating point</strong></div>
<p>Addition depends on order: <code>(a + b) + c ≠ a + (b + c)</code> in BF16 / FP16.</p>
</div>
<div class="mismatch-note">Read bottom → top: each layer feeds the next.</div>
</div>

---

## Defining the training-inference mismatch

At one position, with prompt $x$ and prefix $a_{<t}$, each system defines a next-token distribution:

$$
\begin{aligned}
p_v &= \pi_{\theta}^{\text{train}}(v \mid x, a_{<t}) && \text{learner: current weights, training engine} \\
q_v &= \pi_{\tilde{\theta}}^{\text{infer}}(v \mid x, a_{<t}) && \text{sampler: synced weights, inference engine}
\end{aligned}
$$

**Training-inference mismatch** (TIM) is when $q \neq p$. There are two independent sources:

- **Staleness:** $\tilde{\theta} \neq \theta$, because the weights have moved since the last sync (on the trainer side).
- **Numerics:** $\pi^{\text{infer}} \neq \pi^{\text{train}}$, because of different kernels, precision, parallelism, or a quantized KV cache (the cached attention keys and values for the prefix, stored in fewer bits) — even when $\tilde{\theta} = \theta$. See [Yao et al.](https://fengyao.notion.site/off-policy-rl) and [@marek2026score].


---

## Train-Inference-Mismatch (TIM) can collapse training

<!-- cite-right: marek2026score -->

<!-- img-align: center -->

![Qwen3-30B-A3B-Base trained with RL on math, with the sampler quantized more and more heavily from left to right. W/A is weights and activations; KV is the KV cache. With an FP8 sampler, plain policy gradient (PG) trains stably. With an FP4 KV cache, PG collapses within 200 steps. With INT8 weights and an INT4 KV cache, score centering (SC) reaches 30% accuracy, TIS 12%, and every other method ends below 5%.](assets/score-centering-30b-quantization.png)

---

## Visualizing the mismatch

<!-- cite-right: minimax2025minimax_m1 -->

<!-- img-align: center -->

![Training vs. inference probability for the same tokens in MiniMax-M1, before and after a fix. Agreement improves, but the two systems still differ.](assets/minimax-m1-logprob-mismatch.png)

---

## The LM head fp32 fix

<!-- cite-right: minimax2025minimax_m1 -->

<div style="display:flex;justify-content:center;align-items:center;margin-top:0.2em;">
<svg viewBox="0 0 1000 500" width="100%" style="max-width:980px;height:auto;font-family:Poppins,sans-serif;" role="img" aria-label="MiniMax-M1 architecture diagram highlighting the Linear output layer (LM head) upgraded from BF16 to FP32">
  <defs>
    <marker id="mm-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e293b"/>
    </marker>
    <marker id="mm-arr-coral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#e8676a"/>
    </marker>
  </defs>

  <!-- Outer model container (Raschka style) -->
  <rect x="108" y="36" width="352" height="410" rx="26" fill="#eef0f4" stroke="#1e293b" stroke-width="2"/>
  <text x="284" y="22" text-anchor="middle" font-family="Rubik,sans-serif" font-size="17" font-weight="700" fill="#16213e">MiniMax-M1 (456B · 45.9B active)</text>

  <!-- Top output arrow -->
  <line x1="284" y1="56" x2="284" y2="34" stroke="#1e293b" stroke-width="2" marker-end="url(#mm-arr)"/>

  <!-- LM Head (MODIFIED) -->
  <rect x="164" y="56" width="240" height="40" rx="10" fill="#fde8e8" stroke="#e8676a" stroke-width="3"/>
  <text x="284" y="81" text-anchor="middle" font-family="Rubik,sans-serif" font-size="15" font-weight="700" fill="#8f1d2c">Linear output layer (LM head)</text>

  <!-- Arrow Final RMSNorm -> LM head -->
  <line x1="284" y1="116" x2="284" y2="101" stroke="#1e293b" stroke-width="2" marker-end="url(#mm-arr)"/>

  <!-- Final RMSNorm -->
  <rect x="196" y="116" width="176" height="30" rx="8" fill="#ffffff" stroke="#1e293b" stroke-width="1.8"/>
  <text x="284" y="136" text-anchor="middle" font-size="13" font-weight="500" fill="#1e293b">Final RMSNorm</text>

  <!-- 80x Transformer Block (Raschka coral/rose block) -->
  <rect x="148" y="162" width="272" height="220" rx="20" fill="#f7d9dc" stroke="#1e293b" stroke-width="1.8"/>
  <text x="96" y="274" text-anchor="end" font-family="Rubik,sans-serif" font-size="20" font-weight="700" fill="#d64550">80 ×</text>
  <text x="96" y="293" text-anchor="end" font-size="11" fill="#6b7280">7:1 hybrid</text>

  <!-- Arrow block top -> Final RMSNorm -->
  <line x1="284" y1="182" x2="284" y2="151" stroke="#1e293b" stroke-width="2" marker-end="url(#mm-arr)"/>

  <!-- Upper Residual (+) -->
  <circle cx="284" cy="184" r="10" fill="#ffffff" stroke="#1e293b" stroke-width="1.8"/>
  <text x="284" y="189" text-anchor="middle" font-size="15" font-weight="700" fill="#1e293b">+</text>

  <!-- MoE block -->
  <line x1="284" y1="210" x2="284" y2="198" stroke="#1e293b" stroke-width="1.8" marker-end="url(#mm-arr)"/>
  <rect x="188" y="210" width="192" height="30" rx="8" fill="#e2e8f0" stroke="#1e293b" stroke-width="1.6"/>
  <text x="284" y="230" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">MoE (32 experts, top-2)</text>

  <!-- RMSNorm 2 -->
  <line x1="284" y1="254" x2="284" y2="244" stroke="#1e293b" stroke-width="1.8" marker-end="url(#mm-arr)"/>
  <rect x="214" y="254" width="140" height="24" rx="7" fill="#ffffff" stroke="#1e293b" stroke-width="1.5"/>
  <text x="284" y="270" text-anchor="middle" font-size="11.5" fill="#1e293b">RMSNorm 2</text>

  <!-- Upper skip connection -->
  <path d="M 284 287 L 398 287 L 398 184 L 298 184" fill="none" stroke="#1e293b" stroke-width="1.6" marker-end="url(#mm-arr)"/>

  <!-- Lower Residual (+) -->
  <line x1="284" y1="289" x2="284" y2="282" stroke="#1e293b" stroke-width="1.8"/>
  <circle cx="284" cy="293" r="10" fill="#ffffff" stroke="#1e293b" stroke-width="1.8"/>
  <text x="284" y="298" text-anchor="middle" font-size="15" font-weight="700" fill="#1e293b">+</text>

  <!-- Attention block -->
  <line x1="284" y1="315" x2="284" y2="307" stroke="#1e293b" stroke-width="1.8" marker-end="url(#mm-arr)"/>
  <rect x="176" y="315" width="216" height="28" rx="8" fill="#475569" stroke="#1e293b" stroke-width="1.6"/>
  <text x="284" y="333" text-anchor="middle" font-size="12" font-weight="600" fill="#ffffff">Lightning / Softmax Attention</text>

  <!-- RMSNorm 1 -->
  <line x1="284" y1="354" x2="284" y2="347" stroke="#1e293b" stroke-width="1.8" marker-end="url(#mm-arr)"/>
  <rect x="214" y="354" width="140" height="20" rx="6" fill="#ffffff" stroke="#1e293b" stroke-width="1.5"/>
  <text x="284" y="368" text-anchor="middle" font-size="11" fill="#1e293b">RMSNorm 1</text>

  <!-- Lower skip connection -->
  <path d="M 284 389 L 398 389 L 398 293 L 298 293" fill="none" stroke="#1e293b" stroke-width="1.6" marker-end="url(#mm-arr)"/>

  <!-- Token embedding -->
  <line x1="284" y1="396" x2="284" y2="378" stroke="#1e293b" stroke-width="2" marker-end="url(#mm-arr)"/>
  <rect x="184" y="396" width="200" height="32" rx="8" fill="#ffffff" stroke="#1e293b" stroke-width="1.8"/>
  <text x="284" y="417" text-anchor="middle" font-size="13" font-weight="500" fill="#1e293b">Token embedding layer</text>

  <!-- Input tokens -->
  <line x1="284" y1="464" x2="284" y2="433" stroke="#1e293b" stroke-width="2" marker-end="url(#mm-arr)"/>
  <rect x="214" y="464" width="140" height="28" rx="7" fill="#ffffff" stroke="#1e293b" stroke-width="1.6"/>
  <text x="284" y="482" text-anchor="middle" font-size="12.5" fill="#1e293b">Tokenized text</text>

  <!-- Pointer arrow from callout to LM head (flush at source, slight gap at target) -->
  <line x1="530" y1="76" x2="413" y2="76" stroke="#e8676a" stroke-width="3" marker-end="url(#mm-arr-coral)"/>

  <!-- Minimal callout card -->
  <rect x="530" y="36" width="430" height="186" rx="14" fill="#ffffff" stroke="#e8676a" stroke-width="2"/>
  <text x="556" y="72" font-family="Rubik,sans-serif" font-size="22" font-weight="700" fill="#8f1d2c">LM head: BF16 → FP32</text>
  <text x="556" y="104" font-size="14.5" fill="#1e293b">Large activation magnitudes before the</text>
  <text x="556" y="125" font-size="14.5" fill="#1e293b">200K-vocab projection amplified BF16</text>
  <text x="556" y="146" font-size="14.5" fill="#1e293b">rounding differences across engines.</text>

  <!-- Compact metric pills inside card -->
  <rect x="556" y="166" width="198" height="32" rx="16" fill="#fde8e8" stroke="#e8676a" stroke-width="1.5"/>
  <text x="655" y="187" text-anchor="middle" font-family="Rubik,sans-serif" font-size="13.5" font-weight="700" fill="#8f1d2c">Corr: 0.987 → 0.997</text>

  <rect x="766" y="166" width="168" height="32" rx="16" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="850" y="187" text-anchor="middle" font-size="13" font-weight="600" fill="#334155">1 layer / 80 total</text>

  <!-- Subtle note pointing to untouched backbone -->
  <line x1="530" y1="286" x2="430" y2="286" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5,4"/>
  <text x="546" y="280" font-size="14" font-weight="600" fill="#475569">80 transformer layers stay BF16</text>
  <text x="546" y="302" font-size="13" fill="#64748b">Cheap fix — but small mismatch still remains.</text>
</svg>
</div>

---

## What async training actually estimates

The gradient we want samples from the learner:

$$\nabla_\theta J(\theta) = \mathbb{E}_{a \sim p_\theta}\left[ A \sum_{t=1}^{T} \nabla_\theta \log p_\theta(a_t \mid x, a_{<t}) \right]$$

<!-- step -->

The gradient we compute samples from the sampler, but differentiates through the learner:

$$\hat{g} = \mathbb{E}_{a \sim q}\left[ A \sum_{t=1}^{T} \nabla_\theta \log p_\theta(a_t \mid x, a_{<t}) \right]$$

These differ whenever $q \neq p$, and the gap has two parts: the tokens are drawn from the wrong distribution, and so are the prefixes they follow.

---

## The classical fix: Importance sampling

When you want an expectation under $p$ but only have samples from $q$, multiply each sample by $p/q$:

$$\mathbb{E}_{a \sim p}[f(a)] = \sum_a p(a)\,f(a) = \sum_a q(a)\,\frac{p(a)}{q(a)}\,f(a) = \mathbb{E}_{a \sim q}\!\left[\frac{p(a)}{q(a)}\,f(a)\right]$$

Up-weight completions $p$ prefers ($p > q$) and down-weight ones $q$ over-sampled ($p < q$) — the same ratio behind PPO/GRPO's $\pi_\theta/\pi_{\text{old}}$ (needs $q > 0$ wherever $p > 0$).

<!-- step -->

For policy gradients, the sequence ratio recovers $\nabla_\theta J(\theta)$ **in expectation** [@marek2026score]:

$$\begin{aligned}
\nabla_\theta J(\theta) &= \mathbb{E}_{a \sim q}\left[ w(a) \, A \sum_{t=1}^{T} \nabla_\theta \log p_\theta(a_t \mid x, a_{<t}) \right] \\
w(a) &= \frac{p_\theta(a \mid x)}{q(a \mid x)} = \prod_{t=1}^{T} \frac{p_\theta(a_t \mid x, a_{<t})}{q(a_t \mid x, a_{<t})}
\end{aligned}$$

---

## Why exact importance sampling breaks on LLMs

Exact in expectation does **not** mean usable on a finite batch:

- **IS adds variance whenever $q \neq p$:** weights average to $1$, so any mismatch pushes most weights below $1$ and rare ones far above $1$, shrinking the effective batch size.
- **Variance explodes exponentially with sequence length $T$:** multiplying $T$ token ratios compounds even tiny per-token mismatch variance $\sigma^2$:

$$\mathbb{E}_q[w(a)^2] \approx (1 + \sigma^2)^T \qquad (\sigma^2 = 0.005 \;\Rightarrow\; 1.65\text{ at }T=100,\;\; 4.6 \times 10^8\text{ at }T=4{,}000)$$

Because $\mathbb{E}_q[\log w(a)] = -D_{\text{KL}}(q \,\|\, p) \propto -T$, most completions collapse to $w(a) \approx 0$ (wasted compute), while rare upper-tail outliers spike the gradient step.

---

## In practice: Per-token truncated importance sampling (TIS)

To bound variance on long completions, a common 2025 fix is **per-token TIS** [@ionides2008truncated]:

1. **Drop the sequence product** — reweight each token by its IS ratio $w_t$ (or, like **GSPO**, clip $w(a)^{1/T}$).
2. **Cap the ratio at $C$** — stop rare tokens ($q \ll p$) from blowing up the gradient:

$$w_t = \frac{p_\theta(a_t \mid x, a_{<t})}{q(a_t \mid x, a_{<t})}, \qquad \tilde{w}_t = \min(w_t, C)$$

<!-- step -->

**Why TIS alone still isn't enough:**

- Switching $w(a) \to w_t$ ignores how likely the **earlier generated tokens** $a_{<t}$ are under $p_\theta$ — you still update $p_\theta$ on reasoning paths chosen by $q$.
- Clipping creates a **variance vs. bias tradeoff**: low $C$ (e.g., $C = 2$) stabilizes training, but under-weighting tokens where $p > Cq$ leaves systematic bias — and training can still collapse when mismatch is large.

---

## Truncated importance sampling in code

In practice, LLM RL systems apply TIS as a per-token correction weight on the policy-gradient loss:

```python
# Shape: (B*G, L)
C = 2.0  # TIS cap

logratio = learner_logprobs - sampler_logprobs
logratio = logratio.clamp(-10.0, 10.0)              # numerical safety
tis_weight = torch.exp(logratio).clamp(max=C)        # one-sided truncation

# Use as a fixed correction weight on the per-token PG loss
per_token_pg_loss = per_token_pg_loss * tis_weight.detach()
```

TIS for the learner–sampler ratio has been adopted across major open-source RL frameworks (VeRL, TRL, OpenRLHF, SkyRL, OAT, and Open Instruct, which uses $C = 2$).

---

<!-- class: diagram-sm -->
## Removing a source of mismatch: Routing replay

<!-- cite-right: ma2025r3 -->

In mixture-of-experts (MoE) models, the trainer's router can pick different experts than the sampler's for the same token. Rollout Routing Replay (R3) records the experts chosen at inference and reuses them in the training forward passes.

<!-- img-align: center -->

![](assets/r3-routing-replay.png)

---

<!-- layout: section-break -->

## Score centering: managing train-inference mismatch

---

## What we still haven't solved

Every fix so far shrinks the mismatch or clips gradients around it — not complete fixes:

- **Systems fixes** (FP32 LM head, routing replay, matched kernels): reduce numerical gap, but can't eliminate async staleness, quantization, or engine differences.
- **Importance sampling** (TIS, MIS, GSPO): keeps variance bounded only by clipping or dropping ratios, leaving bias that can still collapse training.

These aren't directly studying the policy-gradient loss in the async setup, rather patching it.

---

<!-- valign: center -->
## Why I like this example
It revisits a lot of the core RL and policy-gradient math used in foundational RL coursework, but in the modern assumption of asynchronous RL (mismatched training and inference frameworks).

---

## Recall: The policy gradient is a sum of scores

The policy gradient for one completion:

$$\nabla_\theta J(\theta) = \mathbb{E}_{a \sim p_\theta}\left[ A \sum_{t=1}^{T} \nabla_\theta \log p_\theta(a_t \mid x, a_{<t}) \right]$$

<!-- step -->

Call each term the [**score**](https://en.wikipedia.org/wiki/Informant_function) of the token, $\boldsymbol{\xi}_v = \nabla_\theta \log p_\theta(v \mid x, a_{<t})$:

$$\nabla_\theta J(\theta) = \mathbb{E}_{a \sim p_\theta}\left[ A \sum_{t=1}^{T} \boldsymbol{\xi}_{a_t} \right]$$

---

## The score has zero mean on-policy

<!-- cite-right: williams1992simple -->

At one position, the expected score under the learner, written as a sum:

$$\mathbb{E}_{v \sim p}[\boldsymbol{\xi}_v] = \sum_{v \in \mathcal{V}} p_v \, \nabla_\theta \log p_v$$

<div class="shorthand-note">

Shorthand: $p_v = p_\theta(v \mid x, a_{\lt t})$, the learner's probability of token $v$ at this position ($\theta$ dropped for brevity); $\mathcal{V}$ is the vocabulary.

</div>

<!-- step -->

Apply the log-derivative identity, $p_v \nabla_\theta \log p_v = \nabla_\theta p_v$:

$$= \sum_{v \in \mathcal{V}} \nabla_\theta p_v$$

<!-- step -->

Pull the gradient out of the sum. Probabilities sum to one:

$$= \nabla_\theta \sum_{v \in \mathcal{V}} p_v = \nabla_\theta 1 = \mathbf{0}$$

<!-- step -->

This is why baselines are free: $\mathbb{E}[b(x) \, \boldsymbol{\xi}_{a_t}] = b(x) \cdot \mathbf{0}$. It relies on the expectation and the score using **the same distribution**.

---

## Off-policy, the gradient scores are not zero mean

Tokens now come from $q$, but the score is still computed through $p$. Define the expected score under the sampler:

$$\bar{\boldsymbol{\xi}} = \mathbb{E}_{v \sim q}[\boldsymbol{\xi}_v] = \sum_{v \in \mathcal{V}} q_v \, \boldsymbol{\xi}_v$$

<div class="shorthand-note">

Shorthand: $q_v = q(v \mid x, a_{\lt t})$ (sampler), $p_v = p_\theta(v \mid x, a_{\lt t})$ (learner), and $\boldsymbol{\xi}_v(\theta) = \nabla_\theta \log p_v$ (always differentiated through the learner).

</div>

<!-- step -->

Apply the same log-derivative identity as before:

$$\bar{\boldsymbol{\xi}} = \sum_{v \in \mathcal{V}} q_v \, \nabla_\theta \log p_v = \sum_{v \in \mathcal{V}} \frac{q_v}{p_v} \, \nabla_\theta p_v$$

<!-- step -->

The weights are now $q_v / p_v$ instead of $1$, so the sum no longer collapses to $\nabla_\theta 1 = \mathbf{0}$. The expected score is zero when $q = p$, but not in general.

---

## Computing the gradient of one token

Start from the estimated gradient, and move the sum outside the expectation:

$$\hat{g} = \mathbb{E}_{a \sim q}\left[ \sum_{t} A \, \boldsymbol{\xi}_{a_t} \right] = \sum_{t} \mathbb{E}_{a \sim q}\left[ A \, \boldsymbol{\xi}_{a_t} \right]$$

<!-- step -->

Sequences are sampled one token at a time, so split each term into the prefix, then the token and everything after it:

$$\hat{g} = \sum_{t} \mathbb{E}_{a_{<t} \sim q}\Big[ \mathbb{E}_{a_{\geq t} \sim q}\big[ A \, \boldsymbol{\xi}_{a_t} \big] \Big]$$

<!-- step -->

From here on, fix the prefix (context) and study the inner term — both the token $a_t$ and the advantage $A$ are still random variables. We write it as:

$$\mathbb{E}_q\big[A \, \boldsymbol{\xi}_{a_t}\big] = \mathbb{E}_{a_{\geq t} \sim q(\cdot \mid x, a_{<t})}\big[A \, \boldsymbol{\xi}_{a_t}\big]$$

---

## Which pieces of the gradient contribute to learning

Use the covariance identity, $\mathbb{E}[XY] = \mathbb{E}[X] \, \mathbb{E}[Y] + \text{Cov}(X, Y)$, starting on-policy, the expectation of the gradient:

$$
\begin{aligned}
\mathbb{E}_p[A \, \boldsymbol{\xi}_{a_t}] &= \mathbb{E}_p[A] \, \mathbb{E}_p[\boldsymbol{\xi}_{a_t}] + \text{Cov}_p(A, \boldsymbol{\xi}_{a_t}) \\
&= \mathbb{E}_p[A] \cdot \mathbf{0} + \text{Cov}_p(A, \boldsymbol{\xi}_{a_t}) \\
&= \text{Cov}_p(A, \boldsymbol{\xi}_{a_t})
\end{aligned}
$$

<!-- step -->

Now the same identity under the sampler, where $\mathbb{E}_q[\boldsymbol{\xi}_{a_t}] = \bar{\boldsymbol{\xi}}$:

$$
\mathbb{E}_q[A \, \boldsymbol{\xi}_{a_t}] = \mathbb{E}_q[A] \, \mathbb{E}_q[\boldsymbol{\xi}_{a_t}] + \text{Cov}_q(A, \boldsymbol{\xi}_{a_t}) = \underbrace{\mathbb{E}_q[A] \, \bar{\boldsymbol{\xi}}}_{\text{drift}} + \underbrace{\text{Cov}_q(A, \boldsymbol{\xi}_{a_t})}_{\text{signal}}
$$

<!-- step -->

Only the covariance sees which tokens led to which outcomes. The drift depends on the advantages only through their mean -- not per-token attribution.

---

## What the drift does

<!-- cite-right: marek2026score -->

The drift, $\mathbb{E}_q[A] \, \bar{\boldsymbol{\xi}}$, depends on the advantages only through their mean, so it moves the weights the same way regardless of which token was sampled.

We don't want that: in practice, it can pull the learner's weights toward a stale and/or quantized sampler, causing potentially compounding instabilities.

---

## Score centering: A baseline for the score

Baselines center the reward. Score centering centers the per-token log-prob gradients (called "score" in statistics), subtracting its expected value under the sampler:

$$\tilde{\boldsymbol{\xi}}_{a_t} = \boldsymbol{\xi}_{a_t} - \bar{\boldsymbol{\xi}}$$

<div class="shorthand-note">

Recall: the score of token $v$ is $\boldsymbol{\xi}_v = \nabla_\theta \log p_\theta(v \mid x, a_{\lt t})$, the gradient of its log-probability under the learner.

</div>

<!-- step -->

$\bar{\boldsymbol{\xi}}$ is a sum over the whole vocabulary at a fixed prefix, so it is a constant with respect to the sampled token:

$$\mathbb{E}_q[\tilde{\boldsymbol{\xi}}_{a_t}] = \mathbb{E}_q[\boldsymbol{\xi}_{a_t} - \bar{\boldsymbol{\xi}}] = \mathbb{E}_q[\boldsymbol{\xi}_{a_t}] - \bar{\boldsymbol{\xi}} = \bar{\boldsymbol{\xi}} - \bar{\boldsymbol{\xi}} = \mathbf{0}$$

<!-- step -->

The centered score has zero mean under the sampler! which restores the property that made on-policy learning attractive. When $q = p$ (on-policy), $\bar{\boldsymbol{\xi}} = \mathbf{0}$ and the correction does nothing.

---

## The corrected, per-token gradient

With the centered score, the policy-gradient estimate becomes:

$$\hat{g}_{\text{centered}} = \mathbb{E}_{a \sim q}\left[ A \sum_{t=1}^{T} \tilde{\boldsymbol{\xi}}_{a_t} \right] = \sum_{t} \mathbb{E}_{a_{<t} \sim q}\Big[ \mathbb{E}_q[A \, \tilde{\boldsymbol{\xi}}_{a_t}] \Big]$$

Apply the covariance identity to the inner, per-token term:

$$
\begin{aligned}
\mathbb{E}_q[A \, \tilde{\boldsymbol{\xi}}_{a_t}] &= \mathbb{E}_q[A] \, \mathbb{E}_q[\tilde{\boldsymbol{\xi}}_{a_t}] + \text{Cov}_q(A, \tilde{\boldsymbol{\xi}}_{a_t}) \\
&= \mathbb{E}_q[A] \, \mathbb{E}_q[\boldsymbol{\xi}_{a_t} - \bar{\boldsymbol{\xi}}] + \text{Cov}_q(A, \boldsymbol{\xi}_{a_t} - \bar{\boldsymbol{\xi}}) \\
&= \mathbb{E}_q[A] \left( \mathbb{E}_q[\boldsymbol{\xi}_{a_t}] - \bar{\boldsymbol{\xi}} \right) + \text{Cov}_q(A, \boldsymbol{\xi}_{a_t} - \bar{\boldsymbol{\xi}}) \\
&= \mathbb{E}_q[A] \left( \bar{\boldsymbol{\xi}} - \bar{\boldsymbol{\xi}} \right) + \text{Cov}_q(A, \boldsymbol{\xi}_{a_t} - \bar{\boldsymbol{\xi}}) \\
&= \text{Cov}_q(A, \boldsymbol{\xi}_{a_t})
\end{aligned}
$$

The last step uses that a constant does not change a covariance: $\text{Cov}(X, Y - c) = \text{Cov}(X, Y)$.

---

## Summary: From the centered score to a loss

Plain policy gradient uses the score of the sampled token. Score centering subtracts, at every position, the sampler-weighted average score over the vocabulary:

$$\hat{g}_{\text{centered}} = \mathbb{E}_{a \sim q}\left[ A \sum_{t=1}^{T} \Big( \underbrace{\boldsymbol{\xi}_{a_t}}_{\text{sampled token}} - \underbrace{\sum_{v \in \mathcal{V}} q_v \, \boldsymbol{\xi}_v}_{\bar{\boldsymbol{\xi}}\text{, all tokens}} \Big) \right]$$

<div class="shorthand-note">

Recall: $\hat{g} = \mathbb{E}_{a \sim q}\big[A \sum_{t=1}^{T} \boldsymbol{\xi}_{a_t}\big]$ is our estimated off-policy gradient, and $\boldsymbol{\xi}_v = \nabla_\theta \log p_v$.

</div>

Since $q$ is held constant (stop-gradient), this is the gradient of one extra loss term per position:

$$\ell_t = -A \Big( \log p_{a_t} - \sum_{v \in \mathcal{V}} q_v \log p_v \Big)$$

<div class="shorthand-note">

Recall: standard per-token policy-gradient loss is $\ell_t^{\text{PG}} = -A \log p_{a_t}$.

</div>

The extra term cancels out the implicit cross-entropy pull toward the sampler $q$.

---

## Computing score centering in practice

Shipping full-vocab $q$ is infeasible (152K tokens in fp32 $\approx$ 20 TB for 1024 × 32K rollouts). Two ways to approximate $\bar{\boldsymbol{\xi}} = \sum_{v \in \mathcal{V}} q_v \, \boldsymbol{\xi}_v$:

- **Top-$k$ head** ($k = 128$, Marek & Ryabinin): log the sampler's top-$k$ set $H$ (IDs + probs) and fold the rescaled tail into $H$ (zero extra variance, tiny tail bias, $<1\%$ overhead):

$$\bar{\boldsymbol{\xi}} \approx \sum_{v \in H} (q_v - \rho \, p_v) \, \boldsymbol{\xi}_v, \qquad \rho = \frac{1 - \sum_{v \in H} q_v}{1 - \sum_{v \in H} p_v}$$

- **Token-sample Monte Carlo** ($K = 8$, Tinker): draw $v_1, \dots, v_K \sim q$ (**unbiased** zero drift in expectation, ships only $K$ token IDs with no floats, adds just $+1/K$ variance — $+12.5\%$ at $K = 8$):

$$\bar{\boldsymbol{\xi}} \approx \frac{1}{K} \sum_{j=1}^{K} \boldsymbol{\xi}_{v_j}$$

---

## Score centering complements other interventions like importance sampling

<!-- cite-right: marek2026score -->

- **Score centering** removes the drift, the pull toward the sampler that carries no learning signal.
- It does not make training on-policy: the signal is still $\text{Cov}_q(A, \boldsymbol{\xi}_{a_t})$, measured under the sampler, not the learner.
- **Importance sampling** (e.g., TIS) shifts the signal back toward the learner, but clipping creates its **own** residual drift from clipped tokens ($p > Cq$), distinct from plain PG's $\bar{\boldsymbol{\xi}}$.
- They fix different problems and compose cleanly **if you weight first, then center** ($\tilde{w}_{a_t} \boldsymbol{\xi}_{a_t} - \mathbb{E}_{v \sim q}[\tilde{w}_v \boldsymbol{\xi}_v]$) — naively stacking vanilla SC + TIS leaves drift behind.

---

<!-- class: diagram-xs -->
## Quantization vs. staleness with score centering

<!-- cite-right: marek2026score -->

- **Quantization:** The sampler has the learner's weights, just lower precision. Score centering fixes mismatched gradient.
- **Staleness:** The learner moves away from the sampler, so score centering needs importance sampling too. Taking several gradient steps per batch causes the same kind of staleness.

<!-- img-align: center -->

![Qwen3-0.6B on Countdown with an INT8 sampler (left) and a sampler updated only every 64 steps (right).](assets/score-centering-quant-stale.png)

---


## Recent algorithms differ mostly in how they clip the log-ratio

<!-- cite-right: marek2026score -->

<!-- img-align: center -->

![Importance-sampling corrections as a grid: per-token or per-sequence ratio, the clipping range (Low to High), what happens outside it, and which advantage signs are corrected.](assets/score-centering-is-methods-table.png)

---

<!-- class: content-tight -->
## What score centering optimizes (and why SC + IS is subtle)

<!-- footnote-right: [Dai, STACX Lab](https://stacx-lab.github.io/blog/score-centering/) -->

Fix a prefix with learner logits $z$, $p = \text{softmax}(z)$, and sampler $q$. With $e_v$ the **one-hot vector** for token $v$, the logit-space score is $\nabla_z \log p_{a_t} = e_{a_t} - p$, so $\bar{\boldsymbol{\xi}}_z = \mathbb{E}_{v \sim q}[e_v - p] = q - p$, and $p$ cancels completely:

$$(e_{a_t} - p) - (q - p) = e_{a_t} - q$$

<div class="shorthand-note">

Softmax identity: $\log p_{a_t} = z_{a_t} - \log \sum_u e^{z_u} \;\Rightarrow\; \nabla_z \log p_{a_t} = e_{a_t} - p$ (negative cross-entropy gradient).

</div>

<div class="mdp-table">

| Method | Expected logit gradient | Constant reward ($A = 1$) | What it does |
|---|---|---|---|
| Raw off-policy PG | $\mathbb{E}_q[A\,(e_{a_t} - p)]$ | $q - p \neq 0$ | Drift toward $q$ |
| Score centering ($-\bar{\boldsymbol{\xi}}$) | $\mathbb{E}_q[A\,(e_{a_t} - q)]$ | $\mathbf{0}$ | **Valid, not unbiased**; targets sampler $q$ |
| Naive SC + IS ($\times\, p/q$ after SC) | $\mathbb{E}_p[A\,(e_{a_t} - q)]$ | $p - q \neq 0$ | **Mismatch:** drift returns, flipped sign |
| On-policy target | $\mathbb{E}_p[A\,(e_{a_t} - p)]$ | $\mathbf{0}$ | Unbiased & valid for $p$ |

</div>

**Score centering alone (row 2) is valid, not unbiased [@dai2026score]** (unlike row 4, which is both): constant reward ($A = 1$) averages to $\mathbf{0}$ because SC swaps $p \to q$ in the output logit gradient (backpropping through every layer) — and row 3 shows why IS *after* SC breaks that cancellation.

---

<!-- columns: 40/60 -->
<!-- class: fig-right -->

## Sampler Replay: Train the sampler, not the trainer

<!-- cite-right: aghajohari2026sampler -->

<div class="col-text-sm">

- **Reframing:** We deploy the **sampler** $q$ at test time — use the learner $p_\theta$ as a surrogate to differentiate through the sampler.
- **Beyond SC:** SC only corrects the **output logit gradient** (replaying logits). **Sampler Replay** replays **activations at every layer** so the trainer differentiates through the sampler's internal states (generalizing SC + routing replay, at higher cost).
- **Activation Trust Weighting (ATW):** Replaces TIS (which conflicts with SC/Replay) by down-weighting tokens where sampler and learner activations still diverge.

</div>

|||

<div class="fig">
<img src="assets/sampler-replay-fig1.png" alt="Sampler Replay architecture replaying hidden states and logits from sampler to trainer via straight-through estimators, plus Qwen3-4B Sokoban and DAPO validation curves showing Sampler Replay + ATW outperforming SC and SC + TIS">
<p class="fig-caption">Sampler Replay architecture and quantized RLVR benchmarks (<a href="https://arxiv.org/abs/2611.41862">arXiv:2611.41862</a>).</p>
</div>

---

<!-- layout: section-break -->

## Score-centering in the wild (aka industry)

---

## StableReinforce and score-centering in industry

Many labs are supposedly using [**StableReinforce**](https://tinker-docs.thinkingmachines.ai/tinker/losses/stable-reinforce/) (or something like it), the loss Tinker added, rather than GRPO.

<div class="tinker-layout">
<img src="assets/tinker-stablereinforce-docs.png" alt="Tinker Documentation announcement for StableReinforce describing its stability under off-policy async RL and low-precision numerics using record_stability_info=True">
<div class="tinker-tldr">
<div class="tinker-tldr-title">TL;DR: What is Tinker?</div>
<p>A hosted post-training API built by <strong>Thinking Machines</strong> (<code>sample</code>, <code>forward_backward</code>, <code>optim_step</code>).</p>
<p>Runs distributed RL and SFT via <strong>LoRA</strong> adapters on open-weight models — you write the training loop in Python, choose loss functions like <code>stable_reinforce</code>, and download adapter weights.</p>
</div>
</div>

Can we find out if StableReinforce is using score-centering?

---

## Quick primer: LoRA in Tinker (and why rank-1 reads out logits)

- **LoRA** freezes each base weight matrix $W_0$ and trains a small low-rank update $W' = W_0 + B A$ ($B \in \mathbb{R}^{d_{\text{out}} \times r}$, $A \in \mathbb{R}^{r \times d_{\text{in}}}$).
- **Why Tinker uses LoRA:** Thinking Machines can multiplex many RL runs on one shared base model — and you can take a single step and download the tiny adapter weights.

<!-- step -->

- **The rank-1 ($r = 1$) trick on the LM head:** logits are $z = (W_0 + b\,a^\top)\,h$, where $b \in \mathbb{R}^{|\mathcal{V}|}$ and $a^\top h$ is a single scalar. By the chain rule:

$$\nabla_b \mathcal{L} = (a^\top h)\,\nabla_z \mathcal{L}$$

Downloading $b$ after one step literally hands you the **logit gradient** vector across the entire vocabulary (up to one scalar factor).

---

## Reverse-engineering a loss from its gradients

<!-- footnote-right: [Marek's thread](https://x.com/mrtnm/status/2114145574987702525) -->

<!-- columns: 55/45 -->

Tinker does not expose the loss or the "stability info," but it does let you take a step and download the weights.

**Step 1: Recover the raw gradient.** Tinker has no SGD, so use Adam with $\epsilon = 10{,}000$. This dominates Adam's second moment:

$$\Delta w \approx -\frac{\text{lr} \cdot g}{\epsilon}$$

**Step 2: Read it in logit space.** Train a rank-1 LoRA adapter on the unembedding of Qwen3.5-4B. The gradient with respect to $B$ equals the gradient with respect to the logits, up to scale.

|||

![A rank-1 LoRA adapter added to the unembedding matrix, so the gradient on B is proportional to the logit gradient. From Marek's thread.](assets/marek-thread-lora.png)

---

## Comparing logits/gradients in Tinker

<!-- footnote-right: [Marek's thread](https://x.com/mrtnm/status/2114145574987702525) -->

<!-- columns: 32/68 -->

For a single-token update:

- **Reinforce** puts a nonzero gradient on all logits: 248,077 of them move.
- **StableReinforce** moves only 8.

The bars come in multiples of $1/8$, and the third row, Reinforce with score centering, is identical.

|||

![Logit gradients for a single-token update under Reinforce, StableReinforce, and Reinforce with score centering. From Marek's thread.](assets/marek-thread-logit-gradients.jpeg)

---

## Tinker uses the token-based sample score-centering approximation (see slide 59)

<!-- class: content-tight -->

<!-- footnote-right: [Marek's thread](https://x.com/mrtnm/status/2114145574987702525) -->

In logit space, the score of token $v$ is $\boldsymbol{\xi}_v = \nabla_z \log p_v = e_v - p$.

Estimate $\bar{\boldsymbol{\xi}}$ from 8 draws $v_1, \dots, v_8 \sim q$:

$$\bar{\boldsymbol{\xi}} \approx \frac{1}{8} \sum_{i=1}^{8} \boldsymbol{\xi}_{v_i} = \frac{1}{8} \sum_{i=1}^{8} (e_{v_i} - p) = \frac{1}{8} \sum_{i=1}^{8} e_{v_i} - p$$

Subtracting from $\boldsymbol{\xi}_{a_t}$, the dense $-p$ cancels:

$$\boldsymbol{\xi}_{a_t} - \bar{\boldsymbol{\xi}} \approx (e_{a_t} - p) - \left( \frac{1}{8} \sum_{i=1}^{8} e_{v_i} - p \right) = e_{a_t} - \frac{1}{8} \sum_{i=1}^{8} e_{v_i}$$

Negated as a loss: $-1$ on $a_t$ and $+1/8$ on each draw — matching the figure.

---

## The gradients match exactly!

<!-- footnote-right: [Marek's thread](https://x.com/mrtnm/status/2114145574987702525) -->

Implementing REINFORCE + 8-sample score centering as a custom Tinker loss matches StableReinforce across every layer to numeric precision.

<!-- img-align: center -->

![The StableReinforce gradient minus the Reinforce with score centering gradient is zero across layers. From Marek's thread.](assets/marek-thread-gradient-match.png)

---

<!-- columns: 42/58 -->
<!-- valign: center -->
<!-- class: fig-right -->
## Score centering in a recent model

<!-- footnote-right: [Ricursive Intelligence](https://www.ricursive.com/ripple) -->

Ripple-65B Preview, a 65B open-weight model from Ricursive (built on a lot of Olmo 3 infra!), names score centering in its post-training:

> "Our mixed RL recipe uses truncated importance sampling, score centering, and linear length penalty with high-quality long-horizon synthetic environments."

|||

![Ripple-65B Preview reaching 80.5% Pass@1 on Terminal-Bench 2.1 in 1.4M RL rollouts using TIS + score centering.](assets/ripple-65b-rl-curve.png)

---

<!-- layout: section-break -->
## Wrapping up

---

## Takeaways

RL in industry is mostly a systems/engineering problem.

RL on language models has shifted remarkably little from some of the earliest deep RL algorithms.

Even since DeepSeek R1 / GRPO, algorithmic innovation is very minimal.

RL in industry is often more brute force than clever/insightful.

---

<!-- columns: 38/62 -->
<!-- valign: center -->
## Thank you

I have a lot of content expanding on this stuff!

- **Slides:** [rlhfbook.com/teach/rl-systems-2026/](https://rlhfbook.com/teach/rl-systems-2026/)
- **Course:** 14 lectures, Q&As, and guest episodes at [rlhfbook.com/course](https://rlhfbook.com/course)
- **Book:** [rlhfbook.com](https://rlhfbook.com), also in print from [Manning](https://www.manning.com/books/reinforcement-learning-from-human-feedback)
- **Newsletter:** [interconnects.ai](https://www.interconnects.ai/)

nathan@natolambert.com

|||

![](assets/post-training-course-thumbnails.jpeg)
