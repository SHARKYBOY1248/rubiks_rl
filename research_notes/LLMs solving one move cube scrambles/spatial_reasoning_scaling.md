# Text-based 3D spatial reasoning, mental rotation, and permutation tracking in LLMs: capability thresholds and scaling

Scope: text-only (or text-available) evidence on simulating 3D rotations / cube nets / permutation composition, how it scales with size and with reasoning ("thinking") training, and the theory of transformer state-tracking limits. Rubik's-cube-specific benchmarks and fine-tuning/RL are covered by other researchers; Rubik-like items are mentioned only where they appear inside broader spatial benchmarks.

## Which benchmarks test text-only 3D spatial reasoning, mental rotation, cube nets, or permutation tracking, and what do they find?

### Takeaway
Many benchmarks exist, but the ones closest to "apply a quarter-turn to a described cube and read off the stickers" consistently find that non-reasoning models and small open models are at or near chance. Text-only cube-net folding sits near chance even for GPT-4o-class models. Text-only "pure mental rotation" is at chance for Qwen3-4B/8B even with thinking enabled. Only frontier reasoning models (o1, o3, o4-mini, GPT-5, DeepSeek-R1) reliably succeed on linguistically described cube rotations or cube rolling.

### Cited Findings
**SiT-Bench (Spatial-in-Text), arXiv 2601.03590, Jan 2026. Text-only; most directly relevant to Qwen3 sizes**
- 3,892 text-only items, 5 categories, 17 subtasks. Includes a "Pure Mental Rotation" subtask (100 items adapted from LEGO-puzzles) that "tests the model's ability to perform abstract geometric rotations, removing semantic interference." Scenes are converted to "coordinate-aware textual descriptions." — [SiT-Bench](https://arxiv.org/html/2601.03590v1)
- Pure Mental Rotation accuracy (random = 25.00, human = 68.00):
  - Qwen3-4B: 25.00 non-thinking, 25.00 thinking
  - Qwen3-8B: 24.00 non-thinking, 27.00 thinking
  - Qwen2.5-3B: 32.00; Qwen2.5-72B: 35.00; Llama-3.1-8B: 27.00
  - Qwen3-VL-32B: 39.00 non-thinking, 40.00 thinking
  - GPT-4o: 37.00; DeepSeek-V3.2: 36.00 non-thinking, 37.00 thinking
  - Gemini-3-Flash-preview: 45.00 (best model)
  - Source: [SiT-Bench Table 2](https://arxiv.org/html/2601.03590v1)
- Contrast within the same benchmark: on "Spatial Puzzles," Qwen3-4B jumps from 40.00 to 78.00 and Qwen3-8B from 56.00 to 84.00 with thinking. So thinking helps small models on some spatial subtasks but not on pure rotation. — [SiT-Bench Table 2](https://arxiv.org/html/2601.03590v1)
- Authors: "Perspective Shift and Mental Rotation see a sharp decline, where models must perform explicit coordinate-frame transformations." — [SiT-Bench](https://arxiv.org/html/2601.03590v1)

**STARE (Spatial Transformations and Reasoning Evaluation), arXiv 2506.04633, Jun 2025; ICLR 2026. Mainly vision, with a text-only ablation**
- About 4K tasks: 2D/3D transformations, cube-net folding, tangrams, perspective and temporal reasoning. Models "perform close to random chance on more complex tasks like 3D cube net folding and tangram puzzles," and "Even o3, a strong reasoning model, lags significantly behind human performance." — [STARE ICLR 2026 paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/96810b6d4752abe7bfb91f234c51e9e6-Paper-Conference.pdf)
- Text-only ablation (cube nets given as numbered-face grids, e.g. "123456"):
  - Text-only: 87.5 on 2D transformations, 64.7 on 3D transformations, 57.0 on cube nets, 72.6 on tangram
  - Image-only: 75.1 / 67.7 / 56.0 / 62.5
  - Cube nets and tangram are binary yes/no tasks scored by F1, so chance is roughly 50.
  - Source: [STARE arXiv](https://arxiv.org/html/2506.04633v1)
- Authors: "for tasks involving 3D spatial reasoning, however, text gives little benefit." Adding explicit verbal reasoning steps gave "minimal improvement in cube net folding." — [STARE arXiv](https://arxiv.org/html/2506.04633v1)
- Models evaluated: GPT-4o, Claude-3.5 Sonnet, Gemini 2.0 Flash, Gemini 2.0 Flash Thinking, o1, InternVL2.5-78B, LLaVA-OneVision-72B, and Qwen2.5-VL 3B/7B/72B. I could not confirm which model produced the text-only row. Inference: the surrounding analysis suggests GPT-4o. — [STARE arXiv](https://arxiv.org/html/2506.04633v1)

**SpatiaLite / "Imagine-in-Space", arXiv 2511.13782, Nov 2025. Mostly vision; DeepSeek-R1 row is text-only**
- Tasks: Mental Rotation, Cube Rolling (track a colored cube's face colors through a roll sequence), Rubik's Cube (3×3, predict final state after a U/D/L/R/F/B sequence), Move Box, Wood Slide. The authors class Cube Rolling and Rubik's Cube as "Linguistic Centric" tasks. — [SpatiaLite](https://arxiv.org/html/2511.13782)
- Accuracy (%), Cube Rolling / Rubik's Cube. Chance is 16.7 / 16.7 (random) or 18.5 / 26.6 (frequency).
  - Human: 85.3 / 92.3
  - DeepSeek-R1 (text-only LLM): 75.6 / 68.4
  - o1: 97.5 / 77.6
  - o4-mini: 98.3 / 74.5
  - Gemini 2.5 Pro: 75.0 / 67.3
  - Gemini 2.5 Flash: 62.3 / 41.5
  - GPT-4o: 51.3 / 53.8
  - Qwen2.5-VL-72B: 32.5 / 31.1
  - Qwen2.5-VL-7B: 12.5 / 20.1
  - InternVL3-9B: 17.4 / 31.3
  - Source: [SpatiaLite Table 1](https://arxiv.org/html/2511.13782)
- Mental rotation from 8 isometric views (vision): every model is ≤20.5% (Gemini 2.5 Pro best); humans are about 100%. — [SpatiaLite](https://arxiv.org/html/2511.13782)
- "Open-source VLMs … hover at chance level on Rubik's Cube." o4-mini "performs best under the text-only TQA setting," and adding images brings no benefit. — [SpatiaLite](https://arxiv.org/html/2511.13782)

**Artificial Phantasia, arXiv 2509.23108, Sep 2025. Text-only "mental imagery" transformations (Finke-style: rotate, combine, and transform imagined letters/shapes, then name the result)**
- Humans scored 54.7% of maximum. Results by model:
  - o3 (high reasoning effort): 64.15%
  - o3-Pro: 66.6%
  - GPT-5: 67.0%
  - These three were the only models significantly above humans; o4-mini and Claude Opus 4.1 were not significantly different from humans.
  - GPT-4.1, ChatGPT-4o, Gemini 2.5 Pro, Gemini 2.0 Flash, and Claude Sonnet 4 were 12–17 percentage points below humans.
  - Source: [Artificial Phantasia](https://ar5iv.labs.arxiv.org/html/2509.23108)
- Small open models: "we tested 5 open-weight models (Gemma2 2b, Gemma2 9b, Llama 3.2, Phi4, and Mistral 7b) on the 12 original items… With a single exception to one task with Gemma2 2b, all instruction sets failed, in all cases, in all models." — [Artificial Phantasia](https://ar5iv.labs.arxiv.org/html/2509.23108)
- Giving o3 generated images made it worse by 8.8 points. — [Artificial Phantasia](https://ar5iv.labs.arxiv.org/html/2509.23108)

**A-Fantasia Cube Rotation (via aggregator, benchmark dated 2025-04-25). Text cube-orientation tracking**
- Task: six colors on cube faces, 1–3 random quarter-turn rotations, then name the color on a target face. Scores are error rates over 100 trials (lower is better). — [Village LLM Atlas A-Fantasia leaderboard](https://atlas.village.dev/benchmarks/afantasia-cube)
- Reported error rates:
  - Best: Opus 4.6 at 53; Gemini 3 Flash Preview at 57; Qwen3 Max at 62; GPT-5.5 at 63
  - Llama 3.1 405B Instruct: 68; Claude 3.7 Sonnet: 68; GPT-4o: 74; Llama 3.3 70B Instruct: 75
  - Source: [Village LLM Atlas](https://atlas.village.dev/benchmarks/afantasia-cube)
- Caveat: this is a secondary aggregator ("A-Fantasia official aggregate table at revision 348e352"). It does not say whether reasoning/thinking was enabled, and I could not reach the primary source. Treat with caution. Inference: with 6 colors, random guessing gives about 83% error, so these models are only modestly above chance.

**SpatialEval, arXiv 2406.14852, Jun 2024; NeurIPS 2024. Text-only (TQA) variants of 2D map/maze/grid tasks**
- Spatial-Grid, text-only: Llama-3-8B 71.9%, Mistral-7B-Instruct 62.1%. Authors note that text input "generally does not significantly enhance the spatial reasoning capabilities of competitive models." — [SpatialEval](https://arxiv.org/html/2406.14852v2)
- This is 2D relational reasoning, not rotation simulation. — [SpatialEval project page](https://spatialeval.github.io/)

**GSU (Grid Spatial Understanding), arXiv 2603.17333, Mar 2026. Text-only grids and 3D coordinates**
- "while most models grasp basic grid concepts, they struggle with frames of reference relative to an embodied agent and identifying 3D shapes from coordinate lists."
- On egocentric (rotating reference-frame) tasks, models "fail to keep the X and Y axes oriented consistently," e.g. "we are facing −Y with +Y to our right."
- Source: [GSU](https://arxiv.org/html/2603.17333)

**Permutation / state-tracking benchmarks (text)**
- BIG-Bench Hard "Tracking Shuffled Objects" (pairwise swaps), arXiv 2210.09261, Oct 2022. Average accuracy: random 22.5, human average 64.7, human max 100.
  - PaLM 540B: 19.6 answer-only → 52.9 with CoT
  - InstructGPT (text-davinci-002): 25.1 → 61.1
  - Codex (code-davinci-002): 24.1 → 84.5
  - Source: [BBH](https://arxiv.org/html/2210.09261v1)
- "Exploring State Tracking Capabilities of LLMs" (LinearWorld/HandSwap swaps; Lights), arXiv 2511.10457, Nov 2025. Detailed scaling numbers are in the next section. — [Exploring State Tracking](https://arxiv.org/html/2511.10457v1)
- Ai2 StateBench (blog) groups state-tracking problems into four levels: r-trivial, aperiodic, soluble, and general finite (the S5-like level). Models "performed well on r-trivial and aperiodic problems," but on soluble and general finite problems accuracy "fell sharply as inputs grew longer, dropping to 13% or lower on the longest general finite problems." The blog excerpt did not name the four models. — [Ai2 StateBench](https://allenai.org/blog/statebench)

### Inferences
- Inference: the 2x2 one-move task needs exactly one quarter-turn of mental simulation, then a comparison against "solved." The closest text analogues are A-Fantasia (1–3 quarter-turns of a whole cube), SpatiaLite Cube Rolling, and SiT-Bench Pure Mental Rotation. On all three, models below roughly frontier/70B+ class are at or near chance unless they are strong reasoning models.
- Inference: A face turn on a 2x2 moves 12 stickers, with orientation conventions (how each face is viewed) that must be applied consistently. That is harder than rotating a whole six-color cube, where only 6 face labels move. So whole-cube-rotation results are probably an upper bound on what models achieve on face turns.

### Gaps
- I did not retrieve numeric results for SpartQA, StepGame (original text QA dataset), Sparkle, or 3DSRBench. Sparkle and 3DSRBench are vision benchmarks per their framing. The "StepGame" GitHub leaderboard found is a multi-player game, not the spatial-relation dataset, so it is not used.
- No text-only benchmark I found reports Qwen3-0.6B/1.7B on rotation tasks. The smallest rotation-specific data points are Qwen3-4B and Qwen2.5-3B (SiT-Bench) and Gemma2-2B (Artificial Phantasia).
- I could not verify A-Fantasia at its primary source.

## How does accuracy scale with model size (1B vs 7B vs 70B vs frontier)? Are there clear thresholds?

### Takeaway
Pure parameter scaling helps only weakly on rotation-type tasks. On SiT-Bench mental rotation, every model from 3B to 72B stays within about 15 points of chance. On permutation tracking, the clearest size threshold is between 8B and 70B: Llama3-8B is at chance even at 1–2 swaps, while Llama3-70B with CoT holds roughly 0.72–0.90 through 10 swaps. Near-perfect tracking appears only at GPT-4o/frontier scale or with reasoning models.

### Cited Findings
- **Exploring State Tracking (arXiv 2511.10457, Nov 2025)**, 3-entity LinearWorld swaps, accuracy at depth = number of updates. Stateless baseline is about 0.48 at depth 1 and the majority-class baseline about 0.52.
  - Llama3-8B: 0.46 (depth 0), 0.50 (depth 1), 0.50 (depth 2). With CoT: 0.70, 0.52, 0.58.
  - Llama3-70B: 1.00, 0.82, 0.54 (depths 0–2). With CoT: 0.96, 0.86, 0.88, then 0.84 at depth 10.
  - GPT-4o: 1.00 at depths 1–3. With CoT: 1.00 across nearly all depths.
  - Mixtral-8x7B: 0.67 at depth 1, 0.47 at depth 2.
  - GPT-3.5: 0.54 at depth 1. With CoT: 0.85.
  - Source: [Exploring State Tracking Table 1](https://arxiv.org/html/2511.10457v1)
- Same paper, authors' summary: "smaller models (such as the LLama3 8B variant) and older models (GPT-3.5 and Mixtral) experience a significant drop in performance once the depth reaches 2, in contrast to larger and newer models (LLama3 70B variant and GPT-4o)." They also note "almost all LLMs (with the exception of LLama3 8B) have near-perfect accuracy at depth 0," i.e., the 8B model fails even to read back the initial state reliably. — [Exploring State Tracking](https://arxiv.org/html/2511.10457v1)
- HandSwap (index-based swaps, same paper):
  - Llama3-8B: 0.50 at depth 1
  - Llama3-70B: 1.00 at depth 1, 0.58 at depth 2
  - Llama3-70B with CoT: 1.00 at depth 1, 0.72 at depth 2, 0.86 at depth 3
  - Source: [Exploring State Tracking](https://arxiv.org/html/2511.10457v1)
- **BIG-Bench Hard (Oct 2022):** "Tracking Shuffled Objects" has a "flat scaling curve" under answer-only prompting. CoT makes "task performance… improve with scale," described as "a qualitative transition from approximately random to improved performance with scale" (an emergent ability). PaLM was evaluated at 8B, 62B, and 540B; only 540B per-task numbers were extracted here (19.6 → 52.9 with CoT). — [BBH](https://arxiv.org/html/2210.09261v1)
- **SiT-Bench (Jan 2026):** "while parameter scaling generally improves performance (e.g., Qwen2.5-3B at 34.81% vs. Qwen2.5-72B 42.57%), it is not the sole determinant." On Pure Mental Rotation, scale moved Qwen2.5 only from 32 (3B) to 35 (72B), against 25 chance and 68 human. — [SiT-Bench](https://arxiv.org/html/2601.03590v1)
- **SpatiaLite (Nov 2025):** the vision Qwen2.5-VL family scales from 12.5 (7B) to 32.5 (72B) on Cube Rolling and from 20.1 to 31.1 on Rubik's Cube. Reasoning-enhanced frontier models reach 74–98. Inference: the step change comes from reasoning training rather than size. — [SpatiaLite](https://arxiv.org/html/2511.13782)
- **SpatialEval (2024) counterexample to monotone scaling (2D text):** Llama-3-8B 71.9% and Mistral-7B 62.1% on Spatial-Grid, while the 34B Yi model scored lower (about 58% per secondary summary). — [SpatialEval](https://arxiv.org/html/2406.14852v2); 34B figure via [scime atlas summary](https://atlas.scime.ai/paper/73053/is-a-picture-worth-a-thousand-words-delving-into-spatial-reasoning-for-vision) (secondary)
- **GSU (Mar 2026):** "frontier models outperform smaller LLMs, though notably Qwen-72b is able to match their performance on some tasks and even outperform GPT-4o." On egocentric object localization, "smaller models receive scores below 50." — [GSU](https://arxiv.org/html/2603.17333)

### Inferences
- Inference: one face turn is a "depth-1" state update. In the most comparable data (LinearWorld/HandSwap at depth 1), 8B-class models without strong reasoning training are at chance, 70B is about 0.8–1.0, and GPT-4o is 1.0. This is consistent with the user's observation that Qwen3 0.6B–4B base models never solve 1-move scrambles. However, a 2x2 face turn has a much larger state (24 stickers) than 3 entities, so the threshold is probably higher than in these toy tasks.
- Inference: none of these sources shows a sharp threshold by size alone below 70B on 3D rotation. The evidence points to reasoning training plus frontier-scale models as the regime where rotation simulation first becomes reliable.

### Gaps
- No source found that sweeps a single family (e.g., Qwen3 0.6B→235B) on a text 3D-rotation or cube-turn task. The size curve is pieced together from different families and tasks.
- Per-size PaLM 8B/62B numbers for Tracking Shuffled Objects were not extracted (they are only in BBH figures).

## Do reasoning/thinking models close the gap on 3D rotation or permutation tracking? Can small reasoning models (<10B) do it?

### Takeaway
Large reasoning models close much of the gap on linguistically described cube rotations: o1/o4-mini reach about 98% on cube rolling, o1 about 78% on 3×3 Rubik's state prediction, and o3/GPT-5 beat humans on text mental-imagery tasks. Accuracy rises with reasoning effort. Small reasoning models (<10B) do not: Qwen3-4B and Qwen3-8B with thinking stay at chance on SiT-Bench pure mental rotation. Even frontier reasoning models degrade over long permutation sequences.

### Cited Findings
- **SpatiaLite (Nov 2025):**
  - "Reasoning-enhanced VLMs markedly outperform their non-enhanced counterparts on linguistically centric spatial-reasoning tasks. In Cube Rolling, o4-mini and o1 achieve 98.3% and 97.5%… On the more complex Rubik's Cube task, they approach human-level accuracy."
  - "Non-enhanced models rarely solve these puzzles… failures mainly arise from… mismapping faces in Cube Rolling and Rubik's Cube."
  - Source: [SpatiaLite](https://arxiv.org/html/2511.13782)
- **SpatiaLite, mental rotation:** Gemini 2.5 Pro's reasoning trace "first maps the spatial structure to an explicit spatial coordinate system and then performs purely linguistic reasoning over these spatial coordinates. These process succeeds for very simple layouts but collapses for moderately complex layouts." — [SpatiaLite](https://arxiv.org/html/2511.13782)
- **Artificial Phantasia (Sep 2025), reasoning effort matters:**
  - o3 high vs medium: +7.7 points; high vs low: +10.2 points
  - GPT-5 high vs medium: +7.5 points
  - GPT-5 "minimal" reasoning fell to 14 points below humans, versus 12.3 points above humans at "high."
  - Source: [Artificial Phantasia](https://ar5iv.labs.arxiv.org/html/2509.23108)
- **SiT-Bench (Jan 2026), small thinking models:** thinking raised the Qwen3-8B overall average from 37.91 to 45.04 (+7.13) and Qwen3-4B from 34.68 to 42.26. Pure Mental Rotation stayed at chance: Qwen3-4B 25→25 and Qwen3-8B 24→27 (random 25). InternVL3.5-4B dropped from 28 to 23 with thinking. — [SiT-Bench](https://arxiv.org/html/2601.03590v1)
- **SiT-Bench, larger thinking models:** DeepSeek-V3.2 thinking 37 (vs 36 non-thinking); Qwen3-VL-32B thinking 40 (vs 39). Thinking barely moves mental rotation even at these sizes. — [SiT-Bench](https://arxiv.org/html/2601.03590v1)
- **STARE (Jun 2025):** o1 performs best overall but still "lags behind humans." Gemini 2.0 Flash Thinking and o1 improve with intermediate visual simulations; non-reasoning Gemini 2.0 Flash and Claude worsen on cube-net folding. — [STARE GitHub](http://github.com/STARE-bench/STARE); [STARE ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/96810b6d4752abe7bfb91f234c51e9e6-Paper-Conference.pdf)
- **BBH:** CoT gave Codex a +60.4-point gain on Tracking Shuffled Objects (24.1 → 84.5). The paper highlights this alongside Multi-Step Arithmetic (+46.4) as one of its largest CoT gains. — [BBH](https://arxiv.org/html/2210.09261v1)
- **Long permutation sequences, frontier models:**
  - A blog evaluation of GPT-5 on S5 permutation tracking (5 variables, 8–128 swaps, 16,384-token limit) reports "GPT-5 degrades rapidly" as sequence length grows. Exact numbers were only in a figure. — [Debugging Code World Models blog](https://babak70.github.io/code-world-models-blog/posts/state-tracking-code-world-models.html)
  - "The Deterministic Horizon" (arXiv 2606.00376, Jun 2026) reports on "PermutationProbe" (n ∈ {8, 12, 16} elements, adjacent transpositions, BFS-optimal depths 5–60) that models "maintain 78% accuracy" at depth 10, 34% at depth 30, and approach random beyond depth 50. Pure CoT plateaus at 24–42%; tool delegation reaches 86–94%. Single-condition numbers: o3-mini 42.1, DeepSeek-R1 39.7, Claude-4.5-Opus 34.8, GPT-4o 28.3. — [Deterministic Horizon](https://arxiv.org/html/2606.00376)
  - Caveat: this is a single recent preprint. Its search-engine summary misread a tool-delegation column as depth accuracy, so I report only the paper's stated condition labels. Treat as unverified.
- **Small open models without reasoning training** (Gemma2 2B/9B, Llama 3.2, Phi4, Mistral 7B) failed essentially every text mental-imagery item. — [Artificial Phantasia](https://ar5iv.labs.arxiv.org/html/2509.23108)

### Inferences
- Inference: the user's observation that Qwen3-4B with thinking "tries to simulate sticker movement and gets confused" matches SiT-Bench, where Qwen3-4B-thinking is exactly at chance on pure mental rotation while improving on other spatial subtasks. Thinking in this size class produces simulation-like traces without accurate coordinate-frame transforms.
- Inference: the published regime where text cube-rotation simulation works (≥75% on cube rolling or 3×3 Rubik's state prediction) starts at DeepSeek-R1 (671B MoE), Gemini 2.5 Pro, o1, and o4-mini. I found no published evidence of an open model under 10B, with or without thinking, reliably simulating a 3D cube rotation from text.
- Inference: since recognizing "one move from solved" needs only one correct turn simulation (or matching against up to 9 candidate turns), frontier reasoning models' short-horizon accuracy is likely high. Their documented long-horizon degradation should matter little at depth 1.

### Gaps
- No results found for DeepSeek-R1-Distill-Qwen-1.5B/7B, Qwen3-1.7B thinking, or Phi-4-reasoning on 3D rotation or cube tasks.
- QwQ-32B and Qwen3-32B/235B thinking results on text cube rotation were not found (QwQ appears only on a non-spatial game leaderboard).

## Known theoretical and empirical limits: transformers and state tracking / permutation composition (S5)

### Takeaway
Theory says fixed-depth transformers (and Mamba/S4-style SSMs) cannot solve permutation composition over S5 (or any non-solvable group) in a single forward pass for arbitrary lengths, assuming TC⁰ ≠ NC¹. Chain of thought with a linear number of steps removes this barrier by letting the model emit the state after each step. Empirically, trained transformers need depth that grows with sequence length, and fine-tuned LMs learn a parallel associative-scan mechanism rather than step-by-step simulation.

### Cited Findings
- **Merrill, Petty & Sabharwal, "The Illusion of State in State-Space Models"** (arXiv 2404.08819, Apr 2024; ICML 2024):
  - S4, Mamba, and related SSMs, like transformers, lie in (L-uniform) TC⁰ and so "cannot solve simple state-tracking problems like permutation composition." They are "provably unable to accurately track chess moves with certain notation, evaluate code, or track entities in a long narrative." — [Illusion of State, arXiv](https://arxiv.org/html/2404.08819v3); [PMLR](https://proceedings.mlr.press/v235/merrill24a.html)
  - The word problem of every finite non-solvable group is NC¹-complete (Barrington). S5 is the canonical example, e.g., "swap ball 1 and 3, swap ball 3 and 5… where does ball 5 end up?" — [Illusion of State](https://arxiv.org/html/2404.08819v3)
  - Experiments: transformers, S4, and Mamba "require depths monotonically increasing" with sequence length to reach >90% on group-multiplication problems (A5, A4×Z5, etc.). RNNs and the paper's input-dependent S4 variant solve arbitrary lengths with one layer. — [Illusion of State, Fig. 3](https://arxiv.org/html/2404.08819v3)
- **Merrill & Sabharwal, "The Expressive Power of Transformers with Chain of Thought"** (arXiv 2310.07923; ICLR 2024):
  - With O(log n) intermediate steps, transformers stay within L. With Θ(n) steps (and projected pre-norm), they can "simulate automata (NC¹-complete), which cannot be done without intermediate steps unless TC⁰ = NC¹." Polynomial steps give exactly P.
  - "The core challenge in simulating an automaton is recurrence, which cannot be done without decoding steps."
  - Source: [Expressive Power of CoT](https://arxiv.org/html/2310.07923)
- **Li, Andreas et al., "(How) Do Language Models Track State?"** (arXiv 2503.02854, Mar 2025; ICML 2025):
  - Fine-tuned GPT-2 and Pythia models (default Pythia-160M; larger runs above 700M in bf16) on S3/S5 permutation composition with length-100 sequences.
  - Models learn either an "associative algorithm" (hierarchical composition across layers, like associative scan) or a "parity-associative algorithm." The authors "fail to find evidence for either step-by-step simulation or fully parallel composition."
  - "model architecture and initialization, rather than model size, are the biggest determining factors of what mechanism the model chooses to learn."
  - Source: [(How) Do LMs Track State?](https://arxiv.org/html/2503.02854); [PMLR](https://proceedings.mlr.press/v267/li25r.html); [code](https://github.com/belindal/state-tracking)
- **Exploring State Tracking (Nov 2025):** without CoT, models "only struggle when it comes to following the update statements, due to the lack of access to on-demand memory." Better-performing models show stronger correlation between response length and depth (Llama3-70B + CoT: r = 0.79; Llama3-8B + CoT: r = 0.12). Inference: larger models actually spend more tokens on deeper problems; the 8B model does not. — [Exploring State Tracking](https://arxiv.org/html/2511.10457v1)

### Inferences
- Inference: a 2x2 cube's move group acts as a permutation group on stickers, and the full Rubik's group contains non-solvable subgroups (e.g., it includes A_n-type structure on corners). So theory predicts that composing many cube moves in a single forward pass is impossible for fixed-depth transformers at arbitrary lengths. A one-move scramble involves composing only one generator, so the TC⁰ limit is not the binding constraint at depth 1. The bottleneck for small models is more plausibly learning the correct sticker mapping for each move under the text layout's viewing conventions. This is an inference, not directly tested in the sources.
- Inference: CoT/thinking can in principle let a model write out the post-move sticker state explicitly, one face per step. The theory supports this as the route to multi-move tracking, consistent with large CoT gains on shuffled-object tracking.

### Gaps
- No source found that measures how many layers or parameters a pretrained LLM needs to apply a single fixed permutation of about 24 elements correctly from a text layout, which is the exact one-move cube operation.

## Evidence specific to Rubik's-cube-like group operations (permutation groups) in LLMs

### Takeaway
Within the broader spatial benchmarks reviewed, only SpatiaLite has a Rubik's-cube sub-task: DeepSeek-R1 at 68.4%, o1 at 77.6%, o4-mini at 74.5%, and open-source VLMs at chance on 3×3 state prediction after a move sequence. The rest of the Rubik-like evidence comes from S3/S5 permutation-composition studies (theory plus small fine-tuned models) and cube-orientation tasks (A-Fantasia, cube rolling). Dedicated Rubik's benchmarks are covered by another researcher.

### Cited Findings
- **SpatiaLite Rubik's Cube task:** "Starting from a solved 3×3 cube, the model receives a rotation sequence (using U, D, L, R, F, B notation) and must predict the final cube state." Scoring uses an LLM-as-parser to extract the structured state. Accuracy: human 92.3; o1 77.6; o4-mini 74.5; DeepSeek-R1 68.4; Gemini 2.5 Pro 67.3; GPT-4o 53.8; Qwen2.5-VL-72B 31.1; Qwen2.5-VL-7B 20.1 (chance 16.7–26.6). — [SpatiaLite](https://arxiv.org/html/2511.13782)
- **Small fine-tuned transformers on S5:** GPT-2 and Pythia from 160M up learn associative-scan-style permutation composition when fine-tuned on 1M synthetic S3/S5 sequences. This shows small transformers can learn permutation tracking with direct supervision, while non-fine-tuned pretrained LLMs largely cannot do it zero-shot. — [(How) Do LMs Track State?](https://arxiv.org/html/2503.02854)
- **GSU (Mar 2026):** the authors suggest "fully fine-tuning a small LM or LORA fine-tuning a small LLM show potential to match frontier model performance" on text grid spatial tasks. Their LoRA run on Llama-8B initially reduced performance on some settings. — [GSU](https://arxiv.org/html/2603.17333)

### Inferences
- Inference: across these sources, rough tiers for zero-shot (no task fine-tuning) text cube-rotation/permutation simulation:
  - Chance: ≤8B open models, with or without thinking.
  - Partial: 70B-class models and GPT-4o-class non-reasoning models, about 50–55% on 3×3 Rubik state prediction and 1–3-rotation cube tasks.
  - Reliable at short horizons: frontier reasoning models (o1/o3/o4-mini/GPT-5/DeepSeek-R1/Gemini 2.5 Pro), about 68–98% on cube rolling and Rubik's state prediction.
  - So a model that zero-shot recognizes "one face turn from solved" from a text sticker layout and outputs the inverse move should be expected at the DeepSeek-R1 / o-series level, not at Qwen3-4B. This is extrapolated from adjacent tasks, not a direct measurement of the 2x2 one-move task.
- Inference: the fine-tuning evidence (Pythia-160M learning S5; GSU's suggestion about small LMs) implies the capability ceiling for 0.6B–4B models under targeted training is not set by size alone. That is a training-signal question for the RL researcher, not a zero-shot capability question.

### Gaps
- No source evaluated 2x2 cubes, or any cube described as a sticker-layout net (faces as 2×2 grids with viewing conventions), within the broader spatial benchmarks reviewed.
- No source isolates whether failures stem from reading the net layout (perception-in-text) versus applying the move. STARE's perception probe on cube nets (GPT-4o 57.4 on "Folded?" 3D perception) hints that reading the net in 3D is itself a bottleneck ([STARE](https://arxiv.org/html/2506.04633v1)), but that probe is vision-based.
