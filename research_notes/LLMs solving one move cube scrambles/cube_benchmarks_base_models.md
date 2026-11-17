# Off-the-shelf LLMs solving 1-move and few-move Rubik's cube scrambles from text (no task-specific fine-tuning)

Scope note: every number below is from an evaluation without task-specific fine-tuning, unless it is explicitly flagged as a baseline. Read every result with two caveats in mind:
- **Cube size.** Almost every published benchmark uses the 3x3x3 cube. The only 2x2x2 evaluations found are XoT and Sys2Bench, which share the same dataset.
- **Input type.** Some evaluations give the model the *cube state* (stickers). Others give only the *scramble sequence*, which can be solved by reversing it and is far easier. Only state-based inputs match the user's setup.

---

## Q1. Which benchmarks or papers test LLMs on Rubik's cube solving from text, and how are they set up?

### Takeaway
Six relevant evaluations exist from 2023 to 2026. Two of them (CubeBench, ICLR 2026, and Cube Bench, EMNLP 2026) report results at optimal depths 1 to 4 on a 3x3 cube with text-state input. RubiksBench (Oct 2026) is the most current leaderboard, but its easiest level is a 3-move sanity check. The only 2x2 data comes from XoT and Sys2Bench, on scrambles solvable in 4 moves or fewer, and there almost every model scores 0 to 1%. No benchmark found reports per-model accuracy at *exactly* depth 1 for a 2x2 with a free-form move answer.

### Cited Findings

**CubeBench (Gao, Zhang, … Wang; Princeton/Tsinghua). arXiv 2512.23328, Dec 2025. ICLR 2026.**
- **State representation (Tier 1, "Full Symbolic").** A 54-character string with one colour letter per facelet (W/R/B/O/G/Y). Tier 2 is a 2D unfolded-net *image*. Tier 3 is partial image views (face or vertex) — [ICLR paper PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **Depth definition.** Depth is the *verified optimal* solution length: a solution of length d exists and none of length d−1. "Short-Horizon" means depths 1, 2, 3 and 4. "Long-Horizon" means depths 8, 12, 16 and 20 — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **Test size.** 5 states per depth level, so the short-horizon split per modality is 20 cases (4 depths × 5 states). A pass rate of 0.05 therefore means 1 cube out of 20 — [ICLR PDF, App. G](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **Protocol.** A ReAct agent loop (Thought, Code, Observation) with at most 20 steps and a 30-minute timeout. The "Basic Agent" has `make_move` and `get_observation` tools. In the main ("Code") setting it may also write and run Python, so it can program its own search. A "No-Code" ablation forces the model to output a pre-planned move list — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf); [project page](https://cubebench.c7w.tech/)

CubeBench Table 2, Full Symbolic (text), short horizon (depths 1–4), Code setting:

| Model | Pass rate |
| --- | --- |
| GPT-5 (OpenRouter `openai/gpt-5`, unspecified reasoning effort) | 0.75 |
| MLP trained with policy gradient (baseline) | 0.75 |
| gpt-oss-120b | 0.20 |
| Grok-4 | 0.20 |
| Kimi K2 (listed as "2024-09-05", probably the 0905 release) | 0.15 |
| Gemini 2.5 Pro | 0.10 |
| DeepSeek-R1-0528 | 0.05 |
| Claude Sonnet 4 | 0.05 |
| Qwen3-Max | 0.05 |
| DeepSeek-V3.1 | 0.05 |
| doubao-seed-1-6-vision | 0.05 |
| InternVL-3-78B | 0.00 |
| Qwen2.5-VL-72B-Instruct | 0.00 |
| kimi-vl-a3b-thinking | 0.00 |
| GPT-4o | 0.00 |
| GLM-4.5V | 0.00 |
| Gemma-3-27B-IT | 0.00 |
| Seed-OSS-36B-Instruct | 0.00 |

Every model scores 0.00 on long-horizon tasks — [ICLR PDF Table 2](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)

CubeBench Table 6, No-Code ablation (Full Symbolic, short horizon). Each cell is No-Code pass rate, then the Code-setting pass rate for comparison:

| Model | No-Code | Code |
| --- | --- | --- |
| Grok-4 | 0.30 | 0.20 |
| GPT-5 | 0.25 | 0.75 |
| Gemini 2.5 Pro | 0.15 | 0.10 |
| GPT-4o | 0.05 | 0.00 |
| gpt-oss-120b | 0.00 | 0.20 |
| Kimi-K2-0905 | 0.00 | 0.15 |
| Claude Sonnet 4 | 0.00 | 0.05 |
| DeepSeek-V3.1 | 0.00 | 0.05 |
| DeepSeek-R1-0528 | 0.00 | 0.05 |
| Qwen3-Max | 0.00 | 0.05 |
| GLM-4.5V | 0.00 | 0.00 |

Source: [ICLR PDF App. D](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)

- **Depth-wise result (App. E, Fig. 6, 3 trials per case).** The figure values are not in the text. Its description: "top-tier models capable of systematic search (e.g., GPT-5) maintain high accuracy across Depths 1–4… less capable models (e.g., Grok-4) succeed at Depth 1 via direct policy but degrade immediately at Depth 2." With visual inputs, "agents can manage Depth 1 tasks, [but] we observe a drop starting at just Depth 2" — [ICLR PDF App. E](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **Cost.** One full 160-configuration run on GPT-5 used 59.3M tokens (about $153) — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- Code: [GitHub Princeton-AI2-Lab/CubeBench](https://github.com/Princeton-AI2-Lab/CubeBench)

**Cube Bench (Anand & Shareghi). arXiv 2512.20595, 23 Dec 2025. EMNLP 2026 main conference.**
- **Setup.** A 3x3 cube. Each item comes as a rendered image plus an "authoritative textual state" (an ASCII net with w/y/o/r/g/b tokens, or a URFDLB facelet string) — [arXiv HTML](https://arxiv.org/html/2512.20595v1); [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1259/)
- **Depths and decoding.** Depths are optimal distances computed by IDA* in the half-turn metric. Tests run at depths 1–3 (with some at d=5). Decoding is greedy (temperature 0) on vLLM, with strict one-line parsing — [arXiv HTML](https://arxiv.org/html/2512.20595v1)
- **Optimal Move Prediction task (most relevant here).** The cube is exactly 1 move from solved. The model gets 4 candidate moves (A–D): one is the inverse of the scramble and three are legal distractors. The model must answer with a letter only ("Think silently; do not reveal reasoning"). Chance is 25% — [arXiv HTML §4.2, App. C.3](https://arxiv.org/html/2512.20595v1)

Cube Bench Table 2, depth-1 Top-1 accuracy (with parse rate):

| Model | Text-only | Image+Text | Image-only |
| --- | --- | --- | --- |
| Gemma 3-27B | 31% (parse 100) | 33% | 27% |
| GLM-4.5V | 28% (parse 96) | 31% | 21% |
| Llama 4-Scout-17B-16E | 25% (parse 100) | 18% | 16% |
| Qwen2.5-VL-7B | 26% (parse 100) | 19% | 18% |
| Qwen2.5-VL-32B | 26% (parse 100) | 28% | 27% |
| Qwen3-VL-30B-A3B-Thinking | 32% (parse 77) | 23% | 19% |
| Gemini 2.5 Pro | 80% (parse 100) | 96% | 92% |

Source: [arXiv HTML Table 2](https://arxiv.org/html/2512.20595v1)

- **Causal Move-Effect task (Table 4).** The model predicts whether a move decreases, leaves unchanged or increases distance-to-solved. Cohen's κ at d=1/2/3:
  - Gemini 2.5 Pro: 0.680 / 0.475 / 0.439 (accuracy 79 / 65 / 62%).
  - Every open-weight model sits near 0, for example Qwen3-VL-30B-A3B-Thinking at −0.029 / −0.034 / 0.022.

  Source: [arXiv HTML Table 4](https://arxiv.org/html/2512.20595v1)
- **Closed-loop step-by-step multiple choice.** "Performance degrades sharply with depth… even the best model falls steeply." At d=1, κ correlates with closed-loop teacher adherence at Pearson r=0.997. The exact per-model teacher-adherence and perfect-solve numbers are in Fig. 2 and were not extracted — [arXiv HTML §4.5](https://arxiv.org/html/2512.20595v1)
- Code: [github.com/dana-23/cube-bench](https://github.com/dana-23/cube-bench)

**RubiksBench (Brian Briscoe). Live leaderboard; blog post 29 Oct 2026; board updated 25 Oct 2026.**
- **Input.** All 54 stickers of a 3x3 laid out as an unfolded net. Each face is labelled, and the prompt spells out the orientation convention for every face. Stickers are letters for their home face (U/R/F/D/L/B). The prompt ends with "Do not copy any example" — [rubiksbench.com](https://rubiksbench.com/)
- **Protocol.** One OpenRouter request, no tools, one reply, temperature 0. Scramble lengths are 3, 6, 10 and 20 moves (scramble length, not verified optimal depth).
  - 3 moves is an unranked sanity check: up to 5 cubes, and one solve counts as a pass.
  - 6, 10 and 20 moves get 10 cubes each.
  - A model must pass one length to move on to the next.

  Source: [rubiksbench.com/about](https://rubiksbench.com/about/)
- **Only reasoning models are ranked.** "I tried non-reasoning models early on. They all failed, so I dropped them." No numbers are given for those runs — [rubiksbench.com/about](https://rubiksbench.com/about/)
- **6-move results (best setting per model):**
  - GPT-6 Astra 10/10, GPT-6.1 Sol 10/10, Kimi K3.1 Pro 9/10, GPT-5.6 Sol 7/10.
  - Claude Opus 5.5 5/10, Gemini 4 Argon 5/10, Claude Sonnet 5.5 4/10, Claude Opus 5 4/10.
  - GLM 5.3 FlashX 2/10, GPT-6 Sol 2/10, Claude Fable 5.1 2/10, Grok 4.7 1/10.
  - 0/10: Claude Haiku 5.5, Claude Sonnet 5, Gemini 3.1 Pro Preview, Gemini 3.8 Flash, all DeepSeek V4/V4.1 variants, Qwen3.8 27B, Qwen3.8 Flash, Qwen3.8 Max Prime, Kimi K3, GPT-6 Luna / Luna Pro, Mistral Large 4, Grok 4.6, GLM 5.3 Flash, Muse Wonder, Muse Spark 1.3, Mercury 3, Hy4 Preview, S Space Bunny Alpha.

  "12 of 34 models solved even one of the 10 cubes" — [rubiksbench.com](https://rubiksbench.com/)
- **Longer scrambles.** At 20 moves: GPT-6 Astra 9/10, GPT-6.1 Sol 8/10, Kimi K3.1 Pro 7/10. The author says run-to-run noise is about ±2 out of 10 even at temperature 0 — [blog mirror](https://wpnews.pro/news/i-tested-39-llms-on-solving-rubik-s-cubes-with-no-tools) (original: brianbriscoe.dev/blog/i-tested-39-llms-on-solving-rubiks-cubes)
- **Coverage.** 39 models were tested in total, and 34 appear on the 6-move board — [blog mirror](https://wpnews.pro/news/i-tested-39-llms-on-solving-rubik-s-cubes-with-no-tools); [rubiksbench.com](https://rubiksbench.com/)

**Reasoning Gym (open-thought), `rubiks_cube` task. arXiv 2505.24760, NeurIPS 2025 Datasets & Benchmarks spotlight.**
- **Format.** A 3x3 cube shown as an unfolded colour-letter net, for example "You see a size 3 Rubik's cube. It is arranged this: …". The model must answer in Singmaster notation without combining steps ("do not write 'U2'") — [NeurIPS PDF](https://papers.nips.cc/paper_files/paper/2025/file/528d56195a2c77c808494c86fa7c77ad-Paper-Datasets_and_Benchmarks_Track.pdf)
- **Difficulty settings.** The zero-shot "easy" config uses `cube_size: 3`, scramble steps 3–10. "Hard" uses cube_size 5 and 25–50 steps — [NeurIPS PDF App. A.3](https://papers.nips.cc/paper_files/paper/2025/file/528d56195a2c77c808494c86fa7c77ad-Paper-Datasets_and_Benchmarks_Track.pdf)
- **Results.** Per-task scores are only in Figures 7 and 8. The text says "even the top model (o3-mini) falters on long-horizon puzzles such as rush_hour, rubiks_cube and rotten_oranges" for the hard setting. The models evaluated include o3-mini, DeepSeek-R1, Grok 3 Mini, QwQ-32B, Llama 4 Maverick, Claude 3.5 Sonnet and Gemma 3 27B — [NeurIPS PDF](https://papers.nips.cc/paper_files/paper/2025/file/528d56195a2c77c808494c86fa7c77ad-Paper-Datasets_and_Benchmarks_Track.pdf); [arXiv HTML](https://arxiv.org/html/2505.24760v2)

**Sys2Bench (divelab). arXiv 2502.12521, 18 Feb 2025.** Planning task: "Unscramble a scrambled 2×2 Rubik's Cube", using the dataset from Ding et al. 2024 (XoT).
- Chain-of-thought accuracy on the 2x2: LLaMA 3.1 8B 0.6%, 70B 0.0%, 405B 0.0%, GPT-4o-mini 0.6%, GPT-4o 0.0%.
- Self-consistency@5, Tree of Thought and RAP all score 0.0–0.6%.
- Reasoning models (direct input-output prompting, zero-shot): o1-mini 0.0%, o1 0.6%.

Source: [Sys2Bench PDF Tables 2–3](https://www.arxiv.org/pdf/2502.12521)

**XoT, "Everything of Thoughts" (Ding et al.). arXiv 2311.04254, Nov 2023, revised later. Source of the 2x2 dataset above.**
- **Dataset.** 2x2 Pocket Cube scrambled with 5 random actions. 183 test cases, all "solvable within 4 steps". The action space is cut to 9 moves {U, U', U2, R, R', R2, F, F', F2}, and colours are encoded as numbers. Direct prompting uses one in-context example — [arXiv 2311.04254](https://arxiv.org/abs/2311.04254)
- **Results (Table 7).**
  - GPT-3.5: direct prompting 1.09%, chain-of-thought 0.00%, CoT self-consistency 0.00%, Tree of Thought (b=3) 17.49%.
  - GPT-4: direct prompting 1.09%, chain-of-thought 1.09%, CoT self-consistency 1.09%, Tree of Thought (b=1) 11.48%, Tree of Thought (b=3) 19.57%, Graph of Thought (k=1) 18.03%.
  - Not comparable: XoT's own method with external search reaches 77.6% or more.

  Source: [arXiv 2311.04254](https://arxiv.org/abs/2311.04254)

**"Empirical Evidence of Complexity-Induced Limits in LLMs on Finite Discrete State-Space Problems" (Utsho et al., Univ. of Rajshahi). arXiv 2604.13371, Apr 2026.**
- **Input is the scramble sequence, not the state.** Table 4 lists "Rubik's Cube (3×3) | Search/Spatial | Scramble sequence | Move sequence" — [arXiv HTML](https://arxiv.org/html/2604.13371v1)
- **Results.** "All models solve Levels 1–3 with high stability." Failures begin at Level 4, and DeepSeek V3.2 is the only model that solves Level 6. The models are GPT-5 Pro, Gemini 3 Pro Preview, Claude 3.7 Sonnet, Kimi K2 Thinking, Qwen Plus (thinking) and DeepSeek V3.2 — [arXiv HTML §5.1.7](https://arxiv.org/html/2604.13371v1)

**Anecdotal: Phillip Mortimer, LinkedIn, ~Oct 2024.**
- A 3x3 shown as a 54-character URFDLB-style linear string. "Even a scramble 1 move from solved… is difficult for o1. It can sometimes get close, perhaps identifying the correct face to rotate, but getting the direction wrong" (o1-preview). No accuracy count is given — [LinkedIn post](https://www.linkedin.com/posts/phillip-mortimer_rubikscube-genai-activity-7254129363070119936-NFNq)

### Inferences
- The closest published analogue to the user's task (2x2, sticker text, free-form moves, depth 1) does not exist. The nearest matches are:
  - CubeBench: a 3x3 with depths 1–4 pooled, in an agent loop.
  - Cube Bench: a 3x3 at depth 1, but as 4-way multiple choice.
  - XoT and Sys2Bench: a 2x2 at depths up to 4, with depth not broken out.
- The 2604.13371 "Levels 1–3 all pass" result should not be read as models solving shallow cube *states*. With a scramble-sequence input, inverting the sequence is a string operation.
- The sticker-state version is categorically harder. Every state-based benchmark shows far lower success than that paper does.

### Gaps
- No source gives an exact per-model pass rate at depth 1 alone for free-form solving. CubeBench pools depths 1–4 in Table 2, and its per-depth Fig. 6 values were not readable in text.
- Reasoning Gym's per-model `rubiks_cube` easy-setting numbers exist only in Figures 7 and 8 of the paper. I could not extract them as text.
- No "SpinBench", "RubikBench" or BIG-bench Rubik's task with depth-1 results turned up in these searches. (SPIN-Bench is a separate planning benchmark mentioned by CubeBench, and it does not appear to include a cube task.)

---

## Q2. Which models solve 1-move (and 2–3-move) scrambles, and which fail?

### Takeaway
Reliable depth-1 solving from a sticker-state *text* input has been shown only for frontier closed reasoning models: Gemini 2.5 Pro scores 80% on the 4-way multiple-choice depth-1 test, and GPT-5 scores 0.75 on pooled depths 1–4 when it can write code. Every open-weight model tested at depth 1 is at or near chance: 25–32% on the 4-way multiple choice, and 0–1 cube out of 20 on CubeBench short-horizon without code. That list includes Qwen3-VL-30B-A3B-Thinking, Gemma 3 27B, Llama 4 Scout, Qwen2.5-VL-7B and 32B, and GLM-4.5V.

### Cited Findings
- **Gemini 2.5 Pro (closed, thinking).** At depth 1, 80% text-only, 96% image+text and 92% image-only on 4-option optimal-move selection with chance at 25%. This is the only model in Cube Bench that is clearly above chance — [Cube Bench Table 2](https://arxiv.org/html/2512.20595v1)
- **Open-weight models at depth 1 (text-only, same task):**
  - Gemma 3-27B 31%, Qwen3-VL-30B-A3B-Thinking 32% (but only 77% parse compliance), GLM-4.5V 28%.
  - Qwen2.5-VL-7B 26%, Qwen2.5-VL-32B 26%, Llama 4-Scout-17B 25%.
  - The authors: "most open-weights show 20-35%"; "several models… still hover near chance."

  Source: [Cube Bench Table 2](https://arxiv.org/html/2512.20595v1)
- **CubeBench short horizon, Full Symbolic, no-code (pure model reasoning, 20 cases):**
  - Grok-4 0.30 (6/20), GPT-5 0.25 (5/20), Gemini 2.5 Pro 0.15 (3/20), GPT-4o 0.05 (1/20).
  - 0/20: gpt-oss-120b, Kimi-K2-0905, Claude Sonnet 4, DeepSeek-V3.1, DeepSeek-R1-0528, Qwen3-Max, GLM-4.5V.

  Source: [CubeBench Table 6](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **Depth 1 versus depth 2.** Grok-4 "succeed[s] at Depth 1 via direct policy but degrade[s] immediately at Depth 2". GPT-5 keeps "high accuracy across Depths 1–4" when it can run code search — [CubeBench App. E](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **Models that solved zero of 20 short-horizon text cases even with code execution:** GPT-4o, Gemma-3-27B-IT, Seed-OSS-36B-Instruct, Qwen2.5-VL-72B-Instruct, InternVL-3-78B, GLM-4.5V and kimi-vl-a3b-thinking — [CubeBench Table 2](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **o1-preview at depth 1 (3x3, text):** "sometimes get close… identifying the correct face… but getting the direction wrong" (anecdotal, no count) — [Mortimer, LinkedIn](https://www.linkedin.com/posts/phillip-mortimer_rubikscube-genai-activity-7254129363070119936-NFNq)
- **2x2 at depth 4 or less:** GPT-4 1.09%, GPT-3.5 1.09% (direct prompting) — [XoT](https://arxiv.org/abs/2311.04254). o1 0.6%, o1-mini 0.0%, GPT-4o 0.0%, GPT-4o-mini 0.6%, LLaMA 3.1 8B 0.6%, 70B 0.0%, 405B 0.0% (chain-of-thought) — [Sys2Bench](https://www.arxiv.org/pdf/2502.12521)
- **RubiksBench 3-move sanity check (3x3).** 34 of the 39 models tested appear on the 6-move board, which means they solved at least 1 of at most 5 three-move cubes. Some of those 34 then scored 0/10 at 6 moves, among them Qwen3.8 27B, Claude Haiku 5.5, Gemini 3.8 Flash and the DeepSeek V4 Flash variants. Solvers "work out the three moves from the cube itself, then play them backwards." Mistral Large 4 thought for 238,587 tokens on one 3-move cube without settling what a single U turn does — [rubiksbench.com](https://rubiksbench.com/); [blog mirror](https://wpnews.pro/news/i-tested-39-llms-on-solving-rubik-s-cubes-with-no-tools)

### Inferences
- **Upper bounds on depth 1.** In CubeBench, any model at 0.00 on short horizon solved 0 of its 5 depth-1 cubes. Any model at 0.05 solved at most 1 depth-1 cube, or 20% of depth 1 if that solve was at depth 1.
- **Implied 3-move failures on RubiksBench.** The gating rule suggests about 5 of 39 models failed the 3-move check outright. GPT-5 Nano is a likely candidate: the blog quotes it refusing for want of "a precise mapping of each sticker position." This is inferred from the board count and the refusal quote, not stated.
- **Capability threshold.** Reliable depth-1 solving from a sticker state appears only somewhere around Gemini-2.5-Pro or GPT-5 capability in 2025, and later in closed frontier reasoning models. Open models up to about 30B (MoE or dense, thinking or not) were at chance at depth 1 on a 3x3 even with a 4-way multiple-choice crutch. That fits the user's observation that base Qwen3-0.6B, 1.7B and 4B never solve depth 1.
- **Calibration against chance.** The user's README says a uniformly random policy solves about 16% at depth 1 on their 2x2 multi-turn environment. In Cube Bench's 4-way format, chance is 25%. So "26–32%" for open models is close to random.

### Gaps
- No per-model depth-2 or depth-3 *solve* rates were extracted in text. Cube Bench reports closed-loop metrics at d=2 and d=3 only in Fig. 2. CubeBench pools depths 1–4.
- No source evaluates the Qwen3 dense family (0.6B to 32B) or Qwen2.5-Instruct small models on cube solving from state without fine-tuning.

---

## Q3. Do reasoning models do markedly better than non-reasoning models at shallow depths?

### Takeaway
At the frontier, yes: Gemini 2.5 Pro, GPT-5 and Grok-4 lead clearly. But "reasoning mode" alone is not enough. DeepSeek-R1-0528, gpt-oss-120b, Kimi-K2 and Qwen3-VL-30B-A3B-Thinking are at or near zero without code. Thinking also introduces a distinct failure, running out of budget, which RubiksBench attributes to about 30% of failures.

### Cited Findings
- **CubeBench no-code, short horizon, text.**
  - Reasoning models: Grok-4 0.30, GPT-5 0.25, Gemini 2.5 Pro 0.15, DeepSeek-R1-0528 0.00, gpt-oss-120b 0.00.
  - Non-reasoning models: GPT-4o 0.05, DeepSeek-V3.1 0.00, Claude Sonnet 4 (thinking mode not specified) 0.00.

  Source: [CubeBench Table 6](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **Code inflates reasoning-model scores.** With code, GPT-5 rises from 0.25 to 0.75 and gpt-oss-120b from 0.00 to 0.20. "The code-based search compensates for limited internal planning." GPT-5 wrote beam search (width 1,500) and iterative-deepening DFS, using permutations it learned by probing the environment — [CubeBench App. D, L.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **Cube Bench depth 1, text-only.** Gemini 2.5 Pro (thinking) scores 80%, while the open thinking model Qwen3-VL-30B-A3B-Thinking scores 32%, close to non-thinking peers at 25–31%. Reflection prompts gave Qwen models +11 to +14 points, but with high "overthinking" flip rates (50–65% of correct answers flipped to wrong). GLM-4.5V lost 15 points — [Cube Bench Tables 2–3](https://arxiv.org/html/2512.20595v1)
- **RubiksBench:** "Reasoning models only. I tried non-reasoning models early on. They all failed" — [rubiksbench.com/about](https://rubiksbench.com/about/)
- **RubiksBench: more thinking is not always better.** Anthropic models do better at *lower* effort because it "forces them to stop and commit." OpenAI models "nearly always stop and answer, so more thinking helps them." Kimi K3 (max) and Hunyuan Hy4 (high) ran out of budget on 9 and 10 of 10 cubes. At low effort they answered all 10 and got all 10 wrong — [rubiksbench.com/about](https://rubiksbench.com/about/); [blog mirror](https://wpnews.pro/news/i-tested-39-llms-on-solving-rubik-s-cubes-with-no-tools)
- **Sys2Bench, 2x2 at depth 4 or less:** o1 0.6% and o1-mini 0.0%, against GPT-4o 0.0%. "Similar to LLMs, LRMs also struggle with the Rubik's Cube task" — [Sys2Bench Table 3](https://www.arxiv.org/pdf/2502.12521)
- **Reasoning Gym:** reasoning models (o3-mini 63.5% average, DeepSeek-R1 59.5%) beat non-reasoning ones (Llama 4 Maverick 41.5%, Claude 3.5 Sonnet 40.3%) *across all tasks*. But o3-mini "falters on… rubiks_cube" in the hard setting. No per-task easy number was extracted — [Reasoning Gym summary](https://summary-of-some-paper-in-cuda.readthedocs.io/en/latest/evaluation/REASONINGGYM-ReasoningEnvironmentsforReinforcementLearningwi/); [NeurIPS PDF](https://papers.nips.cc/paper_files/paper/2025/file/528d56195a2c77c808494c86fa7c77ad-Paper-Datasets_and_Benchmarks_Track.pdf)

### Inferences
- Reasoning helps only once the base model has an accurate internal move model, that is, it knows exactly which stickers U, R and F permute and in which direction. Below that level, longer thinking mostly produces long, inconsistent simulations that end in a truncated or wrong answer. This matches the user's Qwen3-4B thinking-mode observation and the RubiksBench "thinking itself to death" category.

### Gaps
- No controlled same-model ablation (thinking on versus off) on shallow cube states was found, for example Qwen3 with `enable_thinking` true versus false. Claude extended thinking and the Gemini 2.5 Flash thinking budget were not evaluated at depth 1 in any source found.

---

## Q4. What is the smallest open-weight model reported to solve 1-move scrambles without fine-tuning?

### Takeaway
None found with a state-based input. No published evaluation shows an open-weight model reliably solving a depth-1 cube from a sticker-state text input without fine-tuning.

### Cited Findings
- **Cube Bench, depth-1 text-only 4-way multiple choice.** The best open-weight result is Qwen3-VL-30B-A3B-Thinking at 32% (chance 25%, 77% parse). Next are Gemma 3-27B at 31%, Qwen2.5-VL-7B at 26% and Llama 4-Scout at 25%. None is meaningfully above chance — [Cube Bench Table 2](https://arxiv.org/html/2512.20595v1)
- **CubeBench short horizon (depths 1–4).** gpt-oss-120b reaches 0.20 and DeepSeek-R1-0528 and DeepSeek-V3.1 reach 0.05, but *only* with code execution. All three score 0.00 in the no-code setting. Open models at 0.00 even with code: Gemma-3-27B-IT, Seed-OSS-36B-Instruct, Qwen2.5-VL-72B, InternVL-3-78B, GLM-4.5V and kimi-vl-a3b-thinking — [CubeBench Tables 2, 6](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **2x2 at depth 4 or less, chain-of-thought.** LLaMA 3.1 8B 0.6%, 70B 0.0%, 405B 0.0% — [Sys2Bench Table 2](https://www.arxiv.org/pdf/2502.12521)
- **RubiksBench, 3-move check (3x3).** Qwen3.8 27B, GLM 5.3 Flash and the DeepSeek V4 Flash variants appear on the 6-move board, which implies at least one 3-move solve out of at most 5. All of them scored 0/10 at 6 moves — [rubiksbench.com](https://rubiksbench.com/)
- **Scramble-sequence input (not state).** DeepSeek V3.2 (open-weight, about 671B MoE) and the other models solved Levels 1–3 — [arXiv 2604.13371](https://arxiv.org/html/2604.13371v1)

### Inferences
- **Smallest open model with any shallow-cube success.** If Qwen3.8 27B is open-weight (not verified here), it is the smallest model with any reported shallow-cube success: at least 1 of 5 or fewer 3-move 3x3 cubes, in reasoning mode at xhigh effort. That is a weak pass, not reliable solving. On a two-sided Wilson-style reading, one success in five is consistent with a true rate anywhere from about 1% to 60% or more.
- **Below ~30B.** No model under about 30B parameters has any reported above-chance depth-1 result. The user's 0.6B–4B Qwen3 failures fit everything published. An RL starting point at that size should be expected to be at or below random-policy level.

### Gaps
- No sources found on Qwen3-0.6B/1.7B/4B/8B/14B/32B, Qwen2.5-0.5B/1.5B/3B/7B-Instruct, Phi-4, Llama-3.2-1B/3B or similar small models attempting depth-1 cube states zero-shot.
- I did not verify whether Qwen3.8 27B and GLM 5.3 Flash (RubiksBench) are open-weight, or which exact 3-move cubes each solved.

---

## Q5. Reported failure modes

### Takeaway
Five failure modes recur across sources:
- copying memorised or popular algorithm moves instead of reading the state,
- getting the turn direction wrong (choosing the inverse),
- mis-mapping sticker indices or face orientation,
- refusing to answer,
- running out of thinking budget while simulating the cube.

All of them match what the user saw with Qwen3.

### Cited Findings
- **Copying popular moves or sequences.** Sys2Bench measured how often generated moves match the top-5 most popular moves in online solutions: GPT-4o 75%, o1-mini about 90%, o1 about 20% — [Sys2Bench Fig. 3](https://www.arxiv.org/pdf/2502.12521)
- **Prompt-level evidence of copying.** RubiksBench's prompt explicitly says "Do not copy any example — work out the actual sequence for the cube shown above" — [rubiksbench.com](https://rubiksbench.com/)
- **Direction (inverse) confusion at depth 1.** o1-preview identified the correct face but "getting the direction wrong" — [Mortimer, LinkedIn](https://www.linkedin.com/posts/phillip-mortimer_rubikscube-genai-activity-7254129363070119936-NFNq)
- **Wrong internal mapping of stickers.** gpt-oss-120b had "an incorrect mapping of the cube's indices to its symbolic representation." It recognised that "earlier mappings had mistakes" but introduced new errors — [CubeBench App. L](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **Bypassing spatial reasoning by parsing.** Models "attempt to bypass direct spatial reasoning in favor of a parsing-based approach whenever possible." Performance collapses when the layout makes parsing infeasible (vertex view) — [CubeBench §4.3](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1f9962f76581ce8bf38d04c6d6c96b1-Paper-Conference.pdf)
- **Breakdown of RubiksBench failures** (all lengths, reasoning models):
  - about 45% wrong legal move lists,
  - about 20% refusals ("I cannot reliably solve this specific Rubik's Cube state without computational tools" from DeepSeek V4.1 Flash; Grok 4.7 claiming an "unreachable" parity),
  - about 30% ran out of thinking budget.
  - Example: Mistral Large 4 on a 3-move cube said "Wait" 543 times. Hunyuan Hy4 repeated "R row?" 15,912 times.

  Source: [blog mirror](https://wpnews.pro/news/i-tested-39-llms-on-solving-rubik-s-cubes-with-no-tools)
- **Short optimal-style answers fail; long answers solve.** On 6-move cubes, answers of 20 moves or fewer solved 9% of the time (17 of 180). Answers of 50 moves or more solved 56% (54 of 97). Strong models switch to layer-by-layer methods because each step can be checked — [blog mirror](https://wpnews.pro/news/i-tested-39-llms-on-solving-rubik-s-cubes-with-no-tools)
- **Biased move-effect predictions.** Qwen2.5-VL-32B "mostly predicts INCREASE and rarely predicts DECREASE," with κ about 0 or negative. Open models generally show "shallow heuristics (INCREASE bias, DECREASE blind spot)" — [Cube Bench §4.4](https://arxiv.org/html/2512.20595v1)
- **Format compliance.** Qwen3-VL-30B-A3B-Thinking produced correctly formatted output only 77% of the time in text-only mode — [Cube Bench Table 2](https://arxiv.org/html/2512.20595v1)
- **Overthinking under reflection.** Self-reflection flipped 40–78% of correct answers to wrong across open models — [Cube Bench Table 3](https://arxiv.org/html/2512.20595v1)
- **Failing to recover once off-path.** "Once a trajectory stalls or diverges, models rarely recover." No model achieved immediate bounce-back (P(1)=0) — [Cube Bench](https://arxiv.org/html/2512.20595v1)

### Inferences
- **Few-shot examples encourage copying.** XoT's direct-prompting baseline uses one in-context example, and RubiksBench had to add an anti-copying instruction. Few-shot examples of move strings likely invite copying in weak models. For RL, prompts that contain no concrete solution moves, or examples whose moves are randomised per prompt, may reduce this degenerate behaviour.
- **Possible representation choices to test.** The orientation-convention text in RubiksBench's prompt, together with the success of parsing-friendly face views in CubeBench, suggests that how stickers are laid out and labelled matters. Two plausible options are explicit per-face orientation rules and labelling stickers by home face rather than colour. These are hypotheses for the user to test, not cited results.

### Gaps
- No source measured failure-mode frequencies specifically at depth 1 for small open models.
- No study was found that varies the 2x2 text representation (colour letters versus home-face letters versus coordinates) and measures zero-shot depth-1 accuracy.
