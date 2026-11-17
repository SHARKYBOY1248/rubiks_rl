# Fine-tuning and RL-training (small) language models to solve Rubik's cubes and similar permutation puzzles

Scope: training results only (SFT, GRPO, PPO, RLVR). Base-model benchmark results are covered by another researcher. Dates are arXiv or publication dates where known.

## 1. Papers, blogs, and repos that SFT- or RL-train models on Rubik's cube solving (2x2 or 3x3)

### Takeaway
The closest match to the user's setup is SCOUT (arXiv 2601.21754, Jan 2026). It trains Qwen2.5-0.5B/1.5B/3B/7B-Instruct and LLaMA3.1-1B-Instruct on a text 2x2 cube at scramble depths of 1, 2, and 3 random rotations. **SFT on solver trajectories (without reasoning text) followed by multi-turn PPO reached 1.00 success at 1 rotation for every model size, including 0.5B. PPO alone from the instruct model reached only 0.34–0.67.** The other cube-training work either uses tiny from-scratch transformers (CubeLM, Dec 2025, which does SFT on optimal solutions and then GRPO) or reports near-zero accuracy with very little data (Flow of Reasoning, Llama-3-8B, 15 training examples).

### Cited Findings
**SCOUT: "Language-based Trial and Error Falls Behind in the Era of Experience" (arXiv 2601.21754, Jan 2026)**
- Pipeline: small MLP/CNN "scouts" (about 1e-5 B parameters) are trained with DQN or PPO, and their trajectories are turned into multi-turn chat text by a deterministic "Textualizer". The LLM gets SFT on these trajectories (LLaMA-Factory), then multi-turn PPO (RAGEN codebase). — [arXiv 2601.21754](https://arxiv.org/html/2601.21754)
- Rubik's task: "restoring a scrambled 2×2 cube"; difficulty is the "rotation number (or scramble depth), which represents the number of random rotations applied to an intact cube" (Rotation1, Rotation2, Rotation3). — [arXiv 2601.21754](https://arxiv.org/html/2601.21754)
- In the SFT data the thought content "is set to blank", so it is action-only imitation. During RL the model is asked to produce `<think>` blocks. For Rubik's, the RL-trained models "sometimes will directly output their intended action within the thought block". — [arXiv 2601.21754](https://arxiv.org/html/2601.21754)
- PPO settings: RAGEN defaults, 200 steps, clip ratio 0.28, rollout-filter ratio 0.25, one action per turn, max 25 turns, max model length 16384, 8×H100. — [arXiv 2601.21754](https://arxiv.org/html/2601.21754)
- Table 1, Rubik's Rotation1 / Rotation2 / Rotation3 success. Columns: base model, multi-turn PPO only (no SFT), SFT only ("Exploration & Distillation"), SFT + PPO ("Evolving"). — [arXiv 2601.21754](https://arxiv.org/html/2601.21754)
  - Qwen2.5-0.5B-It: base 0.14/0.08/0.03; PPO-only 0.45/0.22/0.11; SFT 0.94/0.95/0.80; SFT+PPO **1.00/0.96/0.84**
  - Qwen2.5-1.5B-It: base 0.11/0.05/0.04; PPO-only 0.67/0.26/0.11; SFT 0.99/0.98/0.81; SFT+PPO **1.00/0.99/0.84**
  - Qwen2.5-3B-It: base 0.14/0.04/0.04; PPO-only 0.34/0.25/0.14; SFT 0.84/0.94/0.89; SFT+PPO **1.00/0.96/0.90**
  - Qwen2.5-7B-It: base 0.30/0.06/0.10; PPO-only 0.49/0.24/0.11; SFT 1.00/0.92/0.90; SFT+PPO **1.00/1.00/0.93**
  - LLaMA3.1-1B-It: base 0.01/0.00/0.00; PPO-only 0.38/0.02/0.09; SFT 1.00/0.96/0.84; SFT+PPO **1.00/1.00/0.85**
  - The scout MLP itself (DQN) scored 1.00/0.96/0.91.
  - Proprietary models with no training: Gemini-2.5-Pro 0.31/0.28/0.16; GPT-5-nano 0/0/0; GPT-OSS-120B 0.19/0.19/0.00.
- The authors state that "in tasks like Rubiks' Cube, the LLMs could already perform well with only SFT that achieves a nearly 90% win rate". They describe RL as refining that base, and as "activating" ability on tasks like Sudoku, where Qwen2.5-3B went from 0.29 after SFT to 0.97 after PPO. — [arXiv 2601.21754](https://arxiv.org/html/2601.21754)
- Cost on Rubik's Rotation3 with Qwen2.5-3B: direct PPO took 24.0 GPU-hours for 200 steps on 8×H100; SCOUT took 9.6 GPU-hours. — [arXiv 2601.21754](https://arxiv.org/html/2601.21754); [project page](https://scout-cs.github.io/)
- A sequential multi-task checkpoint (Qwen2.5-3B-It) scored Rubik's 1.0 / 1.0 / 0.89 at Rotation 1/2/3. — [HF Harryis/SCOUT_multitask](https://huggingface.co/Harryis/SCOUT_multitask)
- Limitation noted by the authors: "In some tasks, we observe the performance degradation after several RL training steps." They also did not test GRPO. — [arXiv 2601.21754](https://arxiv.org/html/2601.21754)
- Code: [github.com/Harry-mic/SCOUT](https://github.com/Harry-mic/SCOUT)

**CubeLM: "Better World Models Can Lead to Better Post-Training Performance" (arXiv 2512.03400, Dec 2025)**
- A from-scratch 8-layer Transformer (8 heads, dimension 512) trained on the 2x2x2 cube. Input: 24 sticker-color tokens (6 colors). Output: the optimal move sequence over 9 moves in Singmaster notation. Intermediate states never appear in the data. — [arXiv 2512.03400](https://arxiv.org/html/2512.03400)
- Data: about 3.67e6 states. The training set of 3,559,560 states is split into two halves of about 1,779,780 each; the validation set has 114,606 states, built so intermediate states don't overlap with training. — [arXiv 2512.03400](https://arxiv.org/html/2512.03400)
- Recipes compared: plain fine-tuning, pretraining on state prediction (predict the cube state after random move sequences, using 24 per-sticker classification heads) followed by fine-tuning, and joint training. Each is then followed by GRPO on the second data split with **binary reward (1 = solved, 0 otherwise)**. — [arXiv 2512.03400](https://arxiv.org/html/2512.03400)
- GRPO hyperparameters: learning rate 1e-5, per-device batch 256, 8 rollouts. The search snippet also reported KL β 0.01 and max length 13. Fine-tuning used learning rate 1e-5 and batch 64. 5 seeds per configuration. — [arXiv 2512.03400](https://arxiv.org/html/2512.03400)
- Findings: GRPO on the second split beat fine-tuning on it, "especially for more complex cube states that require longer rollouts". Models explicitly trained as world models gained more from GRPO. Accuracy means solving within N+3 moves, where N is the optimal solution length. — [arXiv 2512.03400](https://arxiv.org/html/2512.03400)
- Code: [github.com/prakharg55/CubeLM-NeurIPS-MI](https://github.com/prakharg55/CubeLM-NeurIPS-MI)

**Flow of Reasoning (FoR), arXiv 2406.05673 (June 2024; v5)**
- Rubik's task from Ding et al. (2023): 15 training examples, 183 test examples, each solvable in 4 steps; base model Llama-3-8B. — [arXiv 2406.05673](https://arxiv.org/html/2406.05673v5)
- Accuracy: CoT 0.00%; CoT with GPT-4 1.09%; ToT/GoT 0.00%; XoT 4.92%; **SFT 1.82%; SFT + PPO 0.55%**; FoR (GFlowNet-style fine-tuning) 10.87%. — [arXiv 2406.05673](https://arxiv.org/html/2406.05673v5)

**Other cube-training artifacts (smaller, non-peer-reviewed)**
- "GRPO, step by step" blog: a tiny custom Transformer trained from scratch with SFT then GRPO on a cube task. It shows "a full training run—1,838 steps of curriculum from 1-move to 20-move scrambles" and a shaped reward with format, moves, progress, solved, and brevity terms (example weights: solved 1.50, format 0.10). The cube size and final solve rates were not stated in the text I retrieved. — [adamsohn.com/grpo](https://adamsohn.com/grpo/)
- soamikapadia/rubiks-2x2-solver: a 25.4M-parameter 8-layer GPT (dimension 512) trained by imitating an optimal solver on 615K examples, plus DAgger and an auxiliary distance-to-goal value head ("3.5x multiplier on solve rate") and hybrid search. It reports 100% (256/256) on held-out 2x2 cubes with 84.0% per-move accuracy. Input is 24 stickers plus the last 3 moves; output is one of 19 classes. Not an LLM. — [HF model card](https://huggingface.co/soamikapadia/rubiks-2x2-solver)
- A 100k-row dataset from the Reasoning Gym `rubiks_cube` task formatted for verl GRPO exists (reasoning-gym v0.1.19), but no training results are attached. — [HF carbonteq/rg-rubiks_cube-instruct-100k](https://huggingface.co/datasets/carbonteq/rg-rubiks_cube-instruct-100k)

### Inferences
- SCOUT is the most directly transferable evidence for the user (a text 2x2, depth 1–3, Qwen-family models from 0.5B to 7B). It suggests that **a ~0.5B model can reach about 94% at 1 move from SFT alone and 100% after RL**. If the 2x2 renderings are comparable, Qwen3-0.6B with an SFT warm start is a realistic smallest base. This is an inference: the models differ (Qwen2.5 Instruct vs Qwen3), and SCOUT used multi-turn PPO with a critic, not GRPO with LoRA.
- SCOUT's "Rotation N" is N random rotations, not optimal distance, so its depth-2/3 sets may contain some easier states. The user's BFS solver gives exact optimal depth.
- The FoR result (SFT 1.82% with 15 examples) implies that the SFT set needs to be large. SCOUT and CubeLM used thousands to millions of solver trajectories (CubeLM about 1.78M). The exact SCOUT SFT set size was not found.

### Gaps
- I didn't find SCOUT's per-task SFT dataset size, its exact text rendering of the cube, or its reward formula for the Rubik's environment in the retrieved text.
- CubeLM's per-depth accuracy numbers appear only in a figure (Fig. 4); I found no exact numbers in the text.
- I found no paper that SFT- or RL-trains an LLM (as opposed to a from-scratch Transformer) on a **3x3** cube with reported per-depth accuracy.

## 2. Reasoning Gym `rubiks_cube` and reported RLVR results

### Takeaway
Reasoning Gym (arXiv 2505.24760, May 2025) includes `rubiks_cube` (easy: 3–10 scramble steps; hard: 25–50). It does **not report a rubiks_cube-specific training score**. Its RLVR experiments with Qwen2.5-3B-Instruct and GRPO report only a pooled "Games" category, which went from 0.0% to 3.3% Acc@3 and "plateaus early".

### Cited Findings
- `rubiks_cube` is one of 18 Games tasks and supports curriculum. Difficulty raises scramble steps from 3–10 (easy) to 25–50 (hard). — [arXiv 2505.24760](https://arxiv.org/html/2505.24760v2); [summary](https://summary-of-some-paper-in-cuda.readthedocs.io/en/latest/evaluation/REASONINGGYM-ReasoningEnvironmentsforReinforcementLearningwi/)
- RLVR setup: Qwen2.5-3B-Instruct, GRPO in verl, 8 rollouts. Reward = accuracy (1.0 if the verifier passes) + 0.2 format reward. About 1500 A6000 GPU-hours in total. — [summary](https://summary-of-some-paper-in-cuda.readthedocs.io/en/latest/evaluation/REASONINGGYM-ReasoningEnvironmentsforReinforcementLearningwi/)
- "Particularly striking is the Games category, where the base model achieves zero accuracy but develops measurable capability (3.3%) after RLVR training." Also: "the Games category plateaus early, suggesting fundamental challenges in learning visual-spatial reasoning from text representations." — [arXiv 2505.24760](https://arxiv.org/html/2505.24760v2)
- Curriculum experiment (Qwen2.5-3B-Instruct, GRPO): difficulty rises when performance exceeds 70% over 20 steps. Curriculum beat fixed-difficulty sampling in all reported environments (Spell Backward, Mini Sudoku, Count Primes; e.g., +13.33% on Mini Sudoku with 8–10 empty cells). Rubik's was not in the curriculum experiment. — [arXiv 2505.24760](https://arxiv.org/html/2505.24760v2)
- NVIDIA "Scaling Up RL" / ProRL (arXiv 2507.12507, Jul 2025) trained DeepSeek-R1-Distill-Qwen-1.5B on 37K Reasoning Gym samples across 96 tasks (plus math, code, and other data). It reports +54.8% pass@1 on logic puzzles overall, but per-task Rubik's numbers were not in the retrieved text. — [arXiv 2507.12507](https://arxiv.org/html/2507.12507)

### Inferences
- The Reasoning Gym default difficulty (at least 3 scramble steps, apparently on a 3x3 by default; I did not verify the default `cube_size`) is far harder than the user's 1–3 move 2x2 target. Its near-zero Games results with pure RL from a 3B instruct model are consistent with the user's pure-RL failure.

### Gaps
- No published per-task `rubiks_cube` training curve or accuracy from Reasoning Gym, ProRL, or third parties was found.

## 3. Evidence that an SFT cold start is needed when base success is ~0

### Takeaway
Several lines of evidence agree. RLVR mostly reweights paths the base model can already sample (Yue et al., NeurIPS 2025). DeepSeek-R1 added cold-start SFT to avoid an "early unstable cold start phase" and found distillation beats RL for small models. On puzzle tasks with near-zero base success, SFT before RL was decisive: SCOUT's Rubik's results, a Sudoku study on Qwen3-0.6B/1.7B where GRPO without SFT collapsed, and a multi-domain study concluding "SFT boosts the effectiveness of RL". A counter-current (prolonged RL can expand the boundary) exists, but it starts from models with non-zero success.

### Cited Findings
- Yue et al., "Does RL Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" (arXiv 2504.13837, Apr 2025; NeurIPS 2025): RLVR models win at small k, but "base models achieve higher pass@k score when k is large". The reasoning paths of RLVR models "are already included in the base models' sampling distribution". Six RLVR algorithms "perform similarly". In contrast, "distillation can introduce new reasoning patterns from the teacher and genuinely expand the model's reasoning capabilities." — [NeurIPS abstract](https://proceedings.neurips.cc/paper_files/paper/2025/hash/537d5aa768c2d534016a4d06f87bc8fb-Abstract-Conference.html); [arXiv](https://arxiv.org/abs/2504.13837)
- Counterpoint: "The Debate on RLVR Reasoning Capability Boundary" (arXiv 2510.04028, Oct 2025) surveys work arguing that boundary shrinkage reflects "premature termination of RL training" and that "through prolonged training… RLVR can explore and populate new regions of solution space". — [arXiv 2510.04028](https://arxiv.org/abs/2510.04028)
- DeepSeek-R1 (arXiv 2501.12948, Jan 2025): "to prevent the early unstable cold start phase of RL training from the base model… we construct and collect a small amount of long CoT data to fine-tune the model as the initial RL actor" ("thousands of cold-start data"). — [arXiv 2501.12948](https://arxiv.org/html/2501.12948v1)
- DeepSeek-R1 on small models: "distilling more powerful models into smaller ones yields excellent results, whereas smaller models relying on the large-scale RL… require enormous computational power and may not even achieve the performance of distillation." — [HF model card](https://huggingface.co/deepseek-ai/DeepSeek-R1); [arXiv 2501.12948](https://arxiv.org/html/2501.12948v1)
- "Scalpel vs. Hammer: GRPO Amplifies Existing Capabilities, SFT Replaces Them" (arXiv 2507.10616, Jul 2025; OLMo-2-1124-7B-Instruct on math). It cites prior work that "GRPO mainly amplifies skills the base model already has". It found SFT has "a particularly pronounced impact early into training, while GRPO impacts models more gradually". It also found that OpenR1-Math problems were too hard for the 7B model, producing "many parameter updates with respect to incorrect reasoning traces", which led the authors to move to an easier subset. — [arXiv 2507.10616](https://arxiv.org/html/2507.10616)
- "Can One Domain Help Others?" (arXiv 2507.17512, Jul 2025; Qwen2.5-7B, GRPO on math/code/puzzles): "SFT boosts the effectiveness of RL. Incorporating an SFT stage before RL leads to substantial improvements in model performance." — [arXiv 2507.17512](https://arxiv.org/pdf/2507.17512)
- On the Rubik's task itself, SCOUT's Table 1 shows that PPO without SFT plateaued at 0.34–0.67 on 1-rotation 2x2 scrambles across 0.5B–7B models, while SFT alone gave 0.84–1.00 (numbers in Q1). — [arXiv 2601.21754](https://arxiv.org/html/2601.21754)
- Hobby repo, a weaker source (sudoku-llm-arena, Qwen3-0.6B / Qwen3-1.7B / Qwen2.5-1.5B-Instruct). LoRA SFT, then LoRA GRPO, raised average valid turns (Qwen3-0.6B: 1.00 → 7.43 → 12.17). "Full fine-tune + GRPO from cold, with no SFT warm-start — collapses back to near zero-shot behavior at both sizes." Its conclusion: "GRPO's reward signal alone doesn't carry enough learning signal to bootstrap the output format from scratch". No checkpoint solved any of 100 real 9x9 Nikoli puzzles. The SFT and GRPO tiers also differed in LoRA vs full fine-tuning, which confounds the comparison. — [NatBrian/sudoku-llm-arena README](https://github.com/NatBrian/sudoku-llm-arena/blob/master/README.md)
- Reasoning Gym shows pure RLVR can lift a category from 0.0% to 3.3%. That is non-zero but small, and it plateaus early. — [arXiv 2505.24760](https://arxiv.org/html/2505.24760v2)

### Inferences
- In GRPO, a group where every rollout gets 0 reward has zero advantage. With ~0 base pass@G on most scrambles, few groups carry signal, and the ones that do favor whatever accidentally works (e.g., spamming one face). This matches the user's "always R" collapse. SFT on BFS-optimal solutions makes pass@G at depth 1 high and diverse across faces, which is the condition under which GRPO is known to work. This is an inference from the mechanism plus the cited results.
- Yue et al.'s finding that distillation expands the boundary while RL does not, combined with SCOUT's SFT-only results of about 0.9–1.0, suggests that at depths 1–3 most of the capability will come from SFT. RL is likely to matter more for squeezing excess moves and for depth extrapolation (CubeLM found GRPO helped most on harder states).

### Gaps
- No controlled study was found on a cube task that compares GRPO-with-LoRA from base, SFT only, and SFT + GRPO on Qwen3 specifically.

## 4. Small-model (≤8B) GRPO/PPO results on puzzles: minimum sizes, failure modes, mitigations

### Takeaway
Minimum workable sizes for **pure RL from the base model** cluster around 1.5B–3B: TinyZero found 0.5B fails on Countdown, and Logic-RL-Lite reports "1.5B models and smaller… cannot learn reasoning" on Knights and Knaves. **With an SFT warm start, 0.5B–1B models work on simple grid and cube tasks** (SCOUT). Multi-turn puzzle RL in small models repeatedly shows "Echo Trap" or entropy collapse: reward variance across a group falls to zero, entropy drops, gradients spike, and outputs degenerate. Documented fixes include filtering prompts by reward variance (DAPO dynamic sampling, RAGEN's top-p% uncertainty filter), clip-higher, a critic or GAE, a small KL penalty with periodic reference resets, high rollout temperature, diverse initial states, and curriculum.

### Cited Findings
**Minimum sizes (pure RL from base or instruct)**
- TinyZero (Jan 2025; Countdown; PPO/GRPO/PRIME on Qwen2.5 0.5B–7B): "0.5B guess a solution and stop. From 1.5B, the model start learning to search, to self-verify and to revise". The README says: "For Qwen2.5-0.5B base, we know it fails to learn reasoning"; "3B+… able to develop sophisticated reasoning skills". "The specific RL alg doesn't matter much." — [Jiayi Pan thread](https://threadreaderapp.com/scrolly/1882839370505621655); [TinyZero repo](https://github.com/jiayi-pan/tinyzero)
- Open TinyZero issues report "Qwen2.5 1.5B with GRPO meets Entropy Collapse" (#124) and GRPO on 1.5B where "loss decreases, but other metrics fail" (#104, Apr 2025). — [TinyZero issues](https://github.com/Jiayi-Pan/TinyZero/issues); [#104](https://github.com/Jiayi-Pan/TinyZero/issues/104)
- Logic-RL (arXiv 2502.14768, Feb 2025): Qwen2.5-7B-Instruct-1M trained with modified REINFORCE++ on fewer than 5,000 synthetic 3–7-person Knights-and-Knaves puzzles; average went from 0.19 to 0.89 (the paper reports 0.99 on 2–3-person). Reward: format +1/−1; answer +2 / −1.5 (partial) / −2 (unparseable). The authors list reward hacks they patched, such as "Skipping the process and directly answering" and "Repeatedly guessing answers". REINFORCE++ beat GRPO in their setup. — [arXiv 2502.14768](https://arxiv.org/pdf/2502.14768)
- Logic-RL-Lite reproduction: "1.5B Models and Smaller: Instruction-tuned or pretrained models cannot learn reasoning"; at 3B, instruct models succeed, while base Qwen2.5-3B succeeds and Llama3.2-3B struggles; "7B Models and Larger: Consistently learn reasoning". It used a 3→4→5-person curriculum; "REINFORCE++ demonstrates greater stability compared to GRPO". — [DolbyUUU/Logic-RL-Lite](https://github.com/DolbyUUU/Logic-RL-Lite)
- RAGEN (arXiv 2504.20073, Apr 2025): Qwen2.5-0.5B-Instruct trained with multi-turn GRPO/PPO on Sokoban and FrozenLake reached 20.70% / 21.48%, comparable to GPT-4o and Qwen2.5-72B zero-shot at 19–28%. Scaling to 3B/7B gave "marginal" improvement on Sokoban and FrozenLake: "limited gains on symbolic, grid-based environments". — [arXiv 2504.20073](https://arxiv.org/html/2504.20073v2)
- NVIDIA NeMo-RL sliding-puzzle guide: fine-tuned Qwen2.5-1.5B-Instruct with multi-turn GRPO for 120 steps (config: size 5, 10 shuffle moves, max 30 moves). I didn't capture solve-rate numbers. — [NeMo-RL guide](https://docs.nvidia.com/nemo/rl/latest/guides/grpo-sliding-puzzle.html)
- Sakana: GRPO on Qwen2.5-7B-Instruct for Sudoku gave "lackluster" Sudoku-Bench results. — [pub.sakana.ai](https://pub.sakana.ai/sudoku-gpt5/)

**Failure modes**
- RAGEN "Echo Trap": "agents overfit to locally rewarded reasoning patterns, marked by reward variability collapse, entropy drop, and gradient spikes". "Symbolic environments like Bandit and Sokoban show early improvements but eventually collapse. PPO is more stable than GRPO in these settings." GRPO was more stable on FrozenLake. — [arXiv 2504.20073](https://arxiv.org/html/2504.20073v2)
- RAGEN GitHub issue #52 (Apr 2025): Qwen2.5-0.5B-Instruct on Sokoban degenerated to "!!!!!" around step 63–95 (step 51 for 1.5B). The maintainer's advice: "1. GAE is needed 2. need larger PPO batch size 3. need 1.5B level models". This was later "largely postponed or diminished" in the StarPO-S update. — [RAGEN issue #52](https://github.com/RAGEN-AI/RAGEN/issues/52)
- ProRL: entropy collapse "is particularly detrimental in methods like GRPO, where the learning signal depends on having a diverse set of sampled outputs". Raising temperature "merely delays the onset of entropy collapse rather than preventing it". — [arXiv 2507.12507](https://arxiv.org/html/2507.12507)
- In the user's own starter repo, the tiny config notes that a learning-rate-2e-5 run with 4 rollouts per scramble collapsed into "R R R R ..." spam by step 20. (Local file `configs/tiny.yaml`; not an external source.)

**Mitigations with evidence**
- Reward-variance (uncertainty) filtering: keep only the top p% of prompts by reward standard deviation. With PPO on FrozenLake, keeping 75% extended stability from 100 to 140 steps and keeping 50% "avoids collapse entirely". 25% is the StarPO-S default. GRPO "benefits modestly". — [arXiv 2504.20073](https://arxiv.org/html/2504.20073v2)
- RAGEN rollout design: "diverse initial states with multiple responses per initial state", medium interaction granularity, and frequent online sampling. Its settings: P=8 prompts × N=16 rollouts, entropy bonus 0.001, format penalty −0.1. KL removal and clip-higher (asymmetric clipping) "boost the success rate and extend stable training phases". — [arXiv 2504.20073](https://arxiv.org/html/2504.20073v2)
- DAPO components (as used in ProRL): decoupled clipping with ε_low=0.2 and ε_high=0.4; dynamic sampling "filtering out prompts for which the model consistently succeeds or fails (i.e., accuracy 1 or 0)". Also a small KL penalty (β=0.0001) when starting from an SFT'd checkpoint, periodic hard resets of the reference policy and optimizer, n=16 rollouts, and temperature 1.2. — [arXiv 2507.12507](https://arxiv.org/html/2507.12507)
- ProRL on KL: arguments for removing KL "often [apply] to base models prior to any supervised fine-tuning. In contrast, we begin from a well-initialized checkpoint… retaining a KL penalty is still beneficial for both stability and sustained entropy." — [arXiv 2507.12507](https://arxiv.org/html/2507.12507)
- Curriculum: Reasoning Gym's adaptive curriculum (advance when above 70% over 20 steps) beat uniform difficulty in every tested environment. — [arXiv 2505.24760](https://arxiv.org/html/2505.24760v2)
- Starting from an SFT checkpoint: SCOUT on Rubik's (Q1), and the sudoku-llm-arena LoRA SFT→GRPO tiers versus collapsed cold GRPO (Q3). — [arXiv 2601.21754](https://arxiv.org/html/2601.21754); [sudoku-llm-arena](https://github.com/NatBrian/sudoku-llm-arena/blob/master/README.md)
- Instruct versus base: TinyZero found the instruct model "learns faster, but converges to about same performance". Logic-RL found base and instruct 7B had "nearly identical training metrics", with slightly higher test accuracy for instruct. — [TinyZero thread](https://threadreaderapp.com/scrolly/1882839370505621655); [arXiv 2502.14768](https://arxiv.org/html/2502.14768)

### Inferences
- For a 1–3 move 2x2, the reasoning demand is lower than Countdown or Knights and Knaves. SCOUT shows that 0.5B–1B models are sufficient after SFT. So the 1.5B–3B threshold in TinyZero and Logic-RL likely applies to pure RL that discovers long chain-of-thought, not to SFT-then-RL on short action outputs. This is an inference, and the evidence is on different task types.
- The user's symptom (5/8 fixed scrambles solved by always turning R, then every group having equal reward) is the reward-variance collapse that RAGEN, DAPO, and ProRL describe. Filtering groups with zero variance (the user's code already skips all-equal groups) prevents bad updates but cannot create signal. Training on more diverse scrambles per step (RAGEN: "diverse initial states"), not 8 fixed ones, plus an SFT start, are the evidence-backed fixes.

### Gaps
- I found no published GRPO-with-LoRA result on Qwen3-0.6B/1.7B/4B for any cube or permutation puzzle, so there's no direct size-threshold data for Qwen3.
- I didn't obtain per-size Sokoban numbers for RAGEN's 3B/7B runs (shown only in a figure).
- I didn't find solve rates from the NeMo-RL sliding-puzzle run.

## 5. Brief non-LLM context: what is learnable

### Takeaway
Cube solving is very learnable by small specialized networks. DeepCubeA solves 100% of 3x3 test cases. Solver-imitation transformers of about 25M parameters reach 100% on held-out 2x2 cubes. SCOUT's roughly 1e-5 B-parameter MLP scouts reach 0.91–1.00 at 2x2 depths 1–3. So the bottleneck for LLMs is exploration and representation, not task difficulty.

### Cited Findings
- DeepCubeA (Nature Machine Intelligence, July 2019): "learns how to solve increasingly difficult states in reverse from the goal state". It "solves 100% of all test configurations, finding a shortest path to the goal state 60.3% of the time", and also solves the 15–48 puzzles, Lights Out, and Sokoban. — [Nature MI](https://www.nature.com/articles/s42256-019-0070-z)
- DeepCubeA training: 36 hours on 2 TITAN V GPUs (plus 6 GPUs for data generation), 1M iterations, about 10B simulated states. — [NVIDIA blog](https://developer.nvidia.com/blog/ai-solves-the-rubiks-cube-in-a-fraction-of-a-second/)
- 2x2 imitation transformer with 25.4M parameters: 100% on 256 held-out cubes after 60 minutes of training on one RTX 5090, using DAgger plus a value head plus search. — [HF model card](https://huggingface.co/soamikapadia/rubiks-2x2-solver)
- SCOUT MLP scout (DQN): 2x2 success of 1.00 / 0.96 / 0.91 at 1/2/3 random rotations. — [arXiv 2601.21754](https://arxiv.org/html/2601.21754)
- SCOUT argues that the LLM bottleneck on such "unseen" symbolic tasks is "the prohibitive cost of exploration". Its Table 8 reports a state-representation perplexity of 24.38 for the Rubik's text (with Qwen2.5-1.5B-Instruct) against a random-guess baseline of 6, i.e., out of distribution for the LLM. — [arXiv 2601.21754](https://arxiv.org/html/2601.21754)

### Inferences
- DeepCubeA's "reverse from goal" training and the user's depth curriculum are the same idea. CubeLM and the 25M imitation model show that BFS-optimal supervision is enough for a transformer to learn 2x2 solving. This supports using the user's BFS solver to generate SFT targets.

### Gaps
- None material for this brief context section.
