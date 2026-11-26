import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import copy  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

torch = pytest.importorskip("torch")

from rubiks_rl.env import CubeEnvConfig, run_episode  # noqa: E402
from rubiks_rl.policies import oracle_policy  # noqa: E402
from rubiks_rl.puzzles import load_scrambler  # noqa: E402
from rubiks_rl.puzzles.cube2x2 import MOVES, SOLVED, SYSTEM_PROMPT, apply_move, apply_moves  # noqa: E402
from rubiks_rl.puzzles.cube2x2_bfs import DistanceTable, encode  # noqa: E402
from rubiks_rl.rl.advantages import GRPOAdvantage, PPOAdvantage, mixed_groups  # noqa: E402
from rubiks_rl.rl.loss import policy_loss  # noqa: E402
from rubiks_rl.rl.rewards import episode_reward  # noqa: E402
from rubiks_rl.rollout.episodes import Episode, run_rollouts  # noqa: E402
from rubiks_rl.training.config import Config, load_config  # noqa: E402
from rubiks_rl.training.curriculum import Curriculum, FixedScrambles  # noqa: E402
from rubiks_rl.training.evaluation import held_out_keys, load_or_create_test_set  # noqa: E402


@pytest.fixture(scope="session")
def table():
    return DistanceTable.load(verbose=False)


# --- fakes -------------------------------------------------------------------

class CharFormat:
    """Char-level stand-in for ChatFormat: token id = ord(char), 0 = end of turn."""
    stop_ids = {0}
    end_of_turn_id = 0
    pad_id = 0

    def encode(self, s):
        return [ord(c) for c in s]

    def prompt_ids(self, messages):
        return self.encode("".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>")

    def observation_ids(self, content):
        return self.encode(f"<user>{content}<assistant>")

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i != 0)


class PolicyBackend:
    """Answers each prompt with an env-style policy applied to the latest observation."""

    def __init__(self, policy, fmt):
        self.policy, self.fmt = policy, fmt

    def generate(self, prompts, max_new_tokens, temperature=1.0, greedy=False):
        out = []
        for p in prompts:
            obs = self.fmt.decode(p).rsplit("<user>", 1)[1].removesuffix("<assistant>")
            ids = self.fmt.encode(self.policy([{"role": "user", "content": obs}]))
            out.append(ids[:max_new_tokens] if len(ids) >= max_new_tokens else ids + [self.fmt.end_of_turn_id])
        return out


def hash_policy(messages):
    """Deterministic but varied: chunk size and moves depend on the state text."""
    text = messages[-1]["content"]
    h = sum(ord(c) * (i + 1) for i, c in enumerate(text))
    moves = ["R", "U", "F", "R'", "U'", "F'", "R2", "U2", "F2"]
    k = h % 3 + 1
    return "let me think\n<moves>" + " ".join(moves[(h >> (3 * j)) % 9] for j in range(k)) + "</moves>"


# --- reward ------------------------------------------------------------------

def test_reward_is_gamma_per_move():
    assert episode_reward(True, 1, False, gamma=0.99) == pytest.approx(0.99)
    assert episode_reward(True, 5, False, gamma=0.99) == pytest.approx(0.99 ** 5)
    assert episode_reward(True, 0, False, gamma=0.5) == 1.0
    assert episode_reward(False, 20, False) == 0.0


def test_reward_format_error_configurable():
    assert episode_reward(False, 3, True) == 0.0
    assert episode_reward(False, 3, True, format_error_reward=-0.1) == pytest.approx(-0.1)


def test_reward_undo_and_waste_penalties():
    clean = episode_reward(True, 1, False, gamma=0.9)
    padded = episode_reward(True, 1, False, gamma=0.9, wasted_moves=3, waste_penalty=0.05)
    loop = episode_reward(True, 8, False, gamma=0.9, undos=2, undo_penalty=0.05)
    assert clean == pytest.approx(0.9)
    assert padded == pytest.approx(0.9 - 0.15)
    assert loop == pytest.approx(0.9 ** 8 - 0.10)
    assert clean > padded > loop
    # Format errors ignore undo/waste; unsolved cubes still pay them.
    assert episode_reward(False, 0, True, format_error_reward=-0.1, undos=2, undo_penalty=0.05) == pytest.approx(-0.1)
    assert episode_reward(False, 8, False, undos=2, undo_penalty=0.05) == pytest.approx(-0.10)


def test_rollout_reward_counts_moves_not_turns(table):
    # Two turns of one move each vs. one turn of two moves: same reward.
    s = apply_moves(SOLVED, ["R", "U"])
    one_per_turn = oracle_policy(table, chunk=1)
    two_per_turn = oracle_policy(table, chunk=2)
    fmt, cfg = CharFormat(), CubeEnvConfig()
    a = run_rollouts(PolicyBackend(one_per_turn, fmt), fmt, [(s, 2)], cfg, 1000, gamma=0.9)[0]
    b = run_rollouts(PolicyBackend(two_per_turn, fmt), fmt, [(s, 2)], cfg, 1000, gamma=0.9)[0]
    assert len(a.turns) == 2 and len(b.turns) == 1
    assert a.reward == b.reward == pytest.approx(0.81)


def test_strict_rollout_rejects_text_outside_the_tag():
    s = apply_move(SOLVED, "R")
    fmt = CharFormat()
    dirty = run_rollouts(PolicyBackend(lambda m: "ok\n<moves>R'</moves>", fmt), fmt, [(s, 1)],
                         CubeEnvConfig(max_turns=1, strict_format=True), 1000)[0]
    assert dirty.format_error and not dirty.solved and dirty.moves == [] and not dirty.illegal_move
    illegal = run_rollouts(PolicyBackend(lambda m: "<moves>R L</moves>", fmt), fmt, [(s, 1)],
                           CubeEnvConfig(max_turns=1, strict_format=True), 1000)[0]
    assert illegal.format_error and illegal.illegal_move
    clean = run_rollouts(PolicyBackend(lambda m: "<moves>R'</moves>", fmt), fmt, [(s, 1)],
                         CubeEnvConfig(strict_format=True), 1000)[0]
    assert clean.solved and clean.moves == ["R'"]
    from rubiks_rl.puzzles.cube2x2 import ONE_MOVE_SYSTEM_PROMPT
    two = run_rollouts(PolicyBackend(lambda m: "<moves>R' U</moves>", fmt), fmt, [(s, 1)],
                       CubeEnvConfig(max_turns=1, strict_format=True, single_move=True), 1000)[0]
    assert two.format_error and not two.solved and two.moves == []
    assert two.messages[0]["content"] == ONE_MOVE_SYSTEM_PROMPT


def test_rollout_applies_full_tag_then_checks_solved():
    s = apply_move(SOLVED, "R2")
    fmt = CharFormat()
    extra = run_rollouts(PolicyBackend(lambda m: "<moves>R2 U2 F</moves>", fmt),
                         fmt, [(s, 1)], CubeEnvConfig(max_turns=1), 1000, gamma=0.9)[0]
    assert not extra.solved and extra.moves == ["R2", "U2", "F"] and extra.wasted_moves == 0
    exact = run_rollouts(PolicyBackend(lambda m: "<moves>R2</moves>", fmt),
                         fmt, [(s, 1)], CubeEnvConfig(), 1000, gamma=0.9)[0]
    assert exact.solved and exact.moves == ["R2"] and exact.reward == pytest.approx(0.9)


def test_rollout_counts_wasted_moves_at_budget():
    s = apply_move(SOLVED, "R")
    ep = run_rollouts(PolicyBackend(lambda m: "<moves>U U U</moves>", CharFormat()),
                      CharFormat(), [(s, 1)], CubeEnvConfig(move_budget=2), 1000,
                      gamma=0.9, waste_penalty=0.05)[0]
    assert not ep.solved and ep.moves_used == 2 and ep.wasted_moves == 1
    assert ep.reward == pytest.approx(-0.05)


# --- rollout -----------------------------------------------------------------

@pytest.mark.parametrize("history", ["full", "markov"])
@pytest.mark.parametrize("policy_name", ["oracle", "hash", "always_u", "no_tag", "illegal", "budget"])
def test_rollout_matches_run_episode(table, policy_name, history):
    policies = {
        "oracle": oracle_policy(table, chunk=2),
        "hash": hash_policy,
        "always_u": lambda m: "<moves>U</moves>",
        "no_tag": lambda m: "I think R'",
        "illegal": lambda m: "<moves>R L</moves>",
        "budget": lambda m: "<moves>U U2 F</moves>",
    }
    policy = policies[policy_name]
    cfg = CubeEnvConfig(move_budget=7, max_turns=4, history=history)
    rng = np.random.default_rng(0)
    starts = [(s, d) for d in (1, 2, 4) for s in table.sample(d, 3, rng)]
    fmt = CharFormat()
    episodes = run_rollouts(PolicyBackend(policy, fmt), fmt, starts, cfg, max_new_tokens=1000)
    for (s, d), ep in zip(starts, episodes):
        ref = run_episode(policy, s, cfg, optimal_length=d)
        assert ep.moves == ref.moves
        assert ep.solved == ref.solved
        assert ep.format_error == ref.format_error
        assert len(ep.turns) == ref.turns
        assert [t.moves_sent for t in ep.turns if t.moves_sent] == ref.chunks
        assert ep.messages == ref.messages
    if policy_name == "illegal":
        assert all(ep.illegal_move and ep.format_error for ep in episodes)
    if policy_name == "no_tag":
        assert all(ep.format_error and not ep.illegal_move for ep in episodes)


def test_loss_mask_covers_exactly_model_tokens(table):
    fmt, cfg = CharFormat(), CubeEnvConfig()
    rng = np.random.default_rng(1)
    starts = [(s, 3) for s in table.sample(3, 4, rng)]
    episodes = run_rollouts(PolicyBackend(oracle_policy(table, chunk=1), fmt), fmt, starts, cfg, 1000)
    for ep in episodes:
        assert len(ep.token_ids) == len(ep.loss_mask)
        expected = np.zeros(len(ep.token_ids), dtype=int)
        for t in ep.turns:
            expected[t.start:t.end] = 1
            assert ep.token_ids[t.start:t.end] == fmt.encode(t.reply) + [fmt.end_of_turn_id]
        assert list(expected) == ep.loss_mask
        assert ep.loss_mask[0] == 0

        masked_out = fmt.decode([i for i, m in zip(ep.token_ids, ep.loss_mask) if m == 0])
        assert SYSTEM_PROMPT in masked_out
        for msg in ep.messages:
            if msg["role"] == "user" and msg["content"] != "Solved.":
                assert msg["content"] in masked_out
        trained = fmt.decode([i for i, m in zip(ep.token_ids, ep.loss_mask) if m == 1])
        assert trained == "".join(t.reply for t in ep.turns)


def test_markov_turns_are_independent_sequences(table):
    fmt, cfg = CharFormat(), CubeEnvConfig(history="markov")
    s = table.sample(4, 1, np.random.default_rng(5))[0]
    seen_prompts = []

    class RecordingBackend(PolicyBackend):
        def generate(self, prompts, *args, **kwargs):
            seen_prompts.extend(prompts)
            return super().generate(prompts, *args, **kwargs)

    ep = run_rollouts(RecordingBackend(oracle_policy(table, chunk=1), fmt), fmt, [(s, 4)], cfg, 1000)[0]
    assert ep.solved and len(ep.turns) == 4
    seqs = ep.sequences()
    assert len(seqs) == 4 and seqs[0][0] == 0 and seqs[-1][1] == len(ep.token_ids)
    users = [m for m in ep.messages if m["role"] == "user" and m["content"] != "Solved."]
    for (start, end), turn, obs, prompt in zip(seqs, ep.turns, users, seen_prompts):
        expected_prompt = fmt.prompt_ids([ep.messages[0], obs])
        assert ep.token_ids[start:turn.start] == expected_prompt == prompt   # system + this state only
        assert turn.end == end                                              # reply ends the sequence
        assert ep.loss_mask[start:end] == [0] * len(expected_prompt) + [1] * (end - turn.start)


def test_training_sequences_split_markov_episodes(table):
    from rubiks_rl.rl.logprobs import training_sequences
    fmt = CharFormat()
    s = table.sample(3, 1, np.random.default_rng(6))[0]
    backend = PolicyBackend(oracle_policy(table, chunk=1), fmt)
    full = run_rollouts(backend, fmt, [(s, 3)], CubeEnvConfig(history="full"), 1000)
    markov = run_rollouts(backend, fmt, [(s, 3)], CubeEnvConfig(history="markov"), 1000)
    for eps, n_seqs in ((full, 1), (markov, 3)):
        adv = [torch.tensor(eps[0].loss_mask, dtype=torch.float32) * 0.5]
        seqs = training_sequences(eps, adv)
        assert len(seqs) == n_seqs
        assert [t for sq in seqs for t in sq.token_ids] == eps[0].token_ids
        for sq in seqs:
            assert torch.equal(sq.advantages, torch.tensor(sq.loss_mask, dtype=torch.float32) * 0.5)


def test_turn_states_and_moves(table):
    fmt, cfg = CharFormat(), CubeEnvConfig()
    s = table.sample(4, 1, np.random.default_rng(2))[0]
    ep = run_rollouts(PolicyBackend(oracle_policy(table, chunk=1), fmt), fmt, [(s, 4)], cfg, 1000)[0]
    assert ep.solved and len(ep.turns) == 4
    applied = []
    for t in ep.turns:
        assert np.array_equal(t.state, apply_moves(s, applied))
        applied += t.moves_applied
    assert applied == ep.moves


def test_cut_off_reply_gets_masked_end_of_turn(table):
    fmt, cfg = CharFormat(), CubeEnvConfig(max_turns=2)
    s = apply_move(SOLVED, "R")
    long_reply = lambda m: "<moves>U</moves>" + "x" * 50  # noqa: E731
    ep = run_rollouts(PolicyBackend(long_reply, fmt), fmt, [(s, 1)], cfg, max_new_tokens=20)[0]
    first = ep.turns[0]
    assert first.cut_off and first.end - first.start == 20
    assert ep.token_ids[first.end] == fmt.end_of_turn_id and ep.loss_mask[first.end] == 0


def test_loss_mask_with_real_chat_template(table):
    transformers = pytest.importorskip("transformers")
    from rubiks_rl.rollout.chat import ChatFormat
    tok = None
    for name in ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-0.6B"):
        try:
            tok = transformers.AutoTokenizer.from_pretrained(name, local_files_only=True)
            break
        except Exception:
            continue
    if tok is None:
        pytest.skip("no chat tokenizer in the local HF cache")
    fmt = ChatFormat(tok)

    class TokBackend(PolicyBackend):
        def generate(self, prompts, max_new_tokens, temperature=1.0, greedy=False):
            out = []
            for p in prompts:
                obs = tok.decode(p).rsplit("Current state:", 1)[1]
                reply = self.policy([{"role": "user", "content": "Current state:" + obs}])
                out.append(fmt.encode(reply) + [fmt.end_of_turn_id])
            return out

    s = table.sample(3, 1, np.random.default_rng(3))[0]
    ep = run_rollouts(TokBackend(oracle_policy(table, chunk=1), fmt), fmt, [(s, 3)],
                      CubeEnvConfig(), 1000)[0]
    assert ep.solved and len(ep.turns) == 3
    for t in ep.turns:
        assert ep.token_ids[t.start:t.end] == fmt.encode(t.reply) + [fmt.end_of_turn_id]
    assert sum(ep.loss_mask) == sum(t.end - t.start for t in ep.turns)
    masked_out = tok.decode([i for i, m in zip(ep.token_ids, ep.loss_mask) if m == 0])
    assert SYSTEM_PROMPT in masked_out
    for msg in ep.messages[1:]:
        if msg["role"] == "user" and msg["content"] != "Solved.":
            assert msg["content"] in masked_out
    # The context before the last reply is what the chat template renders for that
    # prompt. (Re-rendering a finished transcript can differ: Qwen3 adds an empty
    # <think> block to the final assistant turn.)
    last = ep.turns[-1]
    expected = tok.apply_chat_template(ep.messages[:-2], tokenize=False, add_generation_prompt=True)
    assert tok.decode(ep.token_ids[:last.start]) == expected


# --- puzzle parameterization -----------------------------------------------------

def test_parser_accepts_any_notation_in_legal_moves():
    from rubiks_rl.puzzles.cube2x2 import parse_moves
    wide = ("Rw", "Rw'", "2R", "2R'", "Uw2")
    assert parse_moves("Rw 2R' Uw2", wide) == ["Rw", "2R'", "Uw2"]
    assert parse_moves("Rw’", wide) == ["Rw'"]
    assert parse_moves("Rw R", wide) is None       # R isn't in this move set
    assert parse_moves("R U’ F2") == ["R", "U'", "F2"]
    assert parse_moves("R B") is None              # default 2x2 set: R/U/F only


def test_two_by_two_spec_operations():
    from rubiks_rl.puzzles import get_puzzle
    from rubiks_rl.puzzles.cube2x2 import MOVES
    P = get_puzzle("2x2")
    assert P.name == "2x2" and P.is_solved(P.solved_state)
    for m in MOVES:
        assert P.is_solved(P.apply_move(P.apply_move(P.solved_state, m), P.inverse_move(m)))
    seq = P.random_scramble(8, np.random.default_rng(0))
    assert len(seq) == 8 and all(m in P.legal_moves for m in seq)


def _toy_puzzle():
    """A dial with 5 positions; Xw turns it +1, Xw' turns it -1. Solved at 0."""
    from rubiks_rl.puzzles import PuzzleSpec
    return PuzzleSpec(
        name="toy", legal_moves=("Xw", "Xw'"), system_prompt="Turn the dial to 0.",
        solved_state=np.array([0]),
        render=lambda s: f"dial: {int(s[0])}",
        apply_move=lambda s, m: np.array([(s[0] + (1 if m == "Xw" else -1)) % 5]),
        is_solved=lambda s: int(s[0]) == 0,
        inverse_move=lambda m: "Xw'" if m == "Xw" else "Xw",
        random_scramble=lambda n, rng: ["Xw"] * n,
    )


def test_rollout_follows_the_configured_puzzle():
    toy = _toy_puzzle()
    cfg = CubeEnvConfig(puzzle=toy, move_budget=6, max_turns=3)
    fmt = CharFormat()

    def policy(messages):
        return "<moves>Xw Xw' Xw</moves>"

    starts = [(np.array([d]), d) for d in (1, 2, 3, 4)]
    episodes = run_rollouts(PolicyBackend(policy, fmt), fmt, starts, cfg, max_new_tokens=1000)
    for (s, d), ep in zip(starts, episodes):
        ref = run_episode(policy, s, cfg)
        assert ep.messages == ref.messages and ep.moves == ref.moves and ep.solved == ref.solved
        assert ep.messages[0]["content"] == "Turn the dial to 0."
        assert "Allowed moves: Xw Xw'" in ep.messages[1]["content"]
    assert episodes[3].solved and episodes[3].moves == ["Xw", "Xw'", "Xw"]     # 4 -> 0 -> 4 -> 0
    assert episodes[2].solved and episodes[2].moves_used == 6                  # 3 -> 4 3 4 | 0 4 0
    # From 1: 2 1 2 | 3 2 3, then the 6-move budget is used up. In each turn the
    # 2nd move undoes the 1st and the 3rd undoes the 2nd.
    assert not episodes[0].solved and episodes[0].moves_used == 6 and episodes[0].undos == 4
    from rubiks_rl.training.metrics import undo_rate
    assert undo_rate([episodes[0]]) == pytest.approx(4 / 5)


# --- advantages ----------------------------------------------------------------

def _episode(reward, mask):
    ep = Episode(start_state=SOLVED, start_depth=1, token_ids=list(range(len(mask))),
                 loss_mask=list(mask), state=SOLVED)
    ep.reward = reward
    return ep


def test_grpo_advantage_math():
    rewards = [1.0, 0.0, 0.0, 0.0, 0.9, 0.9, 0.9, 0.9]
    eps = [_episode(r, [0, 0, 1, 1, 0, 1]) for r in rewards]
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]

    adv = GRPOAdvantage(normalize_std=True).episode_advantages(eps, groups)
    std = np.std([1, 0, 0, 0])
    np.testing.assert_allclose(adv[:4], [0.75 / (std + 1e-6), -0.25 / (std + 1e-6), -0.25 / (std + 1e-6),
                                         -0.25 / (std + 1e-6)], rtol=1e-6)
    np.testing.assert_allclose(adv[4:], 0.0, atol=1e-9)

    adv_dr = GRPOAdvantage(normalize_std=False).episode_advantages(eps, groups)
    np.testing.assert_allclose(adv_dr[:4], [0.75, -0.25, -0.25, -0.25])

    per_token = GRPOAdvantage().compute(eps, groups)
    for ep, a, t in zip(eps, adv, per_token):
        assert t.shape == (len(ep.token_ids),)
        np.testing.assert_allclose(t.numpy(), np.array(ep.loss_mask) * a, rtol=1e-6)

    assert mixed_groups(eps, groups) == [True, False]


def test_grpo_advantage_ranks_shorter_solutions_higher():
    eps = [_episode(0.99 ** 3, [1]), _episode(0.99 ** 5, [1])]
    adv = GRPOAdvantage().episode_advantages(eps, [[0, 1]])
    assert adv[0] > 0 > adv[1]


def test_ppo_advantage_is_a_stub():
    with pytest.raises(NotImplementedError):
        PPOAdvantage().compute([], [])


# --- loss --------------------------------------------------------------------

def test_policy_loss_at_ratio_one():
    torch.manual_seed(0)
    logp = torch.randn(2, 6)
    adv = torch.randn(2, 6)
    mask = torch.tensor([[0, 0, 1, 1, 1, 0], [0, 1, 1, 0, 0, 0]], dtype=torch.float32)
    out = policy_loss(logp, logp, adv, mask, logp_ref=logp, kl_coef=0.5)
    assert out.policy_loss.item() == pytest.approx(-(adv * mask).sum().item() / 5, abs=1e-6)
    assert out.kl.item() == pytest.approx(0.0, abs=1e-7)
    assert out.clip_frac.item() == 0.0
    assert out.ratio_min.item() == out.ratio_max.item() == pytest.approx(1.0)


def test_policy_loss_clipping_and_kl():
    mask = torch.ones(1, 4)
    old = torch.zeros(1, 4)
    new = torch.log(torch.tensor([[1.5, 1.5, 0.5, 0.5]]))
    adv = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    out = policy_loss(new, old, adv, mask, clip_eps=0.2, kl_coef=0.0)
    # per token: -min(r*A, clip(r)*A) = [-1.2, 1.5, -0.5, 0.8]
    assert out.policy_loss.item() == pytest.approx((-1.2 + 1.5 - 0.5 + 0.8) / 4, abs=1e-6)
    assert out.clip_frac.item() == pytest.approx(0.5)  # tokens 0 and 3

    ref = torch.zeros(1, 4)
    out = policy_loss(new, old, adv, mask, logp_ref=ref, kl_coef=1.0)
    d = ref - new
    assert out.kl.item() == pytest.approx((torch.exp(d) - d - 1).mean().item(), abs=1e-6)


def test_policy_loss_gradient_accumulation_matches_full_batch():
    torch.manual_seed(1)
    new = torch.randn(4, 5, requires_grad=True)
    old, ref, adv = torch.randn(4, 5), torch.randn(4, 5), torch.randn(4, 5)
    mask = (torch.rand(4, 5) > 0.4).float()
    full = policy_loss(new, old, adv, mask, logp_ref=ref).loss
    n = mask.sum()
    halves = sum(policy_loss(new[i:i + 2], old[i:i + 2], adv[i:i + 2], mask[i:i + 2],
                             logp_ref=ref[i:i + 2], num_tokens=n).loss for i in (0, 2))
    assert halves.item() == pytest.approx(full.item(), abs=1e-6)


# --- model-level checks with a tiny random model --------------------------------

def _tiny_model(seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    return LlamaForCausalLM(cfg).eval()


def _random_episodes(n, rng, reward_choices=(0.0, 1.0)):
    eps = []
    for _ in range(n):
        prompt, reply1, obs, reply2 = (int(rng.integers(3, 10)) for _ in range(4))
        mask = [0] * prompt + [1] * reply1 + [0] * obs + [1] * reply2
        ep = Episode(start_state=SOLVED, start_depth=1, token_ids=rng.integers(1, 64, len(mask)).tolist(),
                     loss_mask=mask, state=SOLVED)
        ep.reward = float(rng.choice(reward_choices))
        eps.append(ep)
    return eps


def test_logp_old_equals_logp_new_on_first_step():
    pytest.importorskip("transformers")
    from rubiks_rl.train_grpo import grpo_update
    rng = np.random.default_rng(0)
    model = _tiny_model()
    ref = copy.deepcopy(model).requires_grad_(False)
    eps = _random_episodes(8, rng)
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    for g in groups:
        eps[g[0]].reward, eps[g[1]].reward = 1.0, 0.0
    adv = GRPOAdvantage().compute(eps, groups)
    cfg = Config(micro_batch_size=3, kl_coef=0.02, lr=1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    stats = grpo_update(model, ref, opt, eps, adv, cfg, rng, pad_id=0)
    assert stats["ratio_min"] == pytest.approx(1.0, abs=1e-6)
    assert stats["ratio_max"] == pytest.approx(1.0, abs=1e-6)
    assert stats["clip_frac"] == 0.0
    assert stats["kl"] == pytest.approx(0.0, abs=1e-6)
    assert stats["grad_norm"] > 0

    # Second update: the policy moved, the reference didn't.
    stats = grpo_update(model, ref, opt, eps, adv, cfg, rng, pad_id=0)
    assert stats["kl"] > 0


def test_logp_old_equals_logp_new_with_markov_sequences():
    from rubiks_rl.train_grpo import grpo_update
    rng = np.random.default_rng(4)
    model = _tiny_model()
    eps = _random_episodes(4, rng)
    for ep in eps:   # split each episode into two independent sequences
        ep.context_starts = [0, len(ep.token_ids) // 2]
    eps[0].reward, eps[1].reward = 1.0, 0.0
    adv = GRPOAdvantage().compute(eps, [[0, 1, 2, 3]])
    cfg = Config(micro_batch_size=3, kl_coef=0.0, lr=1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    stats = grpo_update(model, None, opt, eps, adv, cfg, rng, pad_id=0)
    assert stats["ratio_min"] == pytest.approx(1.0, abs=1e-6)
    assert stats["ratio_max"] == pytest.approx(1.0, abs=1e-6)
    assert stats["train_tokens"] == sum(sum(ep.loss_mask) for ep in eps)


def test_lora_reference_is_adapter_disabled():
    peft = pytest.importorskip("peft")
    from rubiks_rl.train_grpo import grpo_update
    rng = np.random.default_rng(1)
    model = peft.get_peft_model(_tiny_model(), peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                                                              target_modules=["q_proj", "v_proj"]))
    eps = _random_episodes(4, rng)
    eps[0].reward, eps[1].reward = 1.0, 0.0
    adv = GRPOAdvantage().compute(eps, [[0, 1, 2, 3]])
    cfg = Config(micro_batch_size=2, num_minibatches=2, kl_coef=0.02, lr=1e-2)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    stats = grpo_update(model, None, opt, eps, adv, cfg, rng, pad_id=0)
    assert stats["optimizer_steps"] == 2
    stats = grpo_update(model, None, opt, eps, adv, cfg, rng, pad_id=0)
    assert stats["kl"] > 0


def test_ppo_epochs_move_ratio_away_from_one():
    from rubiks_rl.train_grpo import grpo_update
    rng = np.random.default_rng(2)
    model = _tiny_model()
    eps = _random_episodes(4, rng)
    eps[0].reward, eps[1].reward = 1.0, 0.0
    adv = GRPOAdvantage().compute(eps, [[0, 1, 2, 3]])
    cfg = Config(micro_batch_size=4, ppo_epochs=3, kl_coef=0.0, lr=1e-2)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    stats = grpo_update(model, None, opt, eps, adv, cfg, rng, pad_id=0)
    assert stats["optimizer_steps"] == 3
    assert stats["ratio_max"] - stats["ratio_min"] > 1e-4


def test_greedy_generation_matches_training_logprobs():
    """Left-padded generation and right-padded scoring agree on the sampled tokens."""
    from rubiks_rl.rl.logprobs import sequence_logprobs
    from rubiks_rl.rollout.generation import HFBackend
    model = _tiny_model(3)
    backend = HFBackend(model, pad_id=0, stop_ids={63}, batch_size=8)
    prompts = [[5, 9, 12], [7, 1, 2, 3, 4, 8, 9], [10, 11]]
    outs = backend.generate(prompts, max_new_tokens=6, greedy=True)
    width = max(len(p) + len(o) for p, o in zip(prompts, outs))
    ids = torch.zeros(len(prompts), width, dtype=torch.long)
    attn = torch.zeros_like(ids)
    for i, (p, o) in enumerate(zip(prompts, outs)):
        ids[i, :len(p) + len(o)] = torch.tensor(p + o)
        attn[i, :len(p) + len(o)] = 1
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=attn).logits
        lp = sequence_logprobs(model, ids, attn)
        sliced = sequence_logprobs(model, ids, attn, start=2)
    assert torch.allclose(sliced[:, 2:], lp[:, 2:], atol=1e-5) and (sliced[:, :2] == 0).all()
    for i, (p, o) in enumerate(zip(prompts, outs)):
        assert 1 <= len(o) <= 6
        for j, tok in enumerate(o):
            pos = len(p) + j
            assert logits[i, pos - 1].argmax().item() == tok
            assert lp[i, pos].item() == pytest.approx(torch.log_softmax(logits[i, pos - 1], -1)[tok].item(),
                                                      abs=1e-5)


# --- curriculum / test set -----------------------------------------------------

def test_curriculum_unlocks_and_mixes(table):
    cur = Curriculum(table, np.random.default_rng(0), start_depth=1, max_depth=3, min_episodes=16)
    batch = cur.sample(10)
    assert all(d == 1 for _, d in batch)
    for s, d in batch:
        assert table.distance(s) == d
    assert not cur.update([1] * 16, [True] * 12 + [False] * 4)   # 75% < 80%
    assert cur.update([1] * 16, [True] * 16)
    assert cur.current == 2
    depths = [d for _, d in cur.sample(10)]
    assert depths.count(2) == 8 and depths.count(1) == 2
    cur.update([2] * 100, [True] * 100)
    cur.update([3] * 100, [True] * 100)
    assert cur.current == 3   # capped at max_depth


def test_curriculum_excludes_held_out_states(table, tmp_path):
    test_set = load_or_create_test_set(tmp_path / "test.json", table, list(range(1, 12)), n_per_depth=50)
    keys = held_out_keys(test_set, table)
    assert sum(t["depth"] == 1 for t in test_set) == 9 and sum(t["depth"] == 5 for t in test_set) == 50
    cur = Curriculum(table, np.random.default_rng(0), start_depth=3, max_depth=3, exclude=keys)
    held_d3 = {int(encode(np.array(t["state"], np.uint8))[0]) for t in test_set if t["depth"] == 3}
    assert held_d3 <= cur.exclude
    sampled = {int(encode(s)[0]) for s, _ in cur.sample(500)}
    assert not sampled & held_d3
    # Depth 1 (9 states) and depth 2 (54) are too small to hold out.
    held_d1 = {int(encode(np.array(t["state"], np.uint8))[0]) for t in test_set if t["depth"] == 1}
    assert not held_d1 & cur.exclude
    # Saved once, reloaded identically.
    assert load_or_create_test_set(tmp_path / "test.json", table, list(range(1, 12))) == test_set


def test_random_walk_scrambles(table):
    rw = load_scrambler("2x2", "random_walk")
    rng = np.random.default_rng(0)
    for d in (1, 2, 5, 11):
        for s in rw.sample(d, 50, rng):
            assert 1 <= table.distance(s) <= d
    assert {rw.key(s) for s in rw.sample(1, 200, rng)} == {rw.key(apply_move(SOLVED, m)) for m in MOVES}


def test_random_walk_curriculum_and_test_set(tmp_path):
    rw = load_scrambler("2x2", "random_walk")
    test_set = load_or_create_test_set(tmp_path / "test.json", rw, [1, 2, 6], n_per_depth=50)
    assert sum(t["depth"] == 1 for t in test_set) == 9 and sum(t["depth"] == 6 for t in test_set) == 50
    keys = held_out_keys(test_set, rw)
    cur = Curriculum(rw, np.random.default_rng(0), start_depth=6, max_depth=20, exclude=keys)
    assert keys[6] <= cur.exclude and not keys[1] & cur.exclude
    batch = cur.sample(200)
    assert all(d == 6 for _, d in batch)
    assert not {rw.key(s) for s, _ in batch} & keys[6]
    # A cached file missing requested depths gets them appended; existing depths are kept.
    extended = load_or_create_test_set(tmp_path / "test.json", rw, [6, 7], n_per_depth=50)
    assert extended[:len(test_set)] == test_set and sum(t["depth"] == 7 for t in extended) == 50
    fresh = load_or_create_test_set(tmp_path / "fresh.json", rw, [7], n_per_depth=50)
    assert fresh == [t for t in extended if t["depth"] == 7]


def test_fixed_scrambles_cycle(table):
    fs = FixedScrambles(table, np.random.default_rng(0), n=4, depth=1)
    a, b = fs.sample(4), fs.sample(4)
    assert len({int(encode(s)[0]) for s, _ in a}) == 4
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a, b))


def test_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("lr: 1.0e-4\ngroup_size: 4\n")
    cfg = load_config(p, ["group_size=6", "use_lora=false", "eval_depths=[1,2]"])
    assert cfg.lr == 1e-4 and cfg.group_size == 6 and cfg.use_lora is False and cfg.eval_depths == [1, 2]
    with pytest.raises(ValueError):
        load_config(None, ["not_a_key=1"])
