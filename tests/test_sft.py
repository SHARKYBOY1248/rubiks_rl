"""SFT data and the teacher-forcing loss. No model download."""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from rubiks_rl.env import extract_moves  # noqa: E402
from rubiks_rl.policies import parse_state_from_prompt  # noqa: E402
from rubiks_rl.puzzles.cube2x2 import (  # noqa: E402
    ONE_MOVE_SYSTEM_PROMPT, PUZZLE, SOLVED, apply_move, apply_moves, inverse_sequence, is_solved, render,
)
from rubiks_rl.sft.build import (  # noqa: E402
    BuildConfig, bfs_scrambles, build_dataset, load_build_config, requested_counts, sample_pool,
)
from rubiks_rl.training.config import Config, load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_bfs_inverse_returns_to_solved():
    found = bfs_scrambles(3)
    assert [len(found[d]) for d in (1, 2, 3)] == [9, 54, 321]
    state, path = next((s, p) for s, p in found[1] if p == ["R"])
    assert np.array_equal(state, apply_move(SOLVED, "R"))
    assert inverse_sequence(path) == ["R'"]
    rng = np.random.default_rng(0)
    for depth, pairs in found.items():
        for i in rng.choice(len(pairs), size=8, replace=False):
            cube, scramble = pairs[int(i)]
            assert len(scramble) == depth
            assert np.array_equal(apply_moves(SOLVED, scramble), cube)
            undo = inverse_sequence(scramble)
            assert len(undo) == depth
            assert is_solved(apply_moves(cube, undo))


def test_sample_pool_repeats_only_when_smaller():
    small = sample_pool(list(range(9)), 20, np.random.default_rng(0))
    assert len(small) == 20 and set(small) == set(range(9))
    big = sample_pool(list(range(100)), 30, np.random.default_rng(1))
    assert len(big) == 30 and len(set(big)) == 30
    assert requested_counts(8000, [1, 6]) == {1: 8000, 6: 8000}
    assert requested_counts({1: 3, 6: 5}, [1, 6]) == {1: 3, 6: 5}
    with pytest.raises(ValueError):
        requested_counts({1: 8000}, [1, 6])


def test_jsonl_row_is_one_undo(tmp_path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("distance table should not be loaded")

    monkeypatch.setattr("rubiks_rl.puzzles.cube2x2_bfs.DistanceTable.load", boom)
    build_dataset(BuildConfig(out_dir=str(tmp_path), depths=[1, 3], per_depth={1: 12, 3: 10},
                              move_budget=20, seed=1))
    rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    d1 = [r for r in rows if r["depth"] == 1]
    d3 = [r for r in rows if r["depth"] == 3]

    def state_of(row):
        return parse_state_from_prompt(row["messages"][1]["content"]).tobytes()

    assert len(d1) == 12
    assert len({state_of(r) for r in d1}) == 9          # 9 states, repeated to fill 12
    assert len(d3) == 10 and len({state_of(r) for r in d3}) == 10

    r_state = apply_move(SOLVED, "R")
    row = next(r for r in d1 if np.array_equal(parse_state_from_prompt(r["messages"][1]["content"]), r_state))
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
    assert row["messages"][0]["content"] == PUZZLE.system_prompt
    user = row["messages"][1]["content"]
    assert user.startswith("Current state:\n")
    assert render(r_state) in user
    assert "Moves used so far: 0 of 20." in user
    assert row["messages"][2]["content"] == "<moves>R'</moves>"

    deep = d3[0]
    moves = extract_moves(deep["messages"][2]["content"])
    assert deep["messages"][2]["content"] == "<moves>" + " ".join(moves) + "</moves>"
    assert len(moves) == 3
    assert is_solved(apply_moves(parse_state_from_prompt(deep["messages"][1]["content"]), moves))

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["seed"] == 1
    assert manifest["depths"] == [1, 3]
    assert manifest["per_depth"] == {"1": 12, "3": 10}
    assert manifest["unique_states"] == {"1": 9, "3": 321}
    assert manifest["examples"] == {"1": 12, "3": 10}


def test_sft_configs_and_kl_reference():
    data = load_build_config(ROOT / "configs" / "sft_data.yaml")
    assert data.depths == [1, 2, 3, 4, 5, 6] and data.per_depth == 8000 and data.move_budget == 20
    from rubiks_rl.train_sft import SftConfig, load_sft_config
    sft = load_sft_config(ROOT / "configs" / "sft.yaml")
    assert sft.lora_target_modules == Config().lora_target_modules == SftConfig().lora_target_modules
    assert sft.model_name == "Qwen/Qwen3-0.6B" and sft.enable_thinking is False
    assert sft.epochs == 2 and sft.micro_batch_size == 4 and sft.lora_rank == 32 and sft.lora_alpha == 64
    assert sft.eval_interval == 1 and sft.eval_depths == [1, 2, 3, 6]
    grpo = load_config(ROOT / "configs" / "grpo_from_sft.yaml")
    assert grpo.kl_reference == "init"
    assert grpo.init_adapter == "runs/sft_qwen3/checkpoints/epoch0002"
    assert grpo.kl_coef == pytest.approx(1e-4)
    assert grpo.scramble == "exact" and grpo.fixed_scrambles == 0
    assert grpo.start_depth == 1 and grpo.max_depth == 6
    assert grpo.enable_thinking is False and grpo.lora_rank == 32 and grpo.lora_alpha == 64
    # Unset GRPO knobs stay at Config defaults.
    assert grpo.batch_size == 32 and grpo.group_size == 8 and grpo.lr == pytest.approx(1e-5)
    assert grpo.num_steps == 2000 and grpo.move_budget == 20 and grpo.history == "markov"
    assert grpo.eval_interval == 50 and grpo.eval_sampled is False
    assert Config().kl_reference == "base"
    with pytest.raises(ValueError, match="init_adapter"):
        Config(kl_reference="init")
    with pytest.raises(ValueError, match="unknown config keys"):
        load_build_config(None, ["nope=1"])
    with pytest.raises(ValueError, match="unknown config keys"):
        load_sft_config(None, ["nope=1"])


def test_one_move_config_and_grpo_run():
    from rubiks_rl.sft.build_one_move import load_one_move_config
    from rubiks_rl.train_sft import load_sft_config
    data = load_one_move_config(ROOT / "configs" / "sft_data_one_move.yaml")
    assert data.depths == list(range(1, 12))
    assert data.move_budget == 30
    assert data.per_depth[1] == 200 and data.per_depth[9] == 25000 and data.per_depth[11] == "all"
    sft = load_sft_config(ROOT / "configs" / "sft_one_move.yaml")
    assert sft.data_dir == "data/sft/one_move_d1-11" and sft.out_dir == "runs/sft_one_move"
    assert sft.move_budget == 30 and sft.strict_format is True and sft.single_move is True
    assert sft.gamma == pytest.approx(0.95)
    assert sft.eval_depths == list(range(1, 12))
    grpo = load_config(ROOT / "configs" / "grpo_one_move.yaml")
    assert grpo.init_adapter == "runs/sft_one_move/checkpoints/epoch0002"
    assert grpo.kl_reference == "init" and grpo.kl_coef == pytest.approx(0.01)
    assert grpo.gamma == pytest.approx(0.95) and grpo.move_budget == 30
    assert grpo.start_depth == 1 and grpo.max_depth == 11 and grpo.unlock_threshold == pytest.approx(0.8)
    assert grpo.strict_format is True and grpo.single_move is True and grpo.early_stop_patience == 2
    assert grpo.early_stop_min_delta == pytest.approx(0.01)
    assert grpo.eval_depths == list(range(1, 12)) and grpo.out_dir == "runs/grpo_one_move"
    assert Config().strict_format is False and Config().single_move is False and Config().early_stop_patience == 0
    assert Config().move_budget == 20


def test_unroll_emits_one_row_per_step():
    from rubiks_rl.sft.build_one_move import unroll

    depth1 = apply_move(SOLVED, "R")
    depth2 = apply_move(depth1, "U")

    def key(state):
        return np.asarray(state, dtype=np.uint8).tobytes()

    script = {key(depth2): "U'", key(depth1): "R'"}

    class Scripted:
        def best_moves(self, state):
            return [script[key(state)]]

    rows = unroll(Scripted(), depth2, 2, np.random.default_rng(0))
    assert [(move, depth) for _, move, depth in rows] == [("U'", 2), ("R'", 1)]
    assert np.array_equal(rows[0][0], depth2)
    assert np.array_equal(rows[1][0], depth1)
    assert is_solved(apply_move(rows[1][0], "R'"))


def test_one_move_rows_are_single_optimal_moves(tmp_path):
    from rubiks_rl.sft.build_one_move import OneMoveConfig, build_dataset, make_one_move_example

    state = apply_move(SOLVED, "R")
    row = make_one_move_example(state, "R'", 1, 30)
    assert row["messages"][0]["content"] == ONE_MOVE_SYSTEM_PROMPT
    assert "exactly one legal move" in row["messages"][0]["content"]
    assert "containing one move" in row["messages"][1]["content"]
    assert row["messages"][2]["content"] == "<moves>R'</moves>"
    assert "Moves used so far: 0 of 30." in row["messages"][1]["content"]
    assert is_solved(apply_move(parse_state_from_prompt(row["messages"][1]["content"]), "R'"))

    depth1 = [apply_move(SOLVED, m).copy() for m in ("R", "U", "F", "R2")]
    depth2 = [apply_moves(SOLVED, ["R", m]).copy() for m in ("U", "F", "R", "U'", "F'", "R2", "U2", "F2", "R'")]
    held = depth2[0]
    by_depth = {1: depth1, 2: depth2}

    class FakeTable:
        def counts(self):
            return {d: len(v) for d, v in by_depth.items()}

        def key(self, s):
            return int.from_bytes(np.asarray(s, dtype=np.uint8).tobytes(), "little")

        def sample(self, depth, n, rng):
            pool = by_depth[depth]
            idx = rng.choice(len(pool), size=n, replace=len(pool) < n)
            return [pool[int(i)].copy() for i in np.atleast_1d(idx)]

        def best_moves(self, s):
            return ["R"]

    test_path = tmp_path / "test_set.json"
    items = [{"depth": 1, "state": s.tolist()} for s in depth1]
    items.append({"depth": 2, "state": held.tolist()})
    test_path.write_text(json.dumps(items))
    out = tmp_path / "sft"
    build_dataset(OneMoveConfig(
        out_dir=str(out), depths=[1, 2], per_depth={1: 6, 2: "all"},
        move_budget=30, seed=0, test_set_path=str(test_path),
    ), table=FakeTable())
    rows = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    d1 = [r for r in rows if r["depth"] == 1]
    d2 = [r for r in rows if r["depth"] == 2]
    n_starts_d2 = len(depth2) - 1
    assert len(d2) == n_starts_d2
    assert len(d1) == 6 + n_starts_d2
    assert [r["depth"] for r in rows[:6]] == [1] * 6
    assert [r["depth"] for r in rows[6:]] == [2, 1] * n_starts_d2
    held_key = int.from_bytes(held.tobytes(), "little")
    for r in d2:
        assert r["messages"][2]["content"] == "<moves>R</moves>"
        assert "of 30." in r["messages"][1]["content"]
        cube = parse_state_from_prompt(r["messages"][1]["content"])
        assert int.from_bytes(cube.tobytes(), "little") != held_key
    for start_row, next_row in zip(rows[6::2], rows[7::2]):
        cube = parse_state_from_prompt(start_row["messages"][1]["content"])
        after = apply_move(cube, "R")
        assert np.array_equal(parse_state_from_prompt(next_row["messages"][1]["content"]), after)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["label"] == "one_optimal_path" and manifest["per_depth"] == {"1": 6, "2": "all"}
    assert manifest["starts"] == {"1": 6, "2": n_starts_d2}
    assert manifest["examples"] == {"1": 6 + n_starts_d2, "2": n_starts_d2}


def test_generation_trims_at_moves_tag():
    torch = pytest.importorskip("torch")
    from rubiks_rl.rollout.generation import HFBackend, trim_to_stop_string

    def decode(ids):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return "".join(chr(i) for i in ids)

    ids = [ord(c) for c in "xx</moves>yy"]
    assert trim_to_stop_string(ids, decode, "</moves>") == [ord(c) for c in "xx</moves>"]
    assert trim_to_stop_string(ids, decode, "absent") == ids

    text = "<moves>R</moves>TAIL"
    extra = [ord(c) for c in text]
    seen = {}

    class Model:
        training = False

        def parameters(self):
            yield torch.zeros(1)

        def eval(self):
            pass

        def train(self, mode=True):
            pass

        def generate(self, input_ids, attention_mask, generation_config, tokenizer=None):
            seen["stop"] = list(generation_config.stop_strings)
            add = torch.tensor(extra, dtype=torch.long)[None, :].repeat(input_ids.shape[0], 1)
            return torch.cat([input_ids.cpu(), add], 1)

    class Tok:
        def decode(self, token_ids, skip_special_tokens=True):
            return decode(token_ids)

    backend = HFBackend(Model(), pad_id=0, stop_ids=set(), tokenizer=Tok())
    out = backend.generate([[1, 2, 3]], max_new_tokens=40, greedy=True)
    assert seen["stop"] == ["</moves>"]
    assert decode(out[0]) == "<moves>R</moves>"


def test_early_stop_after_two_flat_evals():
    from rubiks_rl.training.evaluation import early_stop_update
    best, streak, stop = early_stop_update(None, 0, 0.5, 0.1, 2)
    assert (best, streak, stop) == (0.5, 0, False)
    best, streak, stop = early_stop_update(best, streak, 0.55, 0.1, 2)
    assert (best, streak, stop) == (0.5, 1, False)
    best, streak, stop = early_stop_update(best, streak, 0.59, 0.1, 2)
    assert (best, streak, stop) == (0.5, 2, True)
    best, streak, stop = early_stop_update(0.5, 1, 0.7, 0.1, 2)
    assert (best, streak, stop) == (0.7, 0, False)
    assert early_stop_update(0.5, 3, 0.0, 0.1, 0) == (0.5, 0, False)


def test_sft_loss_is_mean_of_sequence_means():
    torch = pytest.importorskip("torch")
    from transformers import LlamaConfig, LlamaForCausalLM

    from rubiks_rl.train_sft import collate_sft, sft_loss

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )).eval()
    # Prompt lengths differ, so a token-mean and a sequence-mean are different reductions.
    examples = [([1, 2, 3, 4, 5], 3), ([6, 7, 8, 9, 10, 11], 2)]
    input_ids, attention_mask, loss_mask = collate_sft(examples, pad_id=0, device=torch.device("cpu"))
    assert loss_mask[0].tolist() == [0, 0, 0, 1, 1, 0]
    assert loss_mask[1].tolist() == [0, 0, 1, 1, 1, 1]

    loss = sft_loss(model, input_ids, attention_mask, loss_mask)
    with torch.no_grad():
        full = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                     logits_to_keep=0).logits
        nll = torch.nn.functional.cross_entropy(full[:, :-1].float().reshape(-1, full.shape[-1]),
                                                input_ids[:, 1:].reshape(-1), reduction="none").view(input_ids.shape[0], -1)
        mask = loss_mask[:, 1:]
        per_seq = (nll * mask).sum(1) / mask.sum(1)
    assert loss.item() == pytest.approx(per_seq.mean().item(), rel=1e-5, abs=1e-5)

    before = [p.detach().clone() for p in model.parameters()]
    loss.backward()
    torch.optim.AdamW(model.parameters(), lr=1e-2).step()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
