import numpy as np
import pytest

from rubiks_rl.puzzles.cube2x2 import (
    MOVES, SOLVED, apply_move, apply_moves, inverse_sequence, is_solved,
    parse_moves, random_scramble, render,
)
from rubiks_rl.puzzles.cube2x2_bfs import DistanceTable, decode, encode
from rubiks_rl.env import CubeEnvConfig, extract_moves, observation_text, run_episode
from rubiks_rl.policies import oracle_policy, parse_state_from_prompt


@pytest.fixture(scope="session")
def table():
    return DistanceTable.load(verbose=False)


def test_move_orders():
    for m in MOVES:
        n = 2 if m.endswith("2") else 4
        s = SOLVED
        for _ in range(n):
            s = apply_move(s, m)
        assert is_solved(s), m
        assert not is_solved(apply_move(SOLVED, m))


def test_inverse_sequence_restores():
    rng = np.random.default_rng(0)
    for _ in range(200):
        seq = random_scramble(15, rng)
        assert is_solved(apply_moves(apply_moves(SOLVED, seq), inverse_sequence(seq)))


def test_render_matches_hand_checked_state():
    # R from solved: green column goes up, yellow comes to the front, etc.
    assert render(apply_move(SOLVED, "R")) == (
        "U: W G / W G\nF: G Y / G Y\nR: R R / R R\n"
        "B: W B / W B\nL: O O / O O\nD: Y B / Y B"
    )


def test_render_roundtrip():
    rng = np.random.default_rng(1)
    s = apply_moves(SOLVED, random_scramble(12, rng))
    assert np.array_equal(parse_state_from_prompt(render(s)), s)


def test_encode_decode_roundtrip():
    rng = np.random.default_rng(2)
    states = np.stack([apply_moves(SOLVED, random_scramble(10, rng)) for _ in range(50)])
    assert np.array_equal(decode(encode(states)), states)


def test_known_distance_distribution(table):
    # Known 2x2 half-turn-metric distribution; God's number is 11.
    assert table.counts() == {
        0: 1, 1: 9, 2: 54, 3: 321, 4: 1847, 5: 9992, 6: 50136,
        7: 227536, 8: 870072, 9: 1887748, 10: 623800, 11: 2644,
    }


def test_sampled_depth_and_optimal_solution(table):
    rng = np.random.default_rng(3)
    for d in range(1, 12):
        for s in table.sample(d, 5, rng):
            assert table.distance(s) == d
            sol = table.optimal_solution(s)
            assert len(sol) == d and is_solved(apply_moves(s, sol))


def test_parse_and_extract():
    assert parse_moves("R U' F2") == ["R", "U'", "F2"]
    assert parse_moves("R, U") == ["R", "U"]
    assert parse_moves("R L") is None          # L is not allowed
    all_faces = tuple(f + s for f in "RUFLBD" for s in ("", "'", "2"))
    assert parse_moves("L B' D2", all_faces) == ["L", "B'", "D2"]
    assert extract_moves("<moves>L B' D2</moves>", all_faces) == ["L", "B'", "D2"]
    assert parse_moves("") is None
    assert extract_moves("blah <moves>R</moves> then <moves>U2 F'</moves>") == ["U2", "F'"]
    assert extract_moves("no tag here, R U") is None


def test_observation_ends_with_format_instruction():
    text = observation_text(SOLVED, moves_used=0, move_budget=20)
    assert text.endswith(
        "Respond now with exactly one <moves>...</moves> tag and nothing else.\n"
        "Allowed moves: R R' R2 U U' U2 F F' F2"
    )
    assert "R U' F2" not in text


def test_episode_applies_full_tag_then_checks_solved():
    start = apply_move(SOLVED, "R")
    # R' would solve, but the rest of the tag still runs and unsolves.
    r = run_episode(lambda msgs: "<moves>R' F</moves>", start, CubeEnvConfig(max_turns=1))
    assert not r.solved and r.moves == ["R'", "F"]
    r = run_episode(lambda msgs: "<moves>R'</moves>", start)
    assert r.solved and r.moves == ["R'"] and r.reward == 1.0


def test_format_error_ends_episode():
    r = run_episode(lambda msgs: "I think R'", apply_move(SOLVED, "R"))
    assert not r.solved and r.format_error and r.turns == 1 and r.reward == 0


def test_strict_format_rejects_text_outside_the_tag():
    start = apply_move(SOLVED, "R")
    dirty = "ok\n<moves>R'</moves>\n"
    loose = run_episode(lambda msgs: dirty, start, CubeEnvConfig(max_turns=1))
    assert loose.solved and loose.moves == ["R'"]
    strict = CubeEnvConfig(max_turns=1, strict_format=True)
    bad = run_episode(lambda msgs: dirty, start, strict)
    assert bad.format_error and not bad.solved and bad.moves == []
    good = run_episode(lambda msgs: "  <moves>R'</moves>  ", start, strict)
    assert good.solved and good.moves == ["R'"]
    illegal = run_episode(lambda msgs: "<moves>R L</moves>", start, strict)
    assert illegal.format_error and not illegal.solved
    two = run_episode(lambda msgs: "<moves>R'</moves><moves>U</moves>", start, strict)
    assert two.format_error and not two.solved
    several = run_episode(lambda msgs: "<moves>R' U</moves>", start, strict)
    assert not several.format_error and several.moves == ["R'", "U"] and not several.solved


def test_single_move_prompt_rejects_a_second_move():
    from rubiks_rl.puzzles.cube2x2 import ONE_MOVE_SYSTEM_PROMPT
    start = apply_move(SOLVED, "R")
    cfg = CubeEnvConfig(max_turns=1, strict_format=True, single_move=True)
    seen = []

    def policy(msgs):
        seen.append(msgs)
        return "<moves>R' U</moves>"

    bad = run_episode(policy, start, cfg)
    assert seen[0][0]["content"] == ONE_MOVE_SYSTEM_PROMPT
    assert "containing one move" in seen[0][1]["content"]
    assert bad.format_error and not bad.solved and bad.moves == []
    good = run_episode(lambda msgs: "<moves>R'</moves>", start, cfg)
    assert good.solved and good.moves == ["R'"]


def test_move_budget():
    cfg = CubeEnvConfig(move_budget=5, max_turns=10)
    r = run_episode(lambda msgs: "<moves>U U2</moves>", apply_move(SOLVED, "R"), cfg)
    assert not r.solved and r.moves_used == 5


def test_markov_history_sends_only_current_state():
    seen = []
    def policy(msgs):
        seen.append(len(msgs))
        return "<moves>U</moves>"
    run_episode(policy, apply_move(SOLVED, "R"), CubeEnvConfig(max_turns=3, history="markov"))
    assert seen == [2, 2, 2]


def test_oracle_policy_is_optimal(table):
    rng = np.random.default_rng(4)
    for d in (3, 7, 11):
        for s in table.sample(d, 3, rng):
            r = run_episode(oracle_policy(table, chunk=3), s, optimal_length=d)
            assert r.solved and r.excess_moves == 0
