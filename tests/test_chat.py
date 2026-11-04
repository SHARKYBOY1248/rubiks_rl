import pytest

from rubiks_rl.chat_server import (
    apply_reply_to_state,
    chat_messages_for_prompt,
    observation_from_fields,
    resolve_checkpoint,
)
from rubiks_rl.env import observation_text
from rubiks_rl.puzzles import get_puzzle
from rubiks_rl.puzzles.cube2x2 import SOLVED, apply_move, is_solved


PUZZLE = get_puzzle("2x2")


def test_observation_helper_matches_env():
    state = apply_move(SOLVED, "R")
    text = observation_from_fields(state, moves_left=15, move_budget=20, puzzle=PUZZLE)
    assert text == observation_text(state, 5, 20, PUZZLE)
    assert "Moves used so far: 5 of 20" in text
    assert PUZZLE.render(state) in text


def test_observation_rejects_left_gt_budget():
    with pytest.raises(ValueError, match="moves_left"):
        observation_from_fields(SOLVED, moves_left=21, move_budget=20, puzzle=PUZZLE)


def test_apply_reply_turns_cube():
    state = apply_move(SOLVED, "R'")
    new, moves, skipped = apply_reply_to_state(state, "ok\n<moves>R</moves>\n", PUZZLE)
    assert moves == ["R"] and skipped == []
    assert is_solved(new)


def test_apply_reply_stops_at_moves_left():
    new, moves, skipped = apply_reply_to_state(
        SOLVED, "<moves>R U F</moves>", PUZZLE, moves_left=2)
    assert moves == ["R", "U"] and skipped == ["F"]
    assert not is_solved(new)


def test_apply_reply_requires_tag():
    with pytest.raises(ValueError, match="no valid"):
        apply_reply_to_state(SOLVED, "I would turn R", PUZZLE)


def test_markov_prompt_is_system_plus_last_user_only():
    msgs = chat_messages_for_prompt("SYS", [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "second"},
    ], "markov")
    assert msgs == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "second"},
    ]


def test_full_prompt_keeps_whole_chat():
    thread = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "second"},
    ]
    msgs = chat_messages_for_prompt("SYS", thread, "full")
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[1:] == thread


def test_resolve_checkpoint_picks_latest(tmp_path):
    ckpt = tmp_path / "checkpoints"
    (ckpt / "step000010").mkdir(parents=True)
    (ckpt / "step000200").mkdir()
    (ckpt / "step000050").mkdir()
    assert resolve_checkpoint(tmp_path).name == "step000200"
    assert resolve_checkpoint(tmp_path, "step000010").name == "step000010"


def _dummy_session():
    from types import SimpleNamespace

    from rubiks_rl.chat_server import STICKER_HEX, pack_cube
    from rubiks_rl.puzzles.cube2x2 import COLORS, FACES
    from rubiks_rl.training.config import Config

    captured = {}

    def info():
        return {
            "run": "overfit",
            "run_dir": "runs/overfit",
            "checkpoint": "step000100",
            "checkpoint_dir": "x",
            "model_name": "dummy",
            "has_adapter": True,
            "history": "markov",
            "puzzle": "2x2",
            "system_prompt": PUZZLE.system_prompt,
            "legal_moves": list(PUZZLE.legal_moves),
            "move_budget": 20,
            "max_new_tokens": 256,
            "temperature": 1.0,
            "faces": list(FACES),
            "color_letters": COLORS,
            "sticker_hex": [STICKER_HEX[c] for c in COLORS],
            "solved": pack_cube(PUZZLE.solved_state.copy(), PUZZLE),
        }

    def generate(system, messages, history, temperature, max_new_tokens, greedy):
        captured["history"] = history
        captured["messages"] = messages
        return "<moves>R</moves>"

    return SimpleNamespace(puzzle=PUZZLE, cfg=Config(), info=info, generate=generate), captured


def test_observation_and_apply_reply_endpoints():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from rubiks_rl.chat_server import create_app, pack_cube

    session, captured = _dummy_session()
    client = TestClient(create_app(session))
    home = client.get("/")
    assert home.status_code == 200
    assert "Markov" in home.text
    state = pack_cube(apply_move(SOLVED, "R"), PUZZLE)["state"]

    obs = client.post("/api/observation", json={"state": state, "moves_left": 15, "move_budget": 20})
    assert obs.status_code == 200
    assert obs.json()["text"] == observation_text(apply_move(SOLVED, "R"), 5, 20, PUZZLE)

    moved = client.post("/api/move", json={"state": pack_cube(SOLVED, PUZZLE)["state"], "move": "R"})
    assert moved.status_code == 200
    assert moved.json()["render"] == PUZZLE.render(apply_move(SOLVED, "R"))

    applied = client.post("/api/apply-reply", json={
        "state": pack_cube(apply_move(SOLVED, "R'"), PUZZLE)["state"],
        "reply": "<moves>R</moves>",
    })
    assert applied.status_code == 200
    assert applied.json()["solved"] is True
    assert applied.json()["applied"] == ["R"]
    assert applied.json()["skipped"] == []

    capped = client.post("/api/apply-reply", json={
        "state": pack_cube(SOLVED, PUZZLE)["state"],
        "reply": "<moves>R U F</moves>",
        "moves_left": 1,
    })
    assert capped.status_code == 200
    assert capped.json()["applied"] == ["R"]
    assert capped.json()["skipped"] == ["U", "F"]

    gen = client.post("/api/generate", json={
        "system": "SYS",
        "messages": [{"role": "user", "content": "hi"}],
        "history": "markov",
    })
    assert gen.status_code == 200
    assert gen.json()["reply"] == "<moves>R</moves>"
    assert gen.json()["history"] == "markov"
    assert captured["history"] == "markov"
