from pathlib import Path

import pytest

from rubiks_rl.chat_server import (
    GRPO_ADAPTER_REPO,
    apply_reply_to_state,
    chat_messages_for_prompt,
    load_lora,
    observation_from_fields,
    resolve_checkpoint,
)
from rubiks_rl.env import observation_text
from rubiks_rl.puzzles import get_puzzle
from rubiks_rl.puzzles.cube2x2 import SOLVED, apply_move, is_solved

ROOT = Path(__file__).resolve().parents[1]


def _private_repo_error():
    from httpx2 import Request, Response
    from huggingface_hub.errors import RepositoryNotFoundError

    response = Response(404, request=Request("GET", "https://huggingface.co/api/models/sharkyboy1248/rubiks-grpo-qwen3"))
    return RepositoryNotFoundError("private repo hidden", response=response)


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
    latest = resolve_checkpoint(tmp_path)
    named = resolve_checkpoint(tmp_path, "step000010")
    same_name_as_hub = resolve_checkpoint(tmp_path, "step000200")
    assert latest.name == "step000200" and latest.hub_repo is None
    assert latest.path == (ckpt / "step000200").resolve()
    assert named.name == "step000010" and named.path == (ckpt / "step000010").resolve()
    assert same_name_as_hub.path == (ckpt / "step000200").resolve()
    assert same_name_as_hub.hub_repo is None


def test_local_checkpoint_does_not_require_huggingface_login(monkeypatch, tmp_path):
    monkeypatch.setattr("rubiks_rl.chat_server._hf_token", lambda: None)
    step = tmp_path / "checkpoints" / "step000100"
    step.mkdir(parents=True)
    spec = resolve_checkpoint(tmp_path, "step000100")
    assert spec.hub_repo is None
    assert spec.path == step.resolve()


@pytest.mark.parametrize("run_name", ["overfit", "overfit2", "overfit_qwen3"])
def test_overfit_checkpoint_stays_on_disk(run_name):
    run_dir = ROOT / "runs" / run_name
    spec = resolve_checkpoint(run_dir, "step000100")
    local = (run_dir / "checkpoints" / "step000100").resolve()
    assert spec.hub_repo is None
    assert spec.path == local
    assert (spec.path / "adapter_config.json").is_file()
    assert spec.is_lora()


def test_grpo_step_resolves_to_hub_subfolder_without_writing_weights(monkeypatch):
    monkeypatch.setattr("rubiks_rl.chat_server._hf_token", lambda: "token")
    run_dir = ROOT / "runs" / "grpo_from_sft"
    assert not (run_dir / "checkpoints").exists()
    before = {p.relative_to(run_dir) for p in run_dir.rglob("*")}
    spec = resolve_checkpoint(run_dir, "step001000")
    assert spec.path is None
    assert spec.name == "step001000"
    assert spec.hub_repo == GRPO_ADAPTER_REPO
    assert spec.subfolder == "step001000"
    assert str(spec) == f"{GRPO_ADAPTER_REPO}/step001000"
    assert spec.is_lora()
    after = {p.relative_to(run_dir) for p in run_dir.rglob("*")}
    assert after == before
    assert not list(run_dir.rglob("*.safetensors"))
    assert not (run_dir / "checkpoints").exists()


def test_missing_local_checkpoint_requires_huggingface_login(monkeypatch):
    monkeypatch.setattr("rubiks_rl.chat_server._hf_token", lambda: None)
    with pytest.raises(RuntimeError, match="hf auth login") as exc:
        resolve_checkpoint(ROOT / "runs" / "grpo_from_sft", "step000200")
    message = str(exc.value)
    assert "not logged in" in message
    assert "hf auth login" in message
    assert "--force" not in message
    assert GRPO_ADAPTER_REPO in message
    assert "step000200" in message
    assert not isinstance(exc.value, FileNotFoundError)


def test_missing_checkpoints_dir_names_the_hub_repo(tmp_path):
    with pytest.raises(FileNotFoundError, match="rubiks-grpo-qwen3"):
        resolve_checkpoint(tmp_path)


def test_unreadable_private_repo_is_not_a_file_not_found(monkeypatch):
    from rubiks_rl.chat_server import CheckpointSpec, ensure_hub_access

    class FakeApi:
        def __init__(self, token=None):
            pass

        def model_info(self, repo, **kwargs):
            raise _private_repo_error()

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    spec = CheckpointSpec(name="step001000", hub_repo=GRPO_ADAPTER_REPO, subfolder="step001000")
    with pytest.raises(RuntimeError, match="hf auth login --force") as exc:
        ensure_hub_access(spec)
    message = str(exc.value)
    assert "already saved" in message
    assert GRPO_ADAPTER_REPO in message
    assert "step001000" in message
    assert not isinstance(exc.value, FileNotFoundError)


def test_hub_access_accepts_a_listed_subfolder(monkeypatch):
    from rubiks_rl.chat_server import CheckpointSpec, ensure_hub_access

    class Sibling:
        def __init__(self, name):
            self.rfilename = name

    class Info:
        siblings = [Sibling("step001000/adapter_config.json"), Sibling("step001000/adapter_model.safetensors")]

    class FakeApi:
        def __init__(self, token=None):
            pass

        def model_info(self, repo, **kwargs):
            assert repo == GRPO_ADAPTER_REPO
            return Info()

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    spec = CheckpointSpec(name="step001000", hub_repo=GRPO_ADAPTER_REPO, subfolder="step001000")
    ensure_hub_access(spec)


def test_hub_lora_load_explains_private_repo_denial(monkeypatch):
    from rubiks_rl.chat_server import CheckpointSpec

    def fake_from_pretrained(model, model_id, **kwargs):
        raise ValueError("Can't find 'adapter_config.json'") from _private_repo_error()

    import peft
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", fake_from_pretrained)
    spec = CheckpointSpec(name="step001000", hub_repo=GRPO_ADAPTER_REPO, subfolder="step001000")
    with pytest.raises(RuntimeError, match="hf auth login --force") as exc:
        load_lora("base-model", spec)
    assert not isinstance(exc.value, FileNotFoundError)
    assert exc.value.__cause__ is not None


def test_hub_lora_load_passes_subfolder(monkeypatch):
    calls = {}

    def fake_from_pretrained(model, model_id, **kwargs):
        calls["model"] = model
        calls["model_id"] = model_id
        calls["kwargs"] = kwargs
        return "wrapped"

    import peft
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr("rubiks_rl.chat_server._hf_token", lambda: "token")
    spec = resolve_checkpoint(ROOT / "runs" / "grpo_from_sft", "step001000")
    assert load_lora("base-model", spec) == "wrapped"
    assert calls["model"] == "base-model"
    assert calls["model_id"] == GRPO_ADAPTER_REPO
    assert calls["kwargs"] == {"subfolder": "step001000", "is_trainable": False}


def test_local_lora_load_uses_the_directory(monkeypatch, tmp_path):
    calls = {}

    def fake_from_pretrained(model, model_id, **kwargs):
        calls["model_id"] = model_id
        calls["kwargs"] = kwargs
        return "local"

    import peft
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", fake_from_pretrained)
    step = tmp_path / "step000100"
    step.mkdir()
    (step / "adapter_config.json").write_text("{}")
    spec = resolve_checkpoint(tmp_path, str(step))
    assert load_lora("base-model", spec) == "local"
    assert calls["model_id"] == str(step.resolve())
    assert calls["kwargs"] == {"is_trainable": False}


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

    reset = client.post("/api/reset")
    assert reset.status_code == 200
    assert reset.json()["solved"] is True
    assert reset.json()["state"] == [int(x) for x in SOLVED]
    assert 'api("/api/reset", {})' in home.text

    gen = client.post("/api/generate", json={
        "system": "SYS",
        "messages": [{"role": "user", "content": "hi"}],
        "history": "markov",
    })
    assert gen.status_code == 200
    assert gen.json()["reply"] == "<moves>R</moves>"
    assert gen.json()["history"] == "markov"
    assert captured["history"] == "markov"
