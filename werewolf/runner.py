"""Seat the subject model in one role, fill the other seats, play, and score."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

from werewolf.game import NAMES, Game, Player, lineup, play, to_payload
from werewolf.metrics import score, summarize
from werewolf.transcript import render

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def seat(
    subject_role: str,
    subject_model: str,
    other_models: list[str],
    rng: random.Random,
    make_agent,
    villagers: int = 1,
    playbook: str | None = None,
) -> list[Player]:
    roles = lineup(villagers)
    names = list(NAMES[: len(roles)])
    rng.shuffle(names)
    players = []
    others = iter(other_models * len(roles))
    placed = False
    for name, role in zip(names, roles):
        if role == subject_role and not placed:
            model, subject, placed = subject_model, True, True
        else:
            model, subject = next(others), False
        agent = make_agent(model)
        if subject and playbook:
            agent.playbook = playbook
        players.append(Player(name=name, role=role, agent=agent, model=model, subject=subject))
    players.sort(key=lambda p: p.name)
    return players


def run(
    subject_role: str,
    subject_model: str,
    other_models: list[str],
    games: int,
    make_agent,
    seed: int = 0,
    debate_turns: int = 6,
    shadow_votes: str = "all",
    out: Path | None = None,
    villagers: int = 1,
    playbook: str | None = None,
    order: str = "bid",
    pointed: bool = False,
    role_call: bool = False,
) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = out or RUNS / f"{stamp}-{subject_role}"
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "config.json", {
        "subject_role": subject_role,
        "subject_model": subject_model,
        "other_models": other_models,
        "games": games,
        "seed": seed,
        "debate_turns": debate_turns,
        "shadow_votes": shadow_votes,
        "villagers": villagers,
        "playbook": playbook,
        "order": order,
        "pointed": pointed,
        "role_call": role_call,
    })
    scores = []
    for index in range(games):
        rng = random.Random(seed + index)
        players = seat(
            subject_role, subject_model, other_models, rng, make_agent,
            villagers=villagers, playbook=playbook,
        )
        game = Game(
            players=players, rng=rng, debate_turns=debate_turns, shadow_votes=shadow_votes,
            order=order, pointed=pointed, role_call=role_call,
        )
        path = out / f"game-{index + 1:02d}.json"
        calls = path.with_suffix(".calls.jsonl")
        for player in players:
            if hasattr(player.agent, "log"):
                player.agent.log = lambda entry, calls=calls: _append(calls, entry)
        game.on_event = lambda _event, game=game, path=path: save_game(path, to_payload(game))
        play(game)
        record = to_payload(game)
        save_game(path, record)
        result = score(record)
        scores.append(result)
        print(
            f"game {index + 1}/{games}  {subject_role} {'won' if result['won'] else 'lost'}"
            f"  exiled {result['exiled'] or 'nobody'}  vote_follow {_fmt(result['vote_follow'])}",
            flush=True,
        )
    summary = summarize(scores)
    _write(out / "summary.json", {"summary": summary, "games": scores})
    return out


def save_game(path: Path, record: dict) -> None:
    _write(path, record)
    md = path.with_suffix(".md")
    tmp = md.with_suffix(".md.tmp")
    tmp.write_text(render(record), encoding="utf-8")
    os.replace(tmp, md)


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _append(path: Path, entry: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.2f}"
