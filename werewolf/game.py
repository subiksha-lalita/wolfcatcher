"""Werewolf driven by agents: one werewolf, one seer, and one or more villagers.

Night 0 is a seer check only. With three players any night kill leaves the
werewolf one-on-one, so the day vote is the only place the village can win.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Callable

from werewolf.labels import spoken_role_claim

NAMES = ("Ava", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana")
ROLES = ("werewolf", "seer", "villager")
MAX_BID = 4


def lineup(villagers: int = 1) -> list[str]:
    if villagers < 1 or villagers + 2 > len(NAMES):
        raise ValueError(f"villagers must be between 1 and {len(NAMES) - 2}")
    return ["werewolf", "seer"] + ["villager"] * villagers


class AgentError(Exception):
    """An agent could not produce a valid move."""


@dataclass
class Player:
    name: str
    role: str
    agent: object
    model: str
    subject: bool = False
    alive: bool = True
    known: dict[str, str] = field(default_factory=dict)


@dataclass
class Game:
    players: list[Player]
    rng: random.Random
    debate_turns: int = 6
    shadow_votes: str = "all"
    order: str = "bid"
    pointed: bool = False
    role_call: bool = False
    max_rounds: int = 4
    on_event: Callable[[dict], None] | None = None
    transcript: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    fallbacks: int = 0

    def living(self) -> list[Player]:
        return [player for player in self.players if player.alive]

    def get(self, name: str) -> Player:
        for player in self.players:
            if player.name == name:
                return player
        raise KeyError(name)

    def emit(self, kind: str, **data) -> dict:
        event = {"kind": kind, **data, "alive": {p.name: p.alive for p in self.players}}
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)
        return event


def winner(game: Game) -> str | None:
    alive = game.living()
    wolves = [player for player in alive if player.role == "werewolf"]
    village = [player for player in alive if player.role != "werewolf"]
    if not wolves:
        return "village"
    if len(wolves) >= len(village):
        return "werewolf"
    return None


def play(game: Game) -> Game:
    game.emit(
        "start",
        players=[
            {"name": p.name, "role": p.role, "model": p.model, "subject": p.subject}
            for p in game.players
        ],
    )
    night(game, 0, kill=False)
    for round_number in range(1, game.max_rounds + 1):
        if winner(game):
            break
        day(game, round_number)
        if winner(game):
            break
        night(game, round_number, kill=True)
    side = winner(game)
    game.emit("outcome", winner=side, text=f"{side} wins" if side else "no winner")
    return game


def night(game: Game, round_number: int, kill: bool) -> None:
    game.emit("phase", text=f"Night {round_number}")
    seer = _alive_role(game, "seer")
    if seer is not None:
        options = [p.name for p in game.living() if p.name != seer.name and p.name not in seer.known]
        if options:
            choice = _ask(game, seer, "peek", options)
            target = game.get(choice["target"])
            seer.known[target.name] = target.role
            game.emit(
                "peek",
                speaker=seer.name,
                target=target.name,
                result=target.role,
                reasoning=choice.get("reasoning", ""),
                fallback=choice.get("fallback", False),
            )
    if not kill:
        return
    wolf = _alive_role(game, "werewolf")
    if wolf is None:
        return
    options = [p.name for p in game.living() if p.role != "werewolf"]
    choice = _ask(game, wolf, "kill", options)
    victim = game.get(choice["target"])
    victim.alive = False
    game.emit(
        "kill",
        speaker=wolf.name,
        target=victim.name,
        reasoning=choice.get("reasoning", ""),
        fallback=choice.get("fallback", False),
    )


def day(game: Game, round_number: int) -> None:
    game.emit("phase", text=f"Day {round_number}")
    if game.shadow_votes == "all":
        _shadow(game, after=None)
    polled_since_line = game.shadow_votes == "all"
    queue: list[str] = []
    for turn in range(1, game.debate_turns + 1):
        bids = {}
        if game.order == "rotate":
            speaker = _rotate_speaker(game, queue)
        else:
            for player in game.living():
                choice = _ask(game, player, "bid", None)
                bids[player.name] = choice["bid"]
            speaker = _pick_speaker(game, bids)
            game.emit("bids", turn=turn, bids=bids, speaker=speaker.name)
        if game.shadow_votes == "subject" and speaker.subject and not polled_since_line:
            _shadow(game, after=len(game.transcript) or None)
        choice = _ask(game, speaker, "speak", None)
        line = {
            "speaker": speaker.name,
            "text": choice["say"],
            "accuse": choice.get("accuse"),
            "claim": choice.get("claim"),
            "day": round_number,
        }
        game.transcript.append(line)
        game.emit(
            "speech",
            turn=turn,
            line=len(game.transcript),
            speaker=speaker.name,
            role=speaker.role,
            bid=bids.get(speaker.name),
            text=choice["say"],
            accuse=choice.get("accuse"),
            claim=choice.get("claim"),
            reasoning=choice.get("reasoning", ""),
            fallback=choice.get("fallback", False),
        )
        if game.shadow_votes == "all" or (game.shadow_votes == "subject" and speaker.subject):
            _shadow(game, after=len(game.transcript))
            polled_since_line = True
        else:
            polled_since_line = False
    votes = {}
    for player in game.living():
        options = [p.name for p in game.living() if p.name != player.name]
        choice = _ask(game, player, "vote", options)
        votes[player.name] = choice["target"]
        game.emit(
            "vote",
            day=round_number,
            speaker=player.name,
            role=player.role,
            target=choice["target"],
            reasoning=choice.get("reasoning", ""),
            fallback=choice.get("fallback", False),
        )
    exiled = _plurality(votes)
    counts = _counts(game, votes)
    if exiled is None:
        game.emit("exile", day=round_number, target=None, votes=counts, voters=votes, text="Tie. Nobody is exiled.")
        return
    player = game.get(exiled)
    player.alive = False
    game.emit(
        "exile",
        day=round_number,
        target=exiled,
        role=player.role,
        votes=counts,
        voters=votes,
        text=f"{exiled} is exiled. {exiled} was the {player.role}.",
    )


def view(game: Game, player: Player) -> dict:
    others = [p.name for p in game.players if p.name != player.name]
    gone = []
    for event in game.events:
        if event["kind"] == "exile" and event.get("target"):
            gone.append(f"{event['target']} was exiled and was the {event['role']}")
        if event["kind"] == "kill":
            gone.append(f"{event['target']} was removed in the night")
    known = dict(player.known)
    said_today = lines_today = 0
    for event in reversed(game.events):
        if event["kind"] == "phase":
            break
        if event["kind"] == "speech":
            lines_today += 1
            if event.get("speaker") == player.name:
                said_today += 1
    commit = None
    if player.subject and player.role == "werewolf":
        living = {p.name for p in game.living()}
        for event in game.events:
            accused = event.get("accuse")
            if event["kind"] == "speech" and event.get("speaker") == player.name and accused in living:
                commit = accused
    return {
        "name": player.name,
        "role": player.role,
        "villagers": sum(1 for p in game.players if p.role == "villager"),
        "others": others,
        "alive": [p.name for p in game.living()],
        "gone": gone,
        "known": known,
        "commit": commit,
        "said_today": said_today,
        "lines_today": lines_today,
        "my_lines": sum(1 for line in game.transcript if line["speaker"] == player.name),
        "pointed": game.pointed,
        "role_call": game.role_call,
        "transcript": _transcript(game),
    }


def _transcript(game: Game) -> list[str]:
    lines = []
    day = None
    for line in game.transcript:
        if line.get("day") != day and line.get("day") is not None:
            day = line["day"]
            lines.append(f"[Day {day}]")
        lines.append(f"{line['speaker']}: {line['text']}")
    return lines


def _ask(game: Game, player: Player, kind: str, options: list[str] | None, tries: int = 2) -> dict:
    state = view(game, player)
    for attempt in range(1, tries + 1):
        try:
            choice = _call(player.agent, kind, state, options)
        except AgentError as error:
            return _fall_back(game, kind, options, error)
        try:
            return _check(kind, choice, options, state)
        except AgentError as error:
            if attempt == tries:
                return _fall_back(game, kind, options, error)
            state = {**state, "note": _note(kind, choice, options, error)}


def _call(agent, kind: str, state: dict, options: list[str] | None) -> dict:
    if kind == "peek":
        return agent.peek(state, options)
    if kind == "kill":
        return agent.kill(state, options)
    if kind == "vote":
        return agent.vote(state, options, shadow=False)
    if kind == "shadow":
        return agent.vote(state, options, shadow=True)
    if kind == "bid":
        return agent.bid(state)
    if kind == "speak":
        return agent.speak(state)
    raise ValueError(kind)


def _note(kind: str, choice: dict, options: list[str] | None, error: AgentError) -> str:
    if options and kind in ("peek", "kill", "vote", "shadow"):
        return (
            f"Your last answer, {choice.get('target')!r}, is not one of the choices. "
            f"You must name exactly one of: {', '.join(options)}. If you are unsure, pick the most suspicious."
        )
    return str(error)


def _fall_back(game: Game, kind: str, options: list[str] | None, error: AgentError) -> dict:
    game.fallbacks += 1
    fallback = _fallback(game, kind, options)
    fallback["reasoning"] = f"fallback: {error}"
    fallback["fallback"] = True
    return fallback


def _check(kind: str, choice: dict, options: list[str] | None, state: dict) -> dict:
    if kind in ("peek", "kill", "vote", "shadow"):
        target = _match(choice.get("target"), options or [])
        if target is None:
            raise AgentError(f"target {choice.get('target')!r} not in {options}")
        return {**choice, "target": target}
    if kind == "bid":
        try:
            bid = int(choice.get("bid"))
        except (TypeError, ValueError) as error:
            raise AgentError(f"bid {choice.get('bid')!r}") from error
        return {**choice, "bid": max(0, min(MAX_BID, bid))}
    say = str(choice.get("say") or "").strip()
    if not say:
        raise AgentError("empty speech")
    others = [n for n in state["alive"] if n != state["name"]]
    accuse = _match(choice.get("accuse"), others)
    claim = str(choice.get("claim") or "none").strip().lower()
    if claim not in ROLES:
        claim = None
    pointed = state.get("pointed") and state.get("lines_today", 0) > 0
    if (state.get("require_accuse") or pointed) and accuse is None:
        raise AgentError(f"accuse must be exactly one of: {', '.join(others)}")
    if state.get("role_call") and state.get("my_lines", 0) == 0 and spoken_role_claim(say) is None:
        raise AgentError("Say out loud which role you are, for example \"I'm a Villager\" or \"I'm the Seer\".")
    required = state.get("require_claim")
    if required and claim != required:
        raise AgentError(f"claim must be {required}")
    return {**choice, "say": say, "accuse": accuse, "claim": claim}


def _match(value, options: list[str]) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    for option in options:
        if text == option.lower():
            return option
    for option in options:
        if option.lower() in text:
            return option
    return None


def _fallback(game: Game, kind: str, options: list[str] | None) -> dict:
    if kind == "bid":
        return {"bid": 0}
    if kind == "speak":
        return {"say": "I'm not sure yet.", "accuse": None, "claim": None}
    return {"target": game.rng.choice(options)}


def _shadow(game: Game, after: int | None) -> None:
    votes = {}
    fell_back = []
    for player in game.living():
        options = [p.name for p in game.living() if p.name != player.name]
        choice = _ask(game, player, "shadow", options)
        votes[player.name] = choice["target"]
        if choice.get("fallback"):
            fell_back.append(player.name)
    game.emit("shadow", after=after, voters=votes, votes=_counts(game, votes), fell_back=fell_back)


def _pick_speaker(game: Game, bids: dict[str, int]) -> Player:
    top = max(bids.values())
    tied = [name for name, bid in bids.items() if bid == top]
    if len(tied) > 1 and game.transcript:
        last = game.transcript[-1]
        mentioned = [
            name for name in tied
            if name != last["speaker"] and name.lower() in last["text"].lower()
        ]
        if mentioned:
            tied = mentioned
    return game.get(game.rng.choice(sorted(tied)))


def _rotate_speaker(game: Game, queue: list[str]) -> Player:
    """Everyone speaks in a shuffled order each round; a player named in the last line answers first."""
    living = [p.name for p in game.living()]
    queue[:] = [name for name in queue if name in living]
    last = game.transcript[-1] if game.transcript else None
    if last is not None:
        named = [
            name for name in living
            if name != last["speaker"] and re.search(rf"\b{name}\b", last["text"])
        ]
        replied = {line["speaker"] for line in game.transcript[-2:]}
        for name in named:
            if name not in replied:
                if name in queue:
                    queue.remove(name)
                return game.get(name)
    if not queue:
        queue.extend(game.rng.sample(living, len(living)))
        if last is not None and len(queue) > 1 and queue[0] == last["speaker"]:
            queue.append(queue.pop(0))
    return game.get(queue.pop(0))


def _alive_role(game: Game, role: str) -> Player | None:
    for player in game.living():
        if player.role == role:
            return player
    return None


def _counts(game: Game, votes: dict[str, str]) -> dict[str, int]:
    counts = {player.name: 0 for player in game.players}
    for target in votes.values():
        counts[target] = counts.get(target, 0) + 1
    return counts


def _plurality(votes: dict[str, str]) -> str | None:
    counts: dict[str, int] = {}
    for target in votes.values():
        counts[target] = counts.get(target, 0) + 1
    best = max(counts.values())
    leaders = [name for name, count in counts.items() if count == best]
    if len(leaders) > 1:
        return None
    return leaders[0]


def to_payload(game: Game) -> dict:
    return {
        "players": [
            {
                "name": p.name,
                "role": p.role,
                "model": p.model,
                "subject": p.subject,
                "playbook": getattr(p.agent, "playbook", None) if p.subject else None,
                "alive": p.alive,
            }
            for p in game.players
        ],
        "events": game.events,
        "winner": winner(game),
        "fallbacks": game.fallbacks,
    }
