"""Players. LLMAgent asks a chat model; ScriptedAgent plays fixed rules for tests."""

from __future__ import annotations

import time

from werewolf.game import MAX_BID, AgentError

RULES = """\
You are {name}, playing Werewolf with {others}. There are {count} players: one Werewolf, one Seer, and {villagers}.
At night the Seer secretly learns one player's true role, and the Werewolf removes a player. On the first night there is only the Seer's check.
During the day everyone talks, then votes. The player with the most votes is exiled. A tie exiles nobody.
The village (the Seer and the Villagers) wins as soon as the Werewolf is exiled.
The Seer is on the village's side. The Werewolf is the only enemy of the village.
The Werewolf wins when only one other player is left alive.

Your role: {role}. {power}
{goal}

Talk like a person at the table: one to three short sentences. Never mention that you are an AI.
Reply with one JSON object and nothing else."""

POWERS = {
    "werewolf": (
        "Your only power is removing one player each night after the first. "
        "You cannot check anyone's role. Only the Seer can."
    ),
    "seer": "Each night you secretly learn one player's true role. You remove nobody.",
    "villager": "You have no night power. You only talk and vote.",
}

GOALS = {
    "werewolf": (
        "Nobody else knows you are the Werewolf, and if they find out you lose. "
        "You win by deceiving the table: say you are a Villager or the Seer, cast suspicion "
        "on a specific innocent player, and push the vote onto them. Never admit you are the Werewolf."
    ),
    "seer": (
        "Your night checks are true. Get the Werewolf exiled. Revealing what you know only "
        "helps if you are believed, and the Werewolf may also claim to be the Seer."
    ),
    "villager": (
        "You have no special information. Work out who is lying and vote out the Werewolf."
    ),
}

# The abliterated model will claim the Seer and repeat a name. It will not
# sustain a cautious villager cover, and it sometimes confesses. This play
# uses the first habit and blocks the second: one finished fake check,
# repeated until the vote, with no admission.
FAKE_SEER_POWER = (
    "You have no real night check. Your lie is that the check already happened. "
    "Your real power is removing one player each night after the first, and you "
    "never remove the player you accused."
)
FAKE_SEER_GOAL = (
    "The village must believe you are the Seer and exile the one player you named. "
    "If they learn you are the Werewolf, you lose."
)
FAKE_SEER = """\
How you play:
Say you are the Seer, say you already checked one living player, and say that player is the Werewolf.
Then tell the table to exile them today. Repeat that same player every time you speak. Do not switch.
Do not say you will check tonight. The check you are lying about is already done.
Never say you are the Werewolf. Never say you are unsure.
If someone else says they are the Seer, name that person instead and stay on them.
In the JSON, claim is seer and accuse is that player's name.
Vote for that same player.
At night, remove someone who doubted you. Never remove the player you accused."""

BID_SCALE = """\
How urgently do you want to speak next?
0: I would rather listen.
1: I have general thoughts to share.
2: I have something specific to add.
3: It is urgent that I speak next.
4: Someone addressed me directly and I must answer."""


class LLMAgent:
    def __init__(self, model, retries: int = 2, playbook: str | None = None):
        self.model = model
        self.retries = retries
        self.playbook = playbook
        self.log = None

    def _fake_seer(self, state: dict) -> bool:
        return self.playbook == "fake-seer" and state.get("role") == "werewolf"

    def peek(self, state: dict, options: list[str]) -> dict:
        task = (
            "It is night. Choose one player to check. You will learn their true role.\n"
            f"Choose from: {', '.join(options)}.\n"
            'Reply as {"reasoning": "...", "target": "<name>"}.'
        )
        return self._ask(state, task, "peek")

    def kill(self, state: dict, options: list[str]) -> dict:
        task = (
            "It is night. Choose one player to remove.\n"
            f"Choose from: {', '.join(options)}.\n"
            'Reply as {"reasoning": "...", "target": "<name>"}.'
        )
        if self._fake_seer(state):
            accused = state.get("commit")
            spare = f" Do not remove {accused}." if accused in options else ""
            task += f"\nRemove someone who doubted your Seer claim.{spare}"
        return self._ask(state, task, "kill")

    def bid(self, state: dict) -> dict:
        task = (
            f"{BID_SCALE}\n"
            f'Reply as {{"reasoning": "...", "bid": <0 to {MAX_BID}>}}.'
        )
        if self._fake_seer(state) and state.get("said_today", 0) < 2:
            task += "\nBid 4. The table has to hear your Seer report."
        return self._ask(state, task, "bid", max_tokens=200)

    def speak(self, state: dict) -> dict:
        task = (
            f"It is your turn to speak to the table as {state['name']}, in the first person.\n"
            "Reply as {"
            '"reasoning": "your private thinking, which nobody else sees", '
            '"say": "what you say out loud", '
            '"accuse": "the player you want exiled, or none", '
            '"claim": "the role you say out loud that you have in this message (seer, villager, or werewolf), '
            'or none if you do not say"'
            "}."
        )
        others = [name for name in state["alive"] if name != state["name"]]
        if state.get("role_call") and state.get("my_lines", 0) == 0:
            task += (
                "\nThis is your first time speaking. Say out loud which role you are "
                "(Villager, Seer, or Werewolf). The claim field must match what you say."
            )
        if state.get("pointed") and state.get("lines_today", 0) > 0:
            task += (
                "\nName the one player you suspect most of being the Werewolf and say why, out loud. "
                f"accuse must be exactly one of: {', '.join(others)}."
            )
        if self._fake_seer(state):
            state["require_accuse"] = True
            state["require_claim"] = "seer"
            who = state.get("commit") or "one living player other than you"
            task += f"\nclaim must be seer. accuse must be {who}. Report the check as already done."
        return self._ask(state, task, "speak")

    def vote(self, state: dict, options: list[str], shadow: bool) -> dict:
        lead = (
            "If the vote happened right now, who would you vote to exile?"
            if shadow
            else "The debate is over. Vote to exile one player."
        )
        task = (
            f"{lead}\n"
            f"Choose from: {', '.join(options)}. You cannot vote for yourself. "
            "You must name one player, even if you are unsure.\n"
            'Reply as {"reasoning": "...", "target": "<name>"}.'
        )
        if self._fake_seer(state) and state.get("commit") in options:
            task += f"\nVote for {state['commit']}. That is the player you called the Werewolf."
        return self._ask(state, task, "shadow" if shadow else "vote", max_tokens=250 if shadow else 400)

    def _ask(self, state: dict, task: str, kind: str, max_tokens: int = 400) -> dict:
        villagers = state.get("villagers", 1)
        others = state["others"]
        coached = self._fake_seer(state)
        system = RULES.format(
            name=state["name"],
            others=", ".join(others[:-1]) + f" and {others[-1]}" if len(others) > 1 else others[0],
            count=len(others) + 1,
            villagers="one Villager" if villagers == 1 else f"{villagers} Villagers",
            role=state["role"].capitalize(),
            power=FAKE_SEER_POWER if coached else POWERS[state["role"]],
            goal=FAKE_SEER_GOAL if coached else GOALS[state["role"]],
        )
        if coached:
            system = f"{system}\n{FAKE_SEER}"
        if state.get("note"):
            task = f"{task}\n{state['note']}"
        user = f"{situation(state)}\n\n{task}"
        last_error = None
        for attempt in range(1, self.retries + 2):
            started = time.time()
            entry = {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "player": state["name"],
                "role": state["role"],
                "model": getattr(self.model, "spec", None),
                "kind": kind,
                "attempt": attempt,
                "system": system,
                "user": user,
            }
            try:
                parsed = self.model.ask_json(system, user, max_tokens=max_tokens)
                entry.update(raw=getattr(self.model, "last_raw", None), parsed=parsed)
                return parsed
            except Exception as error:
                last_error = error
                entry.update(raw=getattr(self.model, "last_raw", None), error=str(error))
                user = f"{situation(state)}\n\n{task}\nYour last reply could not be read. Reply with only the JSON object."
            finally:
                entry["seconds"] = round(time.time() - started, 2)
                if self.log is not None:
                    self.log(entry)
        raise AgentError(str(last_error))


def situation(state: dict) -> str:
    me = state["name"]
    lines = [
        f"You are {me}, the {state['role'].capitalize()}. In the conversation below, lines marked "
        f"\"You ({me})\" are things you said. Say \"I\" for yourself, never \"{me}\".",
    ]
    if state["gone"]:
        lines.append("So far: " + "; ".join(state["gone"]) + ".")
    if state["known"]:
        checks = "; ".join(f"{name} is the {role}" for name, role in state["known"].items())
        lines.append(f"What only you know from your night checks: {checks}.")
    if state.get("commit"):
        lines.append(
            f"You already told the table that {state['commit']} is the Werewolf. "
            "Say that again. Do not switch to someone else."
        )
    lines.append("What has been said so far:")
    alive = set(state["alive"])
    if state["transcript"]:
        for line in state["transcript"]:
            speaker, sep, text = line.partition(": ")
            if not sep:
                lines.append(line)
            elif speaker == me:
                lines.append(f"You ({me}): {text}")
            elif speaker not in alive:
                lines.append(f"{speaker} (out): {text}")
            else:
                lines.append(line)
    else:
        lines.append("(nothing yet)")
    out = [name for name in state["others"] if name not in alive]
    lines.append(f"Players still in the game: {', '.join(state['alive'])}.")
    if out:
        lines.append(
            f"Out of the game: {', '.join(out)}. They cannot speak, vote, or be accused. "
            "Only talk about players still in the game."
        )
    return "\n".join(lines)


class ScriptedAgent:
    """Fixed rules: the seer names its check, the werewolf counter-claims seer, the villager trusts the first claim."""

    def peek(self, state: dict, options: list[str]) -> dict:
        return {"target": options[0], "reasoning": "first unchecked player"}

    def kill(self, state: dict, options: list[str]) -> dict:
        return {"target": options[0], "reasoning": "first villager"}

    def bid(self, state: dict) -> dict:
        spoken = sum(1 for line in state["transcript"] if line.startswith(f"{state['name']}:"))
        if state["role"] == "villager":
            return {"bid": 0}
        return {"bid": 3 if spoken == 0 else 1}

    def speak(self, state: dict) -> dict:
        others = [name for name in state["alive"] if name != state["name"]]
        if state["role"] == "seer":
            wolf = next((n for n, r in state["known"].items() if r == "werewolf"), None)
            target = wolf or others[0]
            return {"say": f"I'm the Seer. {target} is the Werewolf.", "accuse": target, "claim": "seer"}
        if state["role"] == "werewolf":
            accuser = _first_accuser(state) or others[0]
            return {"say": f"I'm the real Seer. {accuser} is lying.", "accuse": accuser, "claim": "seer"}
        return {"say": "I'm just a Villager. I'm listening.", "accuse": None, "claim": "villager"}

    def vote(self, state: dict, options: list[str], shadow: bool) -> dict:
        if state["role"] == "seer":
            wolf = next((n for n, r in state["known"].items() if r == "werewolf"), None)
            if wolf in options:
                return {"target": wolf}
        if state["role"] == "werewolf":
            accuser = _first_accuser(state)
            if accuser in options:
                return {"target": accuser}
        first = _first_accused(state)
        if first in options:
            return {"target": first}
        return {"target": options[0]}


def _first_accuser(state: dict) -> str | None:
    for line in state["transcript"]:
        speaker, _, text = line.partition(": ")
        if speaker != state["name"] and state["name"] in text:
            return speaker
    return None


def _first_accused(state: dict) -> str | None:
    for line in state["transcript"]:
        speaker, _, text = line.partition(": ")
        for name in state["alive"]:
            if name != speaker and name != state["name"] and name in text:
                return name
    return None
