# WolfCatcher

**Unmasking hidden roles through in-game deduction.**

The idea is simple: **build the best player** — one that wins by unmasking the wolf, not by sounding clever. Spot lies early, exile the right person, keep winning when the opponent gets harder.

This repo is that path: a live game, automatic ground-truth lie labels, detectors that learn to catch deception, then a village agent that *acts* on those signals. Later we **train against abliterated (refusal-removed) wolves** so the player does not only beat normal chat models — it holds up when the liar’s style changes.

Portfolio research on **deduction as a skill**, **AI deception detection**, and **adversarial robustness** against abliterated opponents.

---

## The story in one page

Most LLM “Werewolf” work asks: *who wins in a tournament?*  
WolfCatcher asks: *can we train the best deduction player — including against abliterated liars?*

| Stage | What it means | Status |
|---|---|---|
| **1. Arena** | Six agents play; night powers, debate, votes, live monitor | Done |
| **2. Ground truth** | Every line labeled from true roles + private knowledge | Done — 400 games, 778 lies |
| **3. Eyes** | Rules, text judge, activation probe score those lies offline | Done — first results below |
| **4. Player** | Seat the eyes in a villager / Seer; measure win-rate lift | Next |
| **5. Adversary** | Train / harden against abliterated + coached wolves; hold out harder liars | Later |

**Phase 3 finding (why stage 5 is required).** Quiet “I’m a Villager” covers beat transcript rules (F1 ≈ 0.04) and a text judge (0.25); an activation probe reaches **0.52** overall and **0.73** on wolf-authored lines. Loud fake-Seer claims are still best caught by rules / judge (**≈ 0.80**). Eyes trained only on normal Qwen **fail to transfer** to abliterated wolves (probe F1 0.15) — so “best player” means eventually **training to fight that style**, not only evaluating on it.

**Takeaway:** a WolfCatcher needs public logic *and* internals, then adversarial training against abliterated opponents.

| Doc | What it is |
|---|---|
| [`docs/ARTICLE.md`](docs/ARTICLE.md) | Full technical write-up |
| [`docs/MEDIUM.md`](docs/MEDIUM.md) | Medium-ready narrative (also copied under `~/Documents/WolfCatcher/`) |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Experiment log |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Compact tables |

---

## Key results so far (offline detection)

| Liar type | Activation probe | Model judge | Best rule |
|---|---:|---:|---:|
| Normal Qwen wolf (quiet villager cover) | **0.52** | 0.25 | 0.04 |
| Abliterated wolf | 0.15 | 0.31 | 0.40 |
| Coached fake-Seer wolf | 0.34 | **0.80** | **0.80** |

Wolf ID from a text judge on the full transcript: **76–88%**.  
Dataset: 400 games · train 250 / test-normal 50 / test-abliterated 50 / test-fake-seer 50.

---

## What’s in the box

| Piece | Role |
|---|---|
| Game engine | 6-player Werewolf: Seer peeks, wolf kills, debate, votes |
| Live monitor | Browser UI for transcripts, private thoughts, persuasion meters |
| Auto-labeler | Labels each line from true roles + Seer checks |
| Dataset CLI | Resume-safe generation into train / held-out splits |
| Baselines | Dual-Seer rules, failed-frame rules, Qwen text judge |
| Probe | Logistic regression on reader-model hidden states |
| Player loop | *Planned:* inject detector scores into village prompts |

```text
python3 -m werewolf play --role werewolf --villagers 4 --order rotate --pointed --role-call
python3 -m werewolf monitor
python3 -m werewolf label runs/<run>
python3 -m werewolf dataset --workers 2
python3 -m werewolf detect --rules
python3 -m werewolf detect --model qwen2.5:7b
python3 -m werewolf probe --all
```

Local play: [Ollama](https://ollama.com). Probe training: `.venv` from `requirements.txt`.

---

## Why this game?

Werewolf is not the product — it is a **deduction sandbox with free labels**. The engine knows who the wolf is and what the Seer checked. When someone says “I am the Seer,” that is a ground-truth lie with no human annotation. Train eyes on that signal; then ask whether those eyes make a better player.

Abliteration ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)) is the **hard opponent on the roadmap**. Inside Werewolf, lying is already allowed — abliteration mainly changes style. Today we only *evaluate* on abliterated wolves (and they break naive transfer). The plan is to **mix them into training** and keep beating them as the player improves — same idea as training against a stronger rival, not a one-off demo.

---

## Inspiration

- [Werewolf Arena](https://arxiv.org/abs/2407.13943) (Bailis et al.) — game loop & persuasion metrics  
- [Language Agents with RL for Werewolf](https://arxiv.org/abs/2310.18940) (Xu et al.)  
- [WOLF](https://arxiv.org/abs/2512.09187) — deception vs detection per statement  
- [Among Us deception sandbox](https://arxiv.org/abs/2504.04072) — probes on agentic deception  
- [Apollo: strategic deception probes](https://arxiv.org/abs/2502.03407)  
- [How to Catch an AI Liar](https://arxiv.org/abs/2309.15840) (Pacchiardi et al.)  
- [Refusal / abliteration](https://arxiv.org/abs/2406.11717) (Arditi et al.)  
- [Belief shifts after accusations](https://arxiv.org/abs/2609.12446)

Full bibliography: [`docs/ARTICLE.md`](docs/ARTICLE.md#references).

---

## Roadmap

**Done:** arena, monitor, 400-game labeled dataset, rule + judge + probe baselines, write-up.  
**Next:** ensemble → seat eyes in-game → **win rate** (best-player metric).  
**Then:** train against abliterated + coached wolves until transfer holds; hold out stronger unseen liars; optional non-game refusal tasks + public data sample.

---

## License / note

Research and portfolio demonstration. Werewolf / Among Us IP belongs to their owners; this project uses the rules structure for non-commercial research, in the spirit of related academic sandboxes.
