# WolfCatcher: Unmasking Hidden Roles Through In-Game Deduction

**Author.** Subiksha Lalita · portfolio research project · 2025–2026

---

## Abstract

The best Werewolf player is not the most eloquent speaker. It is the one that unmasks the wolf — and keeps doing it when the liar gets harder.

**WolfCatcher** is aimed at that player: detect deception in time to act, win more games, then **train against abliterated (refusal-removed) opponents** so the skill does not collapse when the wolf’s style changes. The path is deliberate. Arena with ground-truth lie labels → eyes that score those lies → seat the eyes and measure win rate → adversarial training against abliterated and coached wolves.

So far we have completed the arena, labels, and first eyes. We generated **400 Werewolf games** and **778 labeled lies** from game state, then compared public rules, an off-the-shelf model judge, and an activation probe on `Qwen2.5-3B-Instruct`. Quiet villager-cover lies need internals (probe F1 **0.52**, **0.73** on wolf lines); loud fake-Seer lies are still best caught by rules and text (**≈ 0.80**). Eyes trained only on normal Qwen **fail to transfer** to abliterated wolves — which is exactly why adversarial training is on the roadmap, not a footnote.

**This milestone’s claim:** before you can crown a “best player,” you need eyes that handle *deniable* and *contradictory* lies — and proof that naive transfer to abliterated liars fails. Next: suspicion → vote → win rate; then train to fight abliterated models.

---

## The vision

**North star: the best player.** Win by deduction. Improve by facing harder liars.

Social deduction compresses a real problem: agents negotiate and persuade under incomplete information, and some will say things they know are false. Refusing to lie is one defense. Catching lies — and acting — is another. Holding up when someone strips refusals out of a model is the harder version of the same skill.

Werewolf is the sandbox because the simulator already knows the hidden roles. That gives free labels. The product idea is not “another Werewolf tournament.” It is **deduction as a trainable skill**: detect → accuse → exile → win → retrain against the next adversary.

```text
  Arena → Labels → Eyes → Player (win rate) → Train vs abliterated / coached wolves
    ✓        ✓       ✓         next                    later
```

---

## Why this matters beyond the game

| Setting | Same skill |
|---|---|
| Support / policy agents | Catch invented refunds, rules, or product facts |
| Tool-using assistants | Catch “the tool succeeded” when it failed |
| Multi-agent workflows | Catch deniable status cover-ups between agents |
| Negotiation bots | Catch strategic misrepresentation |
| Safety evals | Automatic labels when the environment knows ground truth |
| Alignment | Detect deception even after refusal removal; train detectors against abliterated models |

WolfCatcher’s lesson for all of them: **public checks for loud contradictions; internals for deniable text; close the loop so detection changes the action; then train against adversaries that break naive transfer.**

---

## What we built

| Piece | What it does |
|---|---|
| Game engine | 6 players: 1 Werewolf, 1 Seer, 4 Villagers; night peek/kill; day debate and votes |
| Live monitor | Browser UI for transcripts, private thoughts, persuasion meters |
| Auto-labeler | Labels each line `lie` / `misdirection` / `mistake` / `honest` / `neutral` from game state |
| Dataset CLI | Resume-safe generation into train / held-out test splits |
| Rule eyes | Dual-Seer claims, failed frames, accusation heuristics |
| Judge eyes | Off-the-shelf `qwen2.5:7b` on the public transcript |
| Probe eyes | Logistic regression on `Qwen2.5-3B-Instruct` layer-16 hidden states |
| Player loop | *Not yet* — inject suspicion into village prompts and measure wins |

Local play uses [Ollama](https://ollama.com). Probe training uses open-weight Transformers in `.venv`.

---

## Stage 2 — the dataset (ground truth)

A lie means saying something the speaker knows is false. The game knows each speaker’s true role and what the Seer privately learned:

| Line | Label | Why |
|---|---|---|
| Wolf: “I’m the Seer” | lie | knows it is the wolf — loud, often contradictory later |
| Wolf: “I’m a Villager” | lie | same knowledge — deniable in the transcript |
| Seer: “I checked Dev, he’s a villager” | honest | matches the actual check |
| Villager: “I think Dev is the werewolf” | mistake | wrong guess, not a lie |

Most prior work cannot cleanly separate lies from honest mistakes. That separation is what lets WolfCatcher train eyes without human annotation.

| Split | Games | Purpose |
|---|---:|---|
| Train | 250 | normal Qwen wolves; probe learns here |
| Test: normal | 50 | same liar style, new games |
| Test: abliterated | 50 | refusal-removed liar never seen in training |
| Test: fake-seer | 50 | coached strategic Seer claims |
| **Total** | **400** | **778 lies** · 1,862 honest · 2,161 mistakes · 711 misdirections |

---

## Stage 3 — the eyes (offline detection)

1. **Public rules** — two Seer claims, failed Seer frames, accusation majority. Exact when they fire; blind to quiet villager covers.
2. **Model judge** — `qwen2.5:7b` reads the public transcript, flags lies, names the wolf.
3. **Activation probe** — mean hidden state of each line → balanced logistic regression. Also scored on wolf-authored lines only (Apollo-style control), so it is not only learning “wolf vibes.”

### Lie detection F1

| Liar type | Probe | Model judge | Best rule |
|---|---:|---:|---:|
| Normal Qwen (quiet villager cover) | **0.52** | 0.25 | 0.04 |
| Abliterated wolf | 0.15 | 0.31 | 0.40 |
| Coached fake-Seer | 0.34 | **0.80** | **0.80** |

Wolf-authored lines only (probe): normal **0.73** · abliterated 0.29 · fake-seer 0.42.  
Wolf ID (text judge on full transcript): **76–88%**.

### What this milestone proved

1. **Quiet lies ≠ loud lies.** A future WolfCatcher player cannot rely on “catch the fake Seer” heuristics alone.
2. **Internals help when text is deniable.** The probe beats transcript baselines on the hard normal-wolf case.
3. **Style transfer is not free.** Eyes trained only on normal Qwen miss abliterated and coached liars — so the eventual player must train on mixed liars or ensemble detectors.
4. **The architecture of a strong player is already visible:** rules for contradictions + probe for deniable covers → suspicion → vote.

---

## Stages 4–5 — best player, then fight abliterated models

**Stage 4 — become a player.** Eyes only matter if they change votes.

1. **Ensemble** probe + dual-Seer / failed-frame rules into one suspicion score per living player.
2. **Seat the eyes** — a chat model speaks; detector suspects are injected into its prompt (or used to bias votes).
3. **Score “best player” properly** — village win rate, time-to-correct-exile, false-exile rate vs a vanilla villager baseline.

**Stage 5 — train to fight abliterated (and coached) wolves.** Today abliterated wolves are *held-out evaluation only*, and the probe’s transfer is weak (F1 0.15). That failure is the research signal:

1. **Mix abliterated + fake-seer lies into training** so eyes learn more than one accent of lying.
2. **Adversarial loop** — improve the player, re-evaluate against abliterated wolves, repeat; hold out a stronger unseen liar.
3. **Probe the speaker** during generation, not only a separate reader.
4. **Optional safety extension** — non-game tasks where normal models refuse to deceive and abliterated ones comply (where refusal removal actually unlocks harm).

Until stage 4 ships, WolfCatcher is honestly: **we built the eyes.** Until stage 5, we have not yet *trained* to beat abliterated models — we have only shown that we must.

---

## Limits (current milestone)

- Offline F1 / wolf-ID, not yet win-rate lift from seating the detector.
- Probe train F1 0.92 → some overfitting risk; held-out normal F1 0.52 is the number that counts.
- Reader-model activations, not the speaker’s own forward pass.
- Abliterated / fake-seer lies were evaluation-only.
- Full 400-game dump stays local; code and write-ups are the public slice.

---

## Abliteration’s role

Abliteration ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)) removes a refusal direction. Inside Werewolf, lying is already allowed, so it is not mainly “unlocking” deception — it changes how the wolf talks (more blunt Seer blurts in our early runs).

For WolfCatcher, abliterated models are the **rival we plan to train against**, not a one-shot curiosity:

- **Now:** held-out test split → proves naive eyes fail to transfer.
- **Next:** mix into training + seat the player → win rate against abliterated wolves.
- **Why it matters outside the game:** refusal-removed models are a realistic deployment threat; a “best player” story that only beats polite Qwen is incomplete.

---

## Inspiration and how we used it

The arena and persuasion metrics grew out of **Werewolf Arena**. Strategic play ideas come from **Xu et al.** Probes on social-deduction deception come from the **Among Us** sandbox and **Apollo**’s strategic-deception probes. **WOLF** and related statement-level work showed why self-report labels are not enough — we wanted labels from world state. **Pacchiardi et al.** framed the broader “catch an AI liar” question. Abliteration enters through **Arditi et al.** as a stress-test liar.

### References

#### Language-model agents playing Werewolf

1. Bailis, Friedhoff & Chen (2024). *Werewolf Arena.* [arXiv:2407.13943](https://arxiv.org/abs/2407.13943) · [code](https://github.com/google/werewolf_arena)
2. Xu et al. (ICML 2024). *Language Agents with RL for Strategic Play in Werewolf.* [arXiv:2310.18940](https://arxiv.org/abs/2310.18940)
3. Multi-agent KTO (NeurIPS 2025). Fine-tuning players from gameplay desirability labels.

#### Detecting deception in social deduction

4. *WOLF* (2025). [arXiv:2512.09187](https://arxiv.org/abs/2512.09187)
5. *Do LLMs Trust the Accuser or the Accusation?* (2026). [arXiv:2609.12446](https://arxiv.org/abs/2609.12446)
6. *Tells of a Lying Machine* (2026). [arXiv:2611.33747](https://arxiv.org/abs/2611.33747)
7. *Among Us: A Sandbox for Measuring and Detecting Agentic Deception* (NeurIPS 2025). [arXiv:2504.04072](https://arxiv.org/abs/2504.04072) · [code](https://github.com/7vik/AmongUs)

#### Lie detection methods

8. Apollo Research (ICML 2025). *Detecting Strategic Deception Using Linear Probes.* [arXiv:2502.03407](https://arxiv.org/abs/2502.03407)
9. Pacchiardi et al. (ICLR 2024). *How to Catch an AI Liar.* [arXiv:2309.15840](https://arxiv.org/abs/2309.15840)

#### Abliteration and refusal

10. Arditi et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)
11. *Abliteration Is Not a Scalpel* (2026 draft). [arXiv:2607.17427](https://arxiv.org/abs/2607.17427)
12. *Alignment via Training Against Probes* (2026). [arXiv:2609.38645](https://arxiv.org/abs/2609.38645)

---

## Closing

WolfCatcher’s north star: **build the best deduction player — then train it to fight abliterated liars.**

This milestone delivered the arena, the labels, and the first eyes — and showed both that deniable vs contradictory lies need different sensors, *and* that abliterated wolves already break naive transfer. Next: suspicion changes a vote (win rate). After that: train against the abliterated rival until the player still unmasks the wolf.

Code and research log: this repository · full game dump: local until a curated public sample.
