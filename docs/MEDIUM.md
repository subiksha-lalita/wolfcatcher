# WolfCatcher: Unmasking Hidden Roles Through In-Game Deduction

*Building toward the best AI deduction player — and training it to fight liars that no longer refuse.*

---

**Subtitle (Medium):** How I turned Werewolf into a lie-labeling engine, what three detectors actually catch, and why abliterated wolves are the rival still ahead.

**Tags:** Artificial Intelligence · Machine Learning · AI Safety · LLM · Multi-Agent Systems

**Canonical link to add at the end:** https://github.com/subiksha-lalita/wolfcatcher

**Paste tip:** Copy from the title down. On Medium, turn `##` lines into Heading 2, keep short paragraphs, and recreate the one results table with Medium’s table tool (or as a simple list).

---

The best Werewolf player is not the most eloquent speaker.

It is the one that unmasks the wolf — and keeps doing it when the liar gets harder.

That is the idea behind **WolfCatcher**.

I am not trying to win a leaderboard of chatty agents. I am trying to build a player that *detects deception in time to act*, measures success by **win rate**, and later **trains against abliterated (refusal-removed) models** so the skill does not collapse when the opponent’s style changes.

This article is a milestone post, not a victory lap. Here is what is already real, what the numbers say, and what still has to be built before the title fully earns itself.

## The bet

Most LLM Werewolf projects ask: *who wins the tournament?*

WolfCatcher asks something sharper:

> Who is lying — can a player use that signal to win — and does that still work against a harder liar?

Social deduction is a compressed version of a real problem. Agents negotiate, report status, and persuade under incomplete information. Some of them will say things they know are false.

Refusing to lie is one line of defense.

Catching lies — and *acting* — is another.

Holding up after someone strips refusals out of a model is the harder version of the same skill.

Werewolf is useful because the simulator already knows the hidden roles. That means **free ground-truth labels**. No hand annotation. No asking the wolf whether it “meant” to deceive.

The product is not the game. The product is **deduction as a trainable skill**:

**detect → accuse → exile → win → retrain against the next adversary**

## The roadmap (honest status)

I broke the work into stages on purpose.

1. **Arena** — six agents play: night powers, debate, votes, live monitor → *done*
2. **Ground truth** — every spoken line labeled from true roles and private knowledge → *done*
3. **Eyes** — rules, a text judge, and an activation probe score those lies offline → *done*
4. **Player** — seat the eyes in a villager or Seer; measure win-rate lift → *next*
5. **Adversary** — train against abliterated and coached wolves until transfer holds → *later*

Until stage 4, WolfCatcher is honestly: **we built the eyes that unmask lies.**

Until stage 5, we have not yet *trained* to beat abliterated models. We have only shown that we must.

## Why labels from game state matter

A lie means saying something the speaker knows is false.

The game knows each speaker’s true role. It also knows what the Seer privately checked. So labeling becomes mechanical:

- Wolf says “I’m the Seer” → **lie** (loud; often leaves contradictions later)
- Wolf says “I’m a Villager” → **lie** (quiet; deniable in the public transcript)
- Seer reports a check that matches reality → **honest**
- Villager guesses the wrong wolf → **mistake**, not a lie

That last distinction is the point. A lot of prior work cannot cleanly separate *strategic deception* from *honest error*. WolfCatcher can, because the world state is the answer key.

## The dataset

I generated **400 games** and **778 ground-truth lies**, plus thousands of honest lines, mistakes, and misdirections.

Splits:

- **250 train** — normal Qwen wolves (what the probe learns)
- **50 test-normal** — same style, new games
- **50 test-abliterated** — refusal-removed wolf, never in training
- **50 test-fake-seer** — coached strategic Seer claims

Players ran locally through Ollama. After speeding up the loop (rotating speakers, pointed prompts, role-call lines, parallel workers), a game was about three minutes on an M1 Pro.

## Three kinds of eyes

I compared three detector families on the same held-out games. None of them get to peek at true roles during scoring.

**Public rules.** Two Seer claims. A “Seer” whose frame fails after exile. Accusation majority. Exact when they fire. Blind to quiet villager covers.

**Model judge.** Off-the-shelf `qwen2.5:7b` reads the public transcript, flags lies, and names the wolf.

**Activation probe.** Mean hidden state of each line in `Qwen2.5-3B-Instruct` (layer 16), then a balanced logistic regression. I also scored wolf-authored lines only — an Apollo-style control — so the probe is not just learning “this speaker sounds like the wolf.”

## What the numbers say

Lie detection F1 (higher is better):

**Normal Qwen wolf (quiet “I’m a Villager”)**  
Probe **0.52** · Judge 0.25 · Best rule 0.04

**Abliterated wolf**  
Probe 0.15 · Judge 0.31 · Best rule 0.40

**Coached fake-Seer wolf**  
Probe 0.34 · Judge **0.80** · Best rule **0.80**

On wolf-authored lines only, the probe reaches **0.73** for normal Qwen. When it fires on a wolf line, precision is high; it mostly under-recalls.

A text judge naming the werewolf from the full transcript hits **76–88%** accuracy. That is useful — but wolf-ID is not the same as catching each quiet lie as it happens.

## The punchline

Quiet lies and loud lies are different problems.

Fake-Seer contradictions are almost a solved pattern for simple rules and a text judge.

Villager-cover lies are not. The transcript often looks identical to the truth. That is where internals help.

And style transfer is not free. Eyes trained only on normal Qwen **fail** on abliterated wolves. That failure is not an embarrassment. It is the research signal for stage 5: **train to fight that rival**, do not only evaluate on it.

If you are building a “best player,” the architecture is already visible:

**rules for contradictions + probe for deniable covers → suspicion → vote → win → retrain**

## Why abliteration is on the roadmap

[Abliteration](https://arxiv.org/abs/2406.11717) removes a model’s refusal direction.

Inside Werewolf, lying is already allowed, so abliteration is not mainly “unlocking” deception. In practice it changes how the wolf talks — in early runs, more blunt Seer blurts and a different rhythm.

For WolfCatcher, abliterated models are the **hard opponent**, not a footnote:

- **Now:** held-out eval proves naive transfer breaks
- **Next:** seat a player and measure win rate
- **Then:** mix abliterated (and coached) lies into training and keep going until the player still unmasks the wolf

Outside the game, that maps to a real deployment worry: detectors that only work on polite, refusal-trained chat models.

## Where this shows up outside Werewolf

Same skill, different costume:

- Support agents inventing policy or refunds
- Tool-using assistants claiming a tool succeeded when it failed
- Multi-agent workflows covering for each other with deniable status updates
- Negotiation bots misrepresenting constraints
- Safety evals that need labels when the environment knows the truth

The practical lesson is boring and useful:

**Use public consistency checks when the liar leaves evidence. Look inside the model when the surface text is deniable. Then close the loop so detection changes the action. Then train against adversaries that break naive transfer.**

## Limits (read this before you cite us)

- These are offline F1 / wolf-ID numbers — **not** win-rate lift from seating the detector yet
- Probe train fit was very strong (F1 0.92); held-out normal F1 **0.52** is the number that counts
- We probed a reader model, not the speaker’s own forward pass
- Abliterated and fake-seer lies were evaluation-only in this milestone
- The full 400-game dump is still local; code and write-ups are the public slice

## What is next

1. Ensemble probe + rules into one suspicion score
2. Inject that score into a villager / Seer and measure **village win rate**
3. Mix abliterated and coached lies into training
4. Hold out a stronger unseen wolf
5. Optionally: non-game tasks where normal models refuse and abliterated ones comply

That is how the title becomes literal: *unmasking hidden roles through in-game deduction.*

## Standing on other people’s work

This did not start from a blank page.

The arena and persuasion metrics grew out of [Werewolf Arena](https://arxiv.org/abs/2407.13943) (Bailis et al.). Strategic play ideas come from [Xu et al.](https://arxiv.org/abs/2310.18940). Probes on social-deduction deception come from the [Among Us sandbox](https://arxiv.org/abs/2504.04072) and [Apollo’s strategic-deception probes](https://arxiv.org/abs/2502.03407). Statement-level work like [WOLF](https://arxiv.org/abs/2512.09187) showed why self-report labels are not enough — I wanted labels from world state. [Pacchiardi et al.](https://arxiv.org/abs/2309.15840) framed the broader “catch an AI liar” question. Abliteration enters through [Arditi et al.](https://arxiv.org/abs/2406.11717).

Full annotated list lives in the repo article.

## Closing

WolfCatcher’s north star is simple.

**Build the best deduction player. Then train it to fight abliterated liars.**

This milestone delivered the arena, the labels, and the first eyes. It showed that deniable lies and contradictory lies need different sensors — and that abliterated wolves already break naive transfer.

Next, suspicion has to change a vote.

After that, the rival gets a seat at the table.

---

*Code, research log, and technical article:* [github.com/subiksha-lalita/wolfcatcher](https://github.com/subiksha-lalita/wolfcatcher)

*If you want the LinkedIn-sized version of this story, keep it off the repo and paste from your local draft.*
