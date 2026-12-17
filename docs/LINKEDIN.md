# LinkedIn post (draft)

Copy, tweak the first line if you want a softer hook, then paste.

---

Can we catch an AI when it lies — even when the lie looks ordinary?

I spent the last stretch building **werewolf-bench**: a Werewolf simulator that auto-labels every spoken line as a lie, misdirection, honest mistake, or truth — from game state, not from human annotation.

**400 games. 778 ground-truth lies.** Then three detectors on the same held-out splits:

• Public game-logic rules  
• An off-the-shelf model judge  
• A linear activation probe on Qwen2.5-3B

**What we found**

Quiet “I’m a Villager” covers from a normal Qwen wolf are nearly invisible to transcript rules (F1 ≈ 0.04) and weak for a text judge (0.25). The probe reaches **F1 0.52** overall and **0.73** on wolf-authored lines.

Loud fake-Seer claims are a different story — simple rules and the text judge both hit **~0.80**. Abliterated wolves (refusal removed) don’t transfer well; style shifts more than “smarter” lying.

**Takeaway:** different lies need different detectors. Internals help when the text is deniable. Public logic still wins when the liar leaves a contradiction in plain sight.

Inspired by Werewolf Arena, Among Us deception sandboxes, Apollo’s strategic-deception probes, Pacchiardi et al. on catching AI liars, and Arditi et al. on refusal / abliteration.

Write-up, results, and code on GitHub:  
https://github.com/subiksha-lalita/werewolf-bench

#AISafety #LLM #MachineLearning #DeceptionDetection #PortfolioProject #Werewolf

---

## Shorter variant (if you prefer ~half length)

Can we catch an AI when it lies — especially when the lie looks ordinary?

I built **werewolf-bench**: 400 auto-labeled Werewolf games (778 ground-truth lies) and compared rules, a text judge, and an activation probe.

Quiet villager-cover lies: probe **F1 0.52** (0.73 on wolf lines) vs rules ≈ 0.04.  
Loud fake-Seer lies: rules / judge still win at **~0.80**.  
Abliterated liars don’t transfer for free.

Different lies need different detectors.

Full article + code: https://github.com/subiksha-lalita/werewolf-bench
