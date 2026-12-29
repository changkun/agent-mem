# Literature notes

Bibliography: `paper/refs.bib` (45 entries). Each entry was checked against its own page.
Publisher pages of some older works were closed to us. For those we used the DOI record or PubMed.
For `young1974checkpoint`, `daly2006checkpoint`, `cover2005elements` and `vonneumann1956probabilistic` we read
only the record, not the text, so the notes on them are general.
Claim ids (C, R, K, H, P, T, A) are those of `docs/SPEC.md`.

Each note says what the work shows and which claim it bears on. The tag gives the direction of the evidence:

- **[for]** supports the conjecture (C1 to C4).
- **[against]** contradicts the conjecture, or a claim of the spec.
- **[mixed]** supports it only under stated conditions.
- **[theory]** prior theory that a result of ours uses, repeats or extends.
- **[context]** background.

Most 2026 entries are preprints. Their numbers come from the papers and were not reproduced here.

## 1. Closest prior work: formal models of memory, compaction and horizon

Read this section before claiming that a result is new.

- `tirmazi2026compaction` **[theory]** Models one compaction as a game and proves that the minimum summary budget equals a one-way communication complexity. K1 is a simple special case. It treats a single compaction, so it does not give R1, R2 or R5.
- `colaco2026keep` **[theory, mixed]** Gives a Fano lower bound on error from the summary budget, the same type of bound as K1'. It predicts that error grows faster than linearly under repeated irreversible summaries and stays flat when the original can be retrieved. The flat part agrees with R4 and T2. The faster-than-linear part disagrees with R1, where the loss 1 - r^k is concave in k.
- `zou2026decision` **[theory]** Defines memory distortion by the loss in decision quality, and gives an exact condition for what can be forgotten safely. K1 and K1' count recovered facts, so they are stricter than a task needs. A4 is the case where the compactor cannot use this freedom.
- `guo2026filtering` **[theory, for]** Theorem 33 is the converse K1' (rate per key at least log2 n - h(delta) - delta log2(n-1)). It also shows that a store with bounded capacity forgets on a time scale set by capacity and insertion rate, and forgets nothing when its capacity exceeds the state size. This is a finite memory horizon that depends on the harness, close to BIDX and C4.
- `zhao2026harnessing` **[theory]** A cost model of an agent as a machine with a bounded context and external memory. It derives a square-root optimum of Young-Daly type for the interval between verifications, and a logarithmic number of checks for reliability. This overlaps P1 (for verification, not compaction) and H7.
- `chaves2026window` **[theory, for]** Models the token cost per productive step as a function of the compaction threshold and finds an interior optimum near 220k tokens for one user's data. Our check: the model has the closed form T* = S + D(P + sqrt(2C/D)), with C a constant of the model, so it is already a square-root law in cost. P1 is the same law in hazard. In the five steps after a compaction, 41.9% of operator messages contain a correction, against 17.7% at baseline. This is consistent with a loss ell > 0, and it leads the author to advise a higher threshold than the cost optimum.
- `lam2026governing` **[theory]** Argues, with a proof sketch, that drift grows with the total number of steps under repeated rewriting, but only with the reconciliation interval when memory is checked against an immutable log. This is the difference between the recursive and the rebuild operator C.
- `mason2026paging` **[theory, mixed]** Treats the context as a page cache with eviction, page faults and pinning. Faults are rare in replay (0.0254%), but thrashing appears under extreme pressure. This is the empirical side of P5 and of the condition sigma + I + R >= B.
- `zhao2026hazards` **[theory]** Shows that a horizon curve with a falling hazard can be a mixture of tasks that each have a constant hazard, so data across tasks cannot identify the hazard within a task. Repeated runs of the same task can. This is R5 at the level of runs, and it limits what T1 and any test of C3 can conclude.
- `wang2026dependable` **[theory, for]** Writes survival as a product of per-step terms (H1) and adds a chain with clean, contaminated and failed states and a recovery rate. A small recovery rate raises long-run survival strongly. This overlaps H7 and P3.

We did not find a paper with the following: the success formula S(k) = phi_k + alpha_k q for a summary with a store; the horizon bound K2 for a flat index; a hazard-based optimum for the compaction interval; or machine-checked proofs of these retention and horizon results. This means "not found in about 25 searches", not "does not exist".

## 2. Evidence against the conjecture

These works must be cited wherever C1 to C4 are discussed.

- `salle2026friendly` **[mixed]** On three long benchmarks, the compaction threshold has no measurable effect on the score of the two models with the largest windows. A third model with a smaller window gets worse from about 8 compactions. The task rules do disappear from the summaries: about one third are gone after the first compaction, and the loss grows with more compactions. So C1 holds for facts that exist only in the context, and fails at task level when the state is on disk (R4).
- `belcak2026long` **[against]** Frequent compaction costs little or no accuracy on long tasks, and performance does not collapse even with at most one action per context. This is against C1 and C3 at task level, and it agrees with P2.
- `yu2026memagent` **[against]** A memory of fixed size, overwritten at each segment and trained by reinforcement learning, extends from 8K contexts to 3.5M-token questions with a small loss. So r can be close to 1 when the compactor is trained and the question is known in advance. The second condition breaks A4.
- `meyerson2025million` **[against]** More than one million dependent steps without an error, by splitting the task into minimal steps and voting on each. The number of votes per step grows as log of the number of steps. This is H7 in practice and is against C4 as a fundamental limit. It needs errors that are weakly correlated.
- `ord2026hazard` **[against]** Reports Weibull fits to time-horizon data with shape near 0.6, so the hazard falls as the task goes on. This is against C3. By `zhao2026hazards` the same curve can also come from mixing tasks of different difficulty, so it is not proof of a falling hazard within a run.
- `ord2025halflife` **[against, theory]** A constant hazard per human-minute fits the same data well, which gives the horizon ln(1/tau)/h of H3. It supports C4 and is against C3. The author later revised it (see `ord2026hazard`).

## 3. Evidence for the conjecture

- `zerhoudi2026cliff` **[for]** Recall of safety rules falls to 0.53 after one compaction and 0.10 after five. The mean survival ratio over rounds 2 to 5 is about 0.66, higher than 0.53, which agrees with R5 and T1. When rules are pinned by type, recall stays near 0.96, which is the floor R6 as a harness choice.
- `zahn2026facts` **[for]** One strong compaction removes 60% of stored facts, and constraints fall to 91%, 62% and 46% after one, two and three rounds. A hash-addressed store answers every query, as in K5. The series is not log-convex at the first step (0.91^2 > 0.62), so R5 does not hold when the compression ratio changes between rounds.
- `sinha2026illusion` **[for]** Accuracy per step falls as the number of steps grows, and part of the fall comes from the model seeing its own earlier errors. This is the best direct evidence for C3. R7 does not cover it, because the hazard depends on the error history.
- `laban2026lost` **[for]** Performance is 39% lower on average when the same task is given over several turns, mostly because of lower reliability. Models build on early wrong assumptions and do not recover. This fits absorbing corrupt states and P3, without any compaction.
- `dziri2023faith` **[theory, for]** Gives conditions under which the probability of a correct answer falls exponentially with the number of composed steps. This is H3 for reasoning steps and does not involve memory.
- `kwa2025horizon` **[for]** Defines the 50% time horizon and shows that it is finite for each agent, but doubles about every seven months from one generation of agents to the next. It supports C4 for a fixed agent. Horizon is measured in human time, not in agent steps or compactions.
- `zhang2026ace` **[for]** Repeated full rewriting of a context can collapse: one rewrite cut 18,282 tokens to 122, and accuracy fell below the level without any context. Small structured updates avoid this. So r depends on the operator C, and one bad compaction can dominate the average.

## 4. Harness design

The same model can lie on either side of the conjecture. These works vary the harness.

- `zhang2026harness` **[for T4]** Three models crossed with three harnesses on 100 tasks: the variance due to the harness is 7.8 times the variance due to the model, and rankings of models reverse between harnesses. This supports T4. The authors do not claim that the ratio is universal.
- `saha2026delivery` **[against A1 and A3]** Agents made no voluntary memory operation in 114 turns although the store held useful facts, while facts injected by the harness survived all 138 resumes after compaction. Each summary kept either all ten test facts or none. So lookups may never be triggered, and losses within one compaction are strongly correlated.
- `sen2026grep` **[mixed]** Text search beats vector search in most settings, but the order depends on the harness and changes as unrelated sessions are added. Both lose little accuracy with scale. This gives partial support to K5 and T3: content search is not immune to scale, because real keys are not injective.
- `shao2026scale` **[mixed]** The needed evidence is kept fixed and unrelated sessions are added. One graph memory loses 16 to 20 points, while a hierarchical memory stays stable with stronger agents. So C2 depends on the agent, the interface and the lookup budget, as K3 to K5 state.
- `rajasekaran2025context` **[context]** A provider guide that describes the design choices in H: compaction, clearing old tool results, notes outside the window, file paths loaded when needed, and sub-agents. It motivates the choice of C, E, A and R.
- `packer2023memgpt` **[context]** Introduces a memory hierarchy where the model moves data between the context and external storage by function calls. This is the class IDX/GREP with lookups started by the agent, so it relies on A3.
- `wu2021books` **[context]** Summarises whole books by summarising sections and then the summaries. In a balanced tree a fact passes through a number of summaries that grows with log of the length, not linearly. So this design has a lower age k than a running summary of the same input.

How each design choice changes the claims:

| choice | works | effect on the theory |
|---|---|---|
| Compaction operator C: rewrite, rebuild or edit | `zhang2026ace`, `lam2026governing`, `wu2021books` | sets r and the age k; a rebuild from the log resets k |
| Pinning by type | `zerhoudi2026cliff` | a class with r = 1, so R6 gives a floor |
| Store kept outside the window | `salle2026friendly`, `colaco2026keep` | S(k) falls to a floor (R2) and not to 0 (R3) |
| Who starts the lookup: agent or harness | `saha2026delivery` | q includes the chance that a lookup is started; A3 fails for agent-started lookup |
| Access path: index, tree, embedding, text search | `sen2026grep`, `shao2026scale`, `weller2026limits`, `zahn2026facts` | decides between K2, K3, K4 and K5, so it decides C2 |
| Compaction threshold theta | `chaves2026window`, `belcak2026long`, `salle2026friendly` | position relative to L* (P1, P2) |
| Verification V and retries m | `meyerson2025million`, `wang2026dependable`, `zhao2026harnessing` | can make the hazard summable (H7) |
| Step size | `meyerson2025million`, `sinha2026illusion` | small independent steps reduce d and stop the effect of past errors |

## 5. Context degradation

- `liu2024lost` **[for]** Accuracy depends on the position of the needed text and is lowest in the middle of a long input. It supports a hazard that grows with fill (P1), and shows that phi_k = 1 does not guarantee use of the fact.
- `hsieh2024ruler` **[for]** Almost all of 17 models lose much accuracy as input grows on tasks harder than simple search, and only half keep good performance at 32K tokens. It supports beta_rot > 0, with a value that depends on the task.
- `hong2025contextrot` **[for]** 18 models become less reliable as input grows even on simple tasks, and distractors add to the loss. This is the direct source for context rot, so for P1, and it explains why less context after compaction can help (P2).

## 6. Memory benchmarks

- `maharana2024locomo` **[context]** Conversations of about 300 turns over up to 35 sessions. Retrieval and long contexts help, but models stay well below people. It measures recall at one fixed store size, so it cannot test C2 alone.
- `wu2025longmemeval` **[for]** 500 questions over long chat histories, with a 30% accuracy drop for assistants that must remember across sessions. It splits memory into indexing, retrieval and reading, which matches the split between I, A and use of the fact. It is the base data of `shao2026scale` and `sen2026grep`.

## 7. Retrieval and conflicts

- `weller2026limits` **[theory, for]** With embeddings of fixed dimension, only a limited number of top-k sets of documents can be returned by any query. This is a C2 limit for one index type. It does not apply to exact key search (K5).
- `xu2024conflicts` **[context]** A survey of conflicts between the context, the model's own knowledge, and different texts in the context. It supports a separate corrupt state (x > 0) and silent errors (s > 0), which retries do not remove (H6).

## 8. Classical results

- `denning1968working` **[theory]** Defines the working set of a process as its most recently used pages, and treats allocation as a balance between demand and available memory. The analogue here is the set of facts that recent steps need. It is the basis of P5.
- `young1974checkpoint` **[theory]** The first-order optimum for the interval between checkpoints, a square-root law. P1 has the same algebra with ell as the cost of a compaction and beta_rot as the growth of the hazard.
- `daly2006checkpoint` **[theory]** A higher-order estimate of the same optimum. P1 is also a first-order law, because it assumes a hazard linear in fill and a small loss.
- `anderson1997artifactual` **[theory]** Averaging exponential curves with different rates can produce a curve that looks like a power law. R5 is a precise form of this effect. So T1 does not show that a single fact is forgotten more slowly with age.
- `wickelgren1974fragility` **[context]** Explains the falling rate of human forgetting by a trace that becomes less fragile with time. This is the other explanation of T1, and it does not need heterogeneous facts.
- `cover2005elements` **[theory]** Textbook source for the Fano inequality and rate-distortion used in K1'.
- `vonneumann1956probabilistic` **[theory]** Builds reliable computation from unreliable parts by redundancy and majority. It is the origin of H7, and it needs independent errors.
- `pastorsatorras2001epidemic` **[theory]** Studies when an infection persists on a network, and shows that the threshold vanishes on scale-free networks. P4 is the threshold for a fixed number d of facts per step. If a few facts are read by very many steps, the threshold of P4 may not hold.

## 9. What the literature says about the assumptions

1. **A1 (independence).** `saha2026delivery` finds that a summary keeps all test facts or none. The mean in R1 and R2 stays correct, but the variance and P(T) change.
2. **A3 (the agent knows a fact is absent).** `saha2026delivery` finds no voluntary lookups, and `zahn2026facts` finds silent use of defaults after a constraint is lost. An access to an absent fact that starts no lookup is a silent error. It belongs in s, not in 1 - q - s, so H6 retries do not repair it.
3. **A2 (lossless store).** `salle2026friendly` shows that task rules live only in the context and are lost. A2 must cover user constraints as well as files.
4. **R5 needs a constant survival probability per fact.** The series in `zahn2026facts` violates it when the compression ratio changes by round.
5. **R7 needs a hazard that does not depend on past errors.** `sinha2026illusion` finds such a dependence.
6. **K5 needs an injective key that the agent knows.** `sen2026grep` finds a small loss with scale and an order that depends on the harness.
7. **H7 needs detected failures, a failure rate per attempt bounded below 1, and fresh attempts.** `meyerson2025million` and `vonneumann1956probabilistic` need weakly correlated errors. A fact that is lost for good fails in every attempt. So the row "+V, any with verified retries, unbounded at O(log t) cost" in section 4 of the spec does not hold for every class:
   - FULL and IDX stop at a hard limit of steps (B/g, and K2). Retries do not remove it.
   - SUM without a store has no second source for a lost fact.
   - BIDX and HIER have a success per lookup that goes to 0 with n (K3, K4), so the attempts needed grow like a power of n, not like log t.
   - It holds for GREP, when q does not fall with n and all failures are detected. If a share 1 - v of failures is not detected, the hazard has a positive floor and the horizon is finite again (H3).
