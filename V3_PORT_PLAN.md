# V3 (ProAgent) port plan

Working document, evolves as we implement. Implementation proceeds in chunks with a smoke test between each, matching the V2-port workflow.

## Conceptual framing

**V3's core contribution: intention-informed coupling.** Agents reason about other agents' intentions and let that reasoning shape their behaviour. ProAgent's paper bounds this to one immediate teammate in a cooperative task; generalised to V1's open-ended multi-agent setting, the mechanism extends along the planning hierarchy.

Positions V3 as the **predictive-coupling** paradigm in the four-variant comparison:
- V1: retrieval-mediated coupling
- V2: state-mediated coupling
- **V3: prediction-mediated coupling** ← this port
- V4: tool-mediated coupling (later)
- V5: graph-mediated coupling (later)

**Belief correction's purpose:** update the agent's internal model of another agent based on observed prediction failures, **so that this updated model becomes the input to the agent's next decision and reshapes what they do**. The corrected belief is the load-bearing output, not the thought-node side artifact. Belief correction must fire *before* downstream decisions consume the belief.

## Architectural notes (for dissertation framing)

- **Action-space asymmetry between V1 and V3.** V3 operates over a closed finite skill vocabulary $\mathcal{A}^{V3}_{\text{skill}}$ (~6-9 skills) with hand-coded precondition predicates per skill. V1 operates over an open-ended natural-language action space $\mathcal{A}^{V1}_{\text{skill}} \subseteq \Sigma^*$. This asymmetry blocks porting V3's Verificator (Stage 4) — precondition predicates aren't enumerable over the open vocabulary — and motivates leaving V1's spatial pipeline as the implicit validation mechanism.
- **Memory architecture.** V1's associative memory is a typed object store (events/thoughts/chats sequences) with auxiliary keyword inverted indexes and implicit pointer cross-references via the `filling` field; it is *not* a graph in the formal sense. V3's memory is even thinner: two timestep-keyed dicts (predicted vs observed) plus recent-K dialog windows. The V3 port adds one new typed state field (`intention_history`) to V1's scratch; everything else (thoughts, retrieval) reuses V1's existing memory.
- **Branch model.** Each cognitive variant is a peer of V1, not a stack. V3 is being built on the `v3` git branch, forked from V1's clean baseline (commit `0de8fb76`). V2's changes live on the `v2` branch and are NOT present here. The variant comparison is V1 vs V2 vs V3 vs V4 vs V5, each an independent cognitive layer over the same V1 substrate. This means V3's `get_str_iss()` does NOT have emotion/attitudes/needs from V2 — V3 augments the V1 baseline's ISS with its own additions (recent intention history of perceived agents).
- **V1 baseline quirk: silent under-reactivity in `decide_to_react`.** During Chunk 3 implementation we discovered that V1's `run_gpt_prompt_decide_to_react` and `run_gpt_prompt_decide_to_talk` use `max_tokens=20`, which is too small for the prompt format. The model is asked to produce reasoning *then* "Answer: Option N", but 20 tokens (~5-10 words) truncates the response before the answer arrives. Combined with a strict literal-format parser, every call effectively hits `fail_safe = "3"` (no reaction) for `decide_to_react` and `fail_safe = "yes"` for `decide_to_talk`. Empirical: across `base_the_ville_n25_v1_4.1mini` and `step-3-21`, zero personas have any `waiting` entries. **V3's response (cleaner than preserving the quirk):** remove the wait pathway entirely. V3's reactive layer collapses to a single intention-aware chat gate: `decide_to_talk` is upgraded with the predicted-target-intention input (and accompanying `max_tokens` bump and flexible parser, justified by the added reasoning surface), while the `lets_react` / `decide_to_react` pathway is no longer called from `_should_react`. Because `lets_react` produced zero behaviour in V1 and V2 runs, dropping it does not perturb the variant comparison — V1 and V2's reactive layers already de facto consist of only the chat decision. The dissertation frames this as: V3 simplifies a never-reached reactive option in favor of a deliberate, prediction-informed chat gate.
- **Pre-phone coordination model.** ProAgent operates in Overcooked, where the partner's intention is broadcast through the shared task interface — there's no spatial ambiguity about where the partner *is*. Ported to V1's open-world setting, V3's predictions produce *intent at the schedule layer* (action description strings like "studying with Maria at the library"), but the actual physical meeting must emerge from *independent* schedule generation by both agents. V1's spatial pipeline (`generate_action_sector` → `generate_action_arena`) parses the action string and assigns a location; it does NOT query other agents' current positions. Consequence: coordination succeeds only when both agents' independently-generated schedules land them at the same place at the same time (mutual prediction case); asymmetric prediction produces a confabulated act_description ("Klaus is playing basketball with Maria" while Klaus is alone at the gym) that Chunk 5's belief-correction loop later reconciles when re-perception reveals the prediction was wrong. This is structurally identical to *pre-phone coordination*: agents form social intentions from predictions about others' patterns; physical meetings emerge from overlapping mental models rather than real-time location sharing. The fidelity of this emergent coordination becomes a measurable property of V3 (do agents reliably converge on landmark events like the Valentine's party?) and a finding the V1 substrate makes legible in a way ProAgent's domain cannot.

## Scope decision

**"Option B + bounded Option C"** — meaningful enough to move macro metrics, bounded enough to stay attributable.

Three layers:

1. **Intention prediction in `_should_react`** — when V1 enters its reactive branch, an LLM call predicts the perceived target's intention. Predictions surface into `generate_decide_to_talk` and `generate_decide_to_react`.

2. **Intention surfacing in `generate_convo`** — when a chat is initiated, target's predicted intention feeds into chat content; conversation can explicitly reference the prediction. Mismatches between prediction and reveal during chat → belief-correction thoughts.

3. **Persistent intention store injected into hourly planning** — `scratch.intention_history` updated per-perception, surfaced as ambient context in `generate_hourly_schedule` so agents' own schedules respond to predicted overlap with others.

## Explicitly NOT porting

- **Skill vocabulary funnelling** — V1's actions are natural-language free-form
- **Verificator with preconditions** — V1's actions don't have explicit preconditions; spatial pipeline plays the implicit-validation role
- **Knowledge Library / curated task knowledge** — V1's persona profiles + spatial memory tree already serve this role
- **State Grounding translator** — V1's "state" is already in natural language by construction
- **Self-prediction / ego intention tracking** — V3 only predicts and corrects beliefs about *other* agents; the ego agent's plan is generated freshly each tick and not subject to correction. A plan-vs-execution gap mechanism would be a novel V1 enhancement, not a V3 port. Deferred.
- **Module-class dialog history with recent-K windowing + token budgeter** — V1's stateless planning prompts + retrieval already cover this role differently

## The core loop (ordering is load-bearing)

```
Maria perceives Klaus → _should_react enters its branch
    ↓
(1) resolve_observation(Maria, Klaus)
      Read Maria's last open prediction about Klaus from
      scratch.intention_history[Klaus.name]. Fill in observed_at_step
      and observed_act (Klaus's current act_description).
    ↓
(2) IF significant prediction-vs-observation mismatch:
      run_belief_correction(Maria, Klaus, predicted, observed)
        → updates scratch.intention_history[Klaus.name][-1].corrected_belief
          (this is the load-bearing output — read by downstream steps)
        → produces a side-artifact thought via add_thought (secondary —
          for V1's retrieval channel)
        → belief_correction_count += 1
    ↓
(3) predict_target_intention(Maria, Klaus, retrieved + intention_history)
      The prediction LLM sees the FULL history including the corrected
      belief from (2). Its new prediction reflects what Maria has just
      learned about Klaus.
        → writes a fresh entry to scratch.intention_history[Klaus.name]
    ↓
(4) generate_decide_to_talk / generate_decide_to_react
      Both LLMs receive the corrected belief + new prediction as ambient
      context. Maria's reactive decision (chat / wait / continue own
      activity / nothing) is shaped by what she has just learned.
    ↓
(5) If chat → generate_convo
      Conversation content informed by corrected belief.
      Example opening: "Hey Klaus, I thought you were heading to the
      library — what's up?"
```

## Data structures

```python
# scratch.py additions
self.intention_history = {}
# Schema:
#   {agent_name: [
#     {
#       "step": int,                  # prediction was made at this step
#       "predicted": str,             # short predicted-intention phrase
#       "observed_at_step": int|None, # filled by resolve_observation
#       "observed_act": str|None,     # target's act_description at observation time
#       "corrected_belief": str|None, # filled by run_belief_correction if mismatch
#       "corrected_at_step": int|None,
#     },
#     ...
#   ]}
self.belief_correction_count = 0  # aggregate counter for evaluation
```

History trimming: keep only the last 5 entries per agent in prompts; older entries stay in storage for evaluation metrics.

## Implementation chunks (with smoke-test checkpoints)

**Ordering principle: behavioural impact first.** Earlier draft had chunks ordered by data-flow dependency (build store → correct it → use it), which meant two chunks of pure infrastructure before any behavioural smoke test. Revised order: build the store, then surface it into prompts (chunks 2-4) so behavioural effects appear early and can be tested, then close the loop with belief correction (chunk 5). This means for a while predictions influence behaviour without being self-correcting — a one-day tolerance that lands belief correction once we know the surfacing is working.

### Chunk 1: Scratch fields + prediction prompt + wrapper [DONE — commit `c8a95640`]
**Files**: `scratch.py`, `prompt_template/v3_ChatGPT/predict_intention_v1.txt` (new), `cognitive_modules/intention.py` (new), `prompt_template/run_gpt_prompt.py`, `plan.py:_should_react`.

Wires `predict_target_intention()` at entry of perceived-agent branch. Populates `scratch.intention_history[target_name]` with `predicted` entries; observation/correction fields remain `None`.

**Smoke test**: `intention_history` non-empty after ~200 ticks; entries have short string predictions; no crashes.

### Chunk 2 (revised): Surface intention_history into generate_hourly_schedule
**Behavioural effect**: agents' hourly schedule choices are visibly influenced by what they predict others are doing.

**Files**:
- `prompt_template/v3_ChatGPT/generate_hourly_schedule_v3.txt` (new, extending v2) — adds "Recent observations of others and their inferred intentions" section
- `prompt_template/run_gpt_prompt.py` — `run_gpt_prompt_generate_hourly_schedule` accepts an `others_intentions_str` parameter and passes it as a new prompt input
- `plan.py:generate_hourly_schedule` — assemble the ambient-context string from latest `intention_history` entries across known agents (last 1 per agent)

**Smoke test**: fork crossing a day boundary so `_long_term_planning` regenerates the hourly schedule. Verify:
- New hourly schedule entries occasionally reference predicted activities of others (manual inspection of 3-5 personas)
- No leakage of prediction phrases verbatim into schedule action descriptions (no TPB-pollution-style bleed)

### Chunk 3: Hook predictions into decide_to_talk / decide_to_react
**Behavioural effect**: agents' reactive decisions (chat/wait/nothing) are influenced by predicted target intention.

**Files**:
- `prompt_template/v3_ChatGPT/decide_to_talk_v3.txt`, `decide_to_react_v3.txt` (new, extending existing)
- `prompt_template/run_gpt_prompt.py` — updated wrappers
- `plan.py:_should_react` — pass prediction to the decision LLMs

**Smoke test**: distribution of decision outcomes doesn't degenerate; manual inspection shows intention context in prompts.

### Chunk 4: Hook predictions into generate_convo — DEFERRED / MERGED
**Status**: Deferred after empirical reasoning. The convo prompts already pull rich context (retrieved memories, last-chat, ISS). A standalone prediction injection here would mostly be redundant *unless* Chunk 5 is also wired, since the value of having the prediction in chat is verbal manifestation of prediction-vs-reveal surprise ("I thought you were heading to the library — what's up?"). If we revisit, fold it into Chunk 5's belief-correction loop as a chat-time check.

**Decision**: skip standalone implementation; the chat-time prediction reference can be added inside Chunk 5's flow if needed during Chunk 7 macro analysis.

### Chunk 5 (revised): resolve_observation + belief_correction
**Behavioural effect**: predictions self-correct over time; belief-correction thoughts feed into associative memory and influence future retrieval.

**Files**:
- `cognitive_modules/intention.py` — add `resolve_observation()` (non-LLM) and `run_belief_correction()` (LLM)
- `prompt_template/v3_ChatGPT/belief_correction_v1.txt` (new) — LLM prompt
- `prompt_template/run_gpt_prompt.py` — `run_gpt_prompt_belief_correction()` wrapper
- `plan.py:_should_react` — call `resolve_observation` and (conditionally) `run_belief_correction` BEFORE the new prediction is made; this writes `corrected_belief` into the most recent entry, which subsequent chunks 2-4 already read

**Smoke test**: `belief_correction_count > 0` across agents; some entries have `corrected_belief` populated; associative-memory thoughts include reflective phrases ("I thought X would Y but...").

### Chunk 6: ~~Re-enable react_mode 2 with intention-informed semantics~~ — OBSOLETED
**Status**: Obsoleted by Chunk 3's redesign. We removed the entire wait/continue pathway from `_should_react` (since V1's token-budget quirk made it de facto unreachable in V1 and V2 baselines anyway). V3's reactive layer is now a single intention-aware chat gate via the upgraded `decide_to_talk`. There's no react_mode 2 to re-enable. The `decide_to_react` and `lets_react` functions still exist in plan.py but are no longer called.

### Chunk 7: Full V3 run
- Fork from `base_the_ville_n25`, name `base_the_ville_n25_v3_4.1mini`
- Run to step 17,280; save checkpoints every ~3,000 ticks
- Expected cost: rough estimate $5-12 — V3 adds prediction + correction calls on each `_should_react` firing (sparse) but does NOT have V2's per-action cognition overhead. Total cost should be much closer to V1 baseline ($3.38) than V2 ($31.84). Will refine after Chunk-2 smoke test.

## Evaluation metrics — additions to existing macro evaluation

Existing metrics (diffusion, network density, conversation count, party attendance, confabulations) carry over. V3-specific additions:

1. **Coordination overlap** — pairwise time-on-site overlap during Valentine's Day party 17:00–19:00 Feb 14
2. **Prediction–observation alignment rate** — accuracy of predictions vs observed acts (LLM judge or keyword overlap)
3. **Belief-correction frequency** — `belief_correction_count` aggregated across agents, per sim-day
4. **Cross-agent intention awareness for landmark events** — how many agents' latest `intention_history` entries correctly identify the host's party-prep
5. **Reactive-mode distribution** — chat / wait / continue-own-activity / nothing
6. **Behavioural divergence after correction** — fraction of reactive decisions occurring after a correction had updated the target's belief

## Open design questions

- **Mismatch threshold for firing correction** — start with always-fire on resolve when re-perceiving; optimise if cost balloons.
- **Confidence in predictions** — defer until smoke test shows it's needed.
- **Staleness of intention_history entries** — trim to last 5 per agent in prompts; full history retained in storage.
- **Predict on first perception only, or every perception?** — predict on every entry into `_should_react`'s branch (cheaper than every tick, more responsive than first-only).
