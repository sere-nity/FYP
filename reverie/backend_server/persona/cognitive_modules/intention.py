"""
File: intention.py
Description: V3 (ProAgent) port — predictive coupling.

When a persona perceives another agent, this module predicts what the
perceived agent is intending to do next, stores the prediction in
scratch.intention_history, and on subsequent re-perceptions resolves the
prior prediction against the now-observable action. When the target has
moved on to a meaningfully different outer activity, an LLM
belief-correction call produces a `corrected_belief` that supersedes
the prediction in downstream context-injection surfaces.

The corrected belief feeds back into prompts that consume the latest
intention_history entry's prediction+corrected_belief as ambient context:
decide_to_talk, hourly_schedule, new_decomp_schedule, iterative_convo,
memo_on_convo, planning_thought_on_convo. A thought node is also written
to associative memory so the prediction-observation gap is retrievable
via V1's existing retrieval channel.
"""
import sys
sys.path.append('../../')

from persona.prompt_template.run_gpt_prompt import (
    run_gpt_prompt_predict_intention,
    run_gpt_prompt_belief_correction,
)


# Trim history surfaced into prompts to the last N cycles per agent.
HISTORY_TRIM_FOR_PROMPT = 5

# Throttle: don't generate a new prediction for the same target more often
# than this. Sim ticks (10s each), so 60 ticks = 10 sim-minutes per target.
# Keeps belief-correction + prediction call rate manageable when the
# perceiver continuously observes the target.
MIN_PREDICTION_INTERVAL_TICKS = 60


def _format_history_for_prompt(history_entries):
  """Render the last few prediction-observation cycles as a compact string
  for inclusion in the prediction or correction prompts."""
  if not history_entries:
    return "(no prior predictions about this agent yet)"
  trimmed = history_entries[-HISTORY_TRIM_FOR_PROMPT:]
  lines = []
  for entry in trimmed:
    line = f"- step {entry['step']}: predicted \"{entry['predicted']}\""
    if entry.get("observed_act"):
      line += f"; observed \"{entry['observed_act']}\" at step {entry['observed_at_step']}"
    if entry.get("corrected_belief"):
      line += f"; corrected belief: \"{entry['corrected_belief']}\""
    lines.append(line)
  return "\n".join(lines)


def _format_retrieved_about_target(persona, target_name):
  """Pull V1's existing retrieval results about a target agent into a short
  string for the prediction prompt. Uses keyword-indexed lookups since the
  full retrieve pipeline is overkill here — we just want a few salient
  memories mentioning the target."""
  relevant_nodes = []
  # Events mentioning the target by name
  for kw in [target_name, target_name.split()[0], target_name.split()[-1]]:
    kw_lower = kw.lower()
    if kw_lower in persona.a_mem.kw_to_event:
      relevant_nodes.extend(persona.a_mem.kw_to_event[kw_lower][:3])
    if kw_lower in persona.a_mem.kw_to_thought:
      relevant_nodes.extend(persona.a_mem.kw_to_thought[kw_lower][:3])
    if kw_lower in persona.a_mem.kw_to_chat:
      relevant_nodes.extend(persona.a_mem.kw_to_chat[kw_lower][:2])
  if not relevant_nodes:
    return "(no specific memories about this agent yet)"
  # Deduplicate while preserving order, take the most recent few
  seen = set()
  unique = []
  for n in relevant_nodes:
    if n.node_id not in seen:
      seen.add(n.node_id)
      unique.append(n)
  unique = sorted(unique, key=lambda n: n.created, reverse=True)[:5]
  lines = [f"- {n.description}" for n in unique]
  return "\n".join(lines)


def _outer_act(act_desc):
  """V1's act_description embeds the current subtask in parentheses, e.g.
  'studying for her physics class (reviewing her notes from last class)'.
  Belief correction fires on shifts of the *outer* activity, not on the
  inner subtask churn that happens every few sim-minutes within the same
  activity. This helper strips the parenthetical tail for comparison."""
  if not act_desc:
    return ""
  if "(" in act_desc:
    return act_desc.split("(")[0].strip()
  return act_desc.strip()


def should_fire_belief_correction(entry):
  """Decide whether the LLM belief-correction call should fire for a freshly
  resolved entry. We only fire when both the snapshot at prediction time and
  the now-observed act are populated AND their outer-activity forms differ —
  i.e. the target has moved on to a meaningfully different activity since
  we made the prediction. This saves correction calls when the target is
  still mid-same-activity (the prediction hasn't been falsified yet).
  """
  predicted_at = entry.get("predicted_at_target_act")
  observed = entry.get("observed_act")
  if not predicted_at or not observed:
    return False
  return _outer_act(predicted_at) != _outer_act(observed)


def resolve_observation(persona, target_persona):
  """Chunk 5 (non-LLM): fill the latest open prediction's observed_at_step
  and observed_act fields, using the target's current act_description.

  Returns the entry that was just resolved, or None if there was nothing
  to resolve (no prior open prediction for this target).
  """
  target_name = target_persona.scratch.name
  entries = persona.scratch.intention_history.get(target_name, [])
  if not entries:
    return None
  latest = entries[-1]
  if latest.get("observed_act") is not None:
    # already resolved
    return None
  observed_act = target_persona.scratch.act_description or "(no description)"
  latest["observed_at_step"] = _current_step_int(persona)
  latest["observed_act"] = observed_act
  persona.scratch.intention_history[target_name] = entries
  return latest


def run_belief_correction(persona, target_persona, entry):
  """Chunk 5 (LLM): given a resolved entry (predicted + observed), fire an
  LLM call to produce a corrected belief about target. Writes corrected_belief
  into the entry, produces a thought node in persona's associative memory,
  and bumps scratch.belief_correction_count.

  The LLM is given the prediction, the observed activity, and recent
  prediction-observation history for this target — so it can synthesize
  patterns across cycles (e.g., "consistently abandons research late
  afternoon") rather than just restating the immediate gap.

  Returns the corrected_belief string, or None if the LLM call failed.
  """
  target_name = target_persona.scratch.name
  predicted = entry["predicted"]
  observed_act = entry["observed_act"]

  history_entries = persona.scratch.intention_history.get(target_name, [])
  history_str = _format_history_for_prompt(history_entries[:-1])

  result = run_gpt_prompt_belief_correction(
    persona=persona,
    target_name=target_name,
    predicted=predicted,
    observed_act=observed_act,
    history_str=history_str,
  )
  if result is None or result[0] is None:
    return None

  corrected = result[0]
  entry["corrected_belief"] = corrected
  entry["corrected_at_step"] = _current_step_int(persona)
  persona.scratch.intention_history[target_name] = history_entries
  persona.scratch.belief_correction_count = (
      getattr(persona.scratch, "belief_correction_count", 0) + 1)

  # Side artifact: write a thought node into V1's associative memory so the
  # corrected belief becomes retrievable via V1's existing retrieval channel.
  # Fixed poignancy to avoid another LLM call here.
  try:
    _write_belief_correction_thought(persona, target_persona, entry, corrected)
  except Exception as exc:
    print(f"[V3 belief_correction thought-write error] {persona.scratch.name} -> "
          f"{target_name}: {exc}", flush=True)

  return corrected


def _write_belief_correction_thought(persona, target_persona, entry, corrected):
  """Create a V1 ConceptNode thought capturing the prediction-observation
  gap and corrected belief. Stored in persona.a_mem for retrieval."""
  from persona.prompt_template.gpt_structure import get_embedding
  import datetime

  target_name = target_persona.scratch.name
  description = (f"I thought {target_name} would be \"{entry['predicted']}\", "
                 f"but I see {target_name} is actually \"{entry['observed_act']}\". "
                 f"My corrected belief: {corrected}")
  created = persona.scratch.curr_time or datetime.datetime(2023, 2, 13, 0, 0, 0)
  expiration = created + datetime.timedelta(days=30)
  s = persona.scratch.name
  p = "thinks about"
  o = target_name
  # Keywords drive V1's keyword-indexed retrieval. Include the target's
  # name (lowercased) and salient content tokens from the prediction
  # (filtering out stopwords so retrieval surfaces meaningful matches).
  _STOPWORDS = {"the", "a", "an", "to", "of", "in", "on", "at", "for",
                "with", "and", "or", "but", "is", "are", "was", "were",
                "be", "been", "being", "by", "as", "from", "into", "out",
                "up", "down", "this", "that", "these", "those", "their",
                "they", "them", "her", "his", "him", "she", "he", "it",
                "its", "i", "me", "my", "we", "us", "our", "you", "your"}
  keywords = {target_name.lower(), target_name.split()[0].lower()}
  for tok in (entry.get("predicted") or "").lower().split():
    cleaned = "".join(ch for ch in tok if ch.isalnum())
    if cleaned and cleaned not in _STOPWORDS and len(cleaned) > 2:
      keywords.add(cleaned)
    if len(keywords) >= 6:
      break
  keywords.discard("")
  embedding = get_embedding(description)
  persona.a_mem.add_thought(
      created, expiration, s, p, o,
      description, list(keywords), 4,
      (description, embedding), None)


def predict_target_intention(persona, target_persona):
  """Run an LLM prediction about what target_persona is intending next, from
  persona's perspective. Writes a new entry to persona.scratch.intention_history.

  INPUT
    persona: the perceiver
    target_persona: the perceived agent

  OUTPUT
    The predicted intention string (also stored in scratch.intention_history),
    or None if the LLM call failed.
  """
  target_name = target_persona.scratch.name
  target_act = target_persona.scratch.act_description or "(no description)"

  history_entries = persona.scratch.intention_history.get(target_name, [])
  history_str = _format_history_for_prompt(history_entries)
  retrieved_str = _format_retrieved_about_target(persona, target_name)

  result = run_gpt_prompt_predict_intention(
    persona=persona,
    target_name=target_name,
    target_current_act=target_act,
    retrieved_str=retrieved_str,
    history_str=history_str,
  )

  if result is None or result[0] is None:
    return None

  predicted = result[0]

  # Compute the persona's current step (V1 stores curr_time; convert to a
  # step-equivalent integer using sec-since-day-start so it sorts).
  step = _current_step_int(persona)

  new_entry = {
    "step": step,
    "predicted": predicted,
    # V3 Chunk 5: snapshot what the target was doing when we predicted, so
    # belief correction can later check whether they actually moved on to
    # a meaningfully different action (vs. still being mid-same-activity).
    "predicted_at_target_act": target_act,
    "observed_at_step": None,
    "observed_act": None,
    "corrected_belief": None,
    "corrected_at_step": None,
  }
  history_entries.append(new_entry)
  persona.scratch.intention_history[target_name] = history_entries

  return predicted


def format_others_intentions_for_planning(persona):
  """Render the latest predicted intention (or corrected belief, if present)
  for each agent the persona has recently observed, as a compact block
  suitable for inclusion in planning prompts (hourly schedule, etc.).

  Returns an empty string when the persona has no stored predictions —
  callers should check and either pass the empty string through or omit
  the section from the prompt.
  """
  history = persona.scratch.intention_history
  if not history:
    return ""

  lines = []
  for agent_name, entries in history.items():
    if not entries:
      continue
    latest = entries[-1]
    # Prefer corrected_belief (Chunk 5) over the raw prediction — it's the
    # more up-to-date model of the target. Until belief correction is wired
    # in (currently), we'll always fall back to the predicted phrase.
    inference = latest.get("corrected_belief") or latest.get("predicted")
    if not inference:
      continue
    lines.append(f"- {agent_name}: {inference}")

  if not lines:
    return ""

  return ("Recently observed activities of others nearby, and what they "
          "are likely about to do next:\n" + "\n".join(lines) +
          "\nIf any of these suggest coordination opportunities or conflicts "
          "with the daily plan above, factor that into this hour's activity.")


def format_target_prediction_for_decision(persona, target_name):
  """Render the perceiver's latest prediction (or corrected belief) about a
  specific target as a single short line, suitable for inclusion in
  decide_to_talk / decide_to_react / generate_convo prompts.

  Returns empty string if no prediction exists for this target yet —
  callers should include the empty string verbatim so the prompt slot
  renders cleanly with no stray content.
  """
  entries = persona.scratch.intention_history.get(target_name, [])
  if not entries:
    return ""
  latest = entries[-1]
  inference = latest.get("corrected_belief") or latest.get("predicted")
  if not inference:
    return ""
  return (f"From {persona.scratch.name}'s recent observations of "
          f"{target_name}, they expect {target_name} to be about to: "
          f"{inference}.")


def _current_step_int(persona):
  """V1's curr_time is a datetime, not an integer step. Compute a stable
  integer ordering by converting to seconds-since-Feb-13-2023-00:00 (the
  sim's start), divided by 10 (tick = 10s)."""
  import datetime
  if persona.scratch.curr_time is None:
    return 0
  reference = datetime.datetime(2023, 2, 13, 0, 0, 0)
  delta = persona.scratch.curr_time - reference
  return int(delta.total_seconds() // 10)
