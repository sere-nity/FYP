"""
File: intention.py
Description: V3 (ProAgent) port — predictive coupling.

When a persona perceives another agent in their reactive branch, this module
predicts what the perceived agent is intending to do next, stores the
prediction in scratch.intention_history, and on subsequent re-perceptions
resolves the prior prediction against the now-observable action and
optionally fires a belief-correction LLM call when prediction and
observation diverge.

The corrected belief is the load-bearing output: downstream decision
prompts (decide_to_talk, decide_to_react, generate_convo) read the latest
intention_history entry's prediction + corrected_belief as ambient context.
The thought node produced by belief correction is a secondary artifact for
V1's retrieval channel.
"""
import sys
sys.path.append('../../')

from persona.prompt_template.run_gpt_prompt import run_gpt_prompt_predict_intention


# Trim history surfaced into prompts to the last N cycles per agent.
HISTORY_TRIM_FOR_PROMPT = 5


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
