"""
File: cognition.py
Description: Phase 3 + Phase 4 of the V2 (AgentSociety) cognition port.

After each incident (completed action or completed conversation), this module
calls the LLM to re-score the persona's emotional state, update an attitude
toward a topic extracted from the incident, and re-evaluate need satisfaction
levels. Mirrors V2's emotion_update + attitude_update (cognition_block.py)
and evaluate_and_adjust_needs (needs_block.py), but all triggered per-incident.
"""
import sys
sys.path.append('../../')

from persona.prompt_template.run_gpt_prompt import (
  run_gpt_prompt_emotion_update,
  run_gpt_prompt_attitude_update,
  run_gpt_prompt_needs_update,
)


def run_cognition_update(persona, incident):
  """Update persona.scratch.{emotion, emotion_types, attitudes, *_satisfaction}
  from an incident.

  INPUT
    persona: Current Persona instance.
    incident: A short string describing what just happened. For non-chat
              actions, this is persona.scratch.act_description. For chats,
              this is the assembled all_utt transcript.
  OUTPUT
    None. Mutates scratch fields in place.
  """
  if not incident:
    return

  emo_result = run_gpt_prompt_emotion_update(persona, incident)
  if emo_result is not None and emo_result[0] is not None:
    new_state = emo_result[0]
    persona.scratch.emotion = new_state["emotion"]
    persona.scratch.emotion_types = new_state["emotion_types"]

  att_result = run_gpt_prompt_attitude_update(persona, incident)
  if att_result is not None and att_result[0] is not None:
    parsed = att_result[0]
    persona.scratch.attitudes[parsed["topic"]] = parsed["attitude"]

  # Phase 4 (V2 needs port): LLM re-evaluates which need satisfaction levels
  # were restored by the just-completed action. Replaces the hard-coded reset
  # to 1.0; mirrors V2's evaluate_and_adjust_needs. Reads act_serves_need from
  # scratch (still set here — plan.py clears it after this call returns).
  needs_result = run_gpt_prompt_needs_update(persona, incident)
  if needs_result is not None and needs_result[0] is not None:
    for key, val in needs_result[0].items():
      setattr(persona.scratch, key, val)
