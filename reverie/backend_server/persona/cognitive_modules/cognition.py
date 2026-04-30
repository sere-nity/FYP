"""
File: cognition.py
Description: Phase 3 of the V2 (AgentSociety) cognition port.

After each incident (completed action or completed conversation), this module
calls the LLM to re-score the persona's emotional state and update an attitude
toward a topic extracted from the incident. Mirrors V2's emotion_update and
attitude_update from cityagent/blocks/cognition_block.py, but triggered
per-incident (not daily, as V2's attitude_update happens to be wired).
"""
import sys
sys.path.append('../../')

from persona.prompt_template.run_gpt_prompt import (
  run_gpt_prompt_emotion_update,
  run_gpt_prompt_attitude_update,
)


def run_cognition_update(persona, incident):
  """Update persona.scratch.{emotion, emotion_types, attitudes} from an incident.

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
