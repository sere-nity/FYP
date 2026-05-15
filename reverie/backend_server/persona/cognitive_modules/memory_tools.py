"""
File: memory_tools.py
Description: V4 (MemGPT / Letta port), Chunk 2 — the agent's memory tools and
the JSON tool-loop driver.

This module is the V4 mechanism. V1's cognitive functions make a single
framework-orchestrated LLM call with retrieved memory baked in. V4 replaces
that, at selected cognitive functions, with a TOOL-LOOP: the agent is given
ambient context (working_context + fifo_queue) and a menu of memory tools,
and it self-directs — searching deeper memory and/or editing its working
context — across multiple rounds before producing a final answer.

The tools mirror MemGPT/Letta's standard memory toolset
(letta/functions/function_sets/base.py):

  core_memory_append(label, content)    -- edit working context (write)
  core_memory_replace(label, old, new)  -- edit working context (write)
  core_memory_rewrite(label, content)   -- overwrite a block (write; Letta's
                                           rethink_memory analog — needed for
                                           wholesale rewrites like revise_identity)
  search_recall(query[, page])          -- search raw transcript (read)
  search_archival(query)                -- search reflections (read)
  archival_insert(content)              -- commit a fact to archival (write)

Tool calling is prompt-based (the model emits JSON we parse), not the native
function-calling API — this keeps gpt-4.1-mini consistent across all five
variants and is faithful to the MemGPT paper, which also parses function
calls from the output string. See V4_PORT_PLAN.md.

Chunk 2 scope: the tools, the dispatch, and run_tool_loop — all testable in
isolation. Chunk 3 wires run_tool_loop into revise_identity.
"""
import sys
import json
import datetime
sys.path.append('../../')

from persona.prompt_template.gpt_structure import (
    ChatGPT_request, generate_prompt, get_embedding)


# Cap on (tool-call -> result) rounds before a final answer is forced. Keeps
# cost bounded and prevents non-terminating loops on a confused model.
DEFAULT_MAX_ROUNDS = 4

# Fixed poignancy for agent-inserted archival memories — avoids an extra LLM
# poignancy call. Medium on V1's 1-10 scale.
_ARCHIVAL_POIGNANCY = 5

_STOPWORDS = {"the", "a", "an", "to", "of", "in", "on", "at", "for", "with",
              "and", "or", "but", "is", "are", "was", "were", "be", "been",
              "by", "as", "from", "this", "that", "i", "me", "my", "we",
              "it", "its", "he", "she", "they", "them", "his", "her"}


# ── tool-description text (the menu shown to the agent) ─────────────────────

TOOL_DESCRIPTIONS = """You can use these memory tools before answering:

- search_recall(query): search your raw memory of past events and
  conversations (the things that happened to you).
- search_archival(query): search your distilled reflections and the facts
  you have deliberately committed to long-term memory.
- core_memory_append(label, content): add a line to one of your editable
  working-context blocks.
- core_memory_replace(label, old, new): replace a piece of text in an
  editable working-context block.
- core_memory_rewrite(label, content): replace the ENTIRE contents of an
  editable working-context block with new text.
  Editable block labels: currently, lifestyle, daily_plan_req.
  (The 'persona' block is read-only — it cannot be edited.)
- archival_insert(content): permanently commit an important, self-contained
  fact to your long-term archival memory.

To call a tool, output exactly one JSON object:
  {"tool": "<tool name>", "args": { ... }}
When you have everything you need and are done, output exactly:
  {"done": true, "result": "<your final answer>"}
Output ONLY the JSON object — no other text."""


# ── the five tools ──────────────────────────────────────────────────────────
# Each takes (persona, args dict) and returns a short result string that is
# fed back to the agent on the next round.

def _tool_core_memory_append(persona, args):
  label = args.get("label", "")
  content = args.get("content", "")
  if not label or not content:
    return "ERROR: core_memory_append needs 'label' and 'content'."
  persona.working_context.append(label, content)
  return f"OK. Appended to working-context block '{label}'."


def _tool_core_memory_replace(persona, args):
  label = args.get("label", "")
  old = args.get("old", "")
  new = args.get("new", "")
  if not label:
    return "ERROR: core_memory_replace needs a 'label'."
  persona.working_context.replace(label, old, new)
  return f"OK. Replaced text in working-context block '{label}'."


def _tool_core_memory_rewrite(persona, args):
  label = args.get("label", "")
  content = args.get("content", "")
  # Tolerance: prompt-based models sometimes emit {"<block label>":
  # "<content>"} instead of the {"label": ..., "content": ...} shape. If
  # label/content are absent but args has exactly one key naming a known
  # block, interpret it that way — saves a wasted self-correction round.
  if not label and not content and len(args) == 1:
    only_key = next(iter(args))
    if persona.working_context.has_block(only_key):
      label, content = only_key, args[only_key]
  if not label:
    return "ERROR: core_memory_rewrite needs a 'label'."
  persona.working_context.rewrite(label, content)
  return f"OK. Rewrote working-context block '{label}'."


def _tool_search_recall(persona, args):
  query = args.get("query", "")
  page = int(args.get("page", 0) or 0)
  if not query:
    return "ERROR: search_recall needs a 'query'."
  results, total_pages = persona.recall_storage.search(query, page=page)
  if not results:
    return f"No recall results for '{query}'."
  lines = []
  for n in results:
    stamp = n.created.strftime("%b %d %H:%M") if n.created else "--"
    lines.append(f"- [{stamp}] {n.description}")
  return (f"Recall search '{query}' (page {page + 1}/{total_pages}):\n"
          + "\n".join(lines))


def _tool_search_archival(persona, args):
  query = args.get("query", "")
  if not query:
    return "ERROR: search_archival needs a 'query'."
  results = persona.archival_storage.search(query)
  if not results:
    return f"No archival results for '{query}'."
  return (f"Archival search '{query}':\n"
          + "\n".join(f"- {n.description}" for n in results))


def _tool_archival_insert(persona, args):
  content = args.get("content", "")
  if not content:
    return "ERROR: archival_insert needs non-empty 'content'."
  try:
    _write_archival_thought(persona, content)
  except Exception as exc:
    return f"ERROR committing to archival memory: {exc}"
  return "OK. Committed to archival memory."


_TOOLS = {
  "core_memory_append": _tool_core_memory_append,
  "core_memory_replace": _tool_core_memory_replace,
  "core_memory_rewrite": _tool_core_memory_rewrite,
  "search_recall": _tool_search_recall,
  "search_archival": _tool_search_archival,
  "archival_insert": _tool_archival_insert,
}


def execute_tool(persona, tool_name, args):
  """Dispatch a parsed tool call. Always returns a string (never raises) —
  errors are returned as text so the agent can see and recover from them."""
  fn = _TOOLS.get(tool_name)
  if fn is None:
    return (f"ERROR: unknown tool '{tool_name}'. "
            f"Available: {', '.join(sorted(_TOOLS))}.")
  try:
    return fn(persona, args or {})
  except Exception as exc:
    return f"ERROR running '{tool_name}': {exc}"


# ── archival_insert helper ──────────────────────────────────────────────────

def _keywords_from(text, persona_name):
  """Salient content tokens for V1's keyword-indexed retrieval."""
  kws = {persona_name.lower(), persona_name.split()[0].lower()}
  for tok in (text or "").lower().split():
    cleaned = "".join(ch for ch in tok if ch.isalnum())
    if cleaned and cleaned not in _STOPWORDS and len(cleaned) > 2:
      kws.add(cleaned)
    if len(kws) >= 8:
      break
  kws.discard("")
  return list(kws)


def _write_archival_thought(persona, content):
  """Commit an agent-inserted fact to archival memory.

  Archival = a_mem.seq_thought (Design B). The insert routes through V1's
  add_thought so the committed fact persists via a_mem.save() and is also
  reachable through V1's existing retrieval channels."""
  created = persona.scratch.curr_time or datetime.datetime(2023, 2, 13, 0, 0, 0)
  expiration = created + datetime.timedelta(days=30)
  s, p, o = persona.scratch.name, "archived", "memory"
  keywords = _keywords_from(content, persona.scratch.name)
  embedding = get_embedding(content)
  persona.a_mem.add_thought(created, expiration, s, p, o,
                            content, keywords, _ARCHIVAL_POIGNANCY,
                            (content, embedding), None)


# ── the tool-loop driver ────────────────────────────────────────────────────

_TOOL_LOOP_TEMPLATE = "persona/prompt_template/v4/tool_loop_v1.txt"


def _ambient_context(persona):
  """The always-in-prompt context: working context + recent FIFO window."""
  wc = persona.working_context.to_prompt_str()
  fifo = persona.fifo_queue.to_prompt_str()
  return f"{wc}\n\n[recent events]\n{fifo}"


def _render_transcript(transcript):
  """Render the tool calls + results so far for the next prompt."""
  if not transcript:
    return "(You have not used any tools yet.)"
  lines = ["Tools you have used so far this turn:"]
  for i, (tool, args, result) in enumerate(transcript, 1):
    lines.append(f"{i}. {tool}({args}) ->")
    lines.append(f"   {result}")
  return "\n".join(lines)


def _extract_json(text):
  """Extract the first complete JSON object from a string, handling nesting.

  V1's extract_first_json_dict finds the first '}' — broken for nested
  objects like {"tool": ..., "args": {...}}, which is exactly the shape of
  every V4 tool call. This scans for the *matching* close brace, tracking
  brace depth and ignoring braces inside string literals.

  Returns the parsed dict, or None if no valid JSON object is found.
  """
  start = text.find('{')
  if start == -1:
    return None
  depth = 0
  in_str = False
  escape = False
  for i in range(start, len(text)):
    c = text[i]
    if in_str:
      if escape:
        escape = False
      elif c == '\\':
        escape = True
      elif c == '"':
        in_str = False
    else:
      if c == '"':
        in_str = True
      elif c == '{':
        depth += 1
      elif c == '}':
        depth -= 1
        if depth == 0:
          try:
            parsed = json.loads(text[start:i + 1])
            return parsed if isinstance(parsed, dict) else None
          except json.JSONDecodeError:
            return None
  return None


def _safe_json(response):
  """Parse the first JSON object from an LLM response; None on failure."""
  try:
    return _extract_json(response)
  except Exception:
    return None


def _assemble_prompt(persona, task, transcript, force_done):
  """Build one round's tool-loop prompt."""
  if force_done:
    closing = ('You have used enough tools. You MUST now finish: output '
               'exactly {"done": true, "result": "<your final answer>"}.')
  else:
    closing = ('Decide your next step. Either call ONE tool to gather or '
               'update memory, or — if you already have what you need — '
               'finish. Output exactly one JSON object.')
  prompt_input = [persona.scratch.name,
                  _ambient_context(persona),
                  TOOL_DESCRIPTIONS,
                  task,
                  _render_transcript(transcript),
                  closing]
  return generate_prompt(prompt_input, _TOOL_LOOP_TEMPLATE)


def run_tool_loop(persona, task, max_rounds=DEFAULT_MAX_ROUNDS, verbose=False):
  """Run the V4 agent tool-loop for one cognitive moment.

  INPUT
    persona: the agent.
    task: a string describing what the agent is deciding / doing right now.
    max_rounds: cap on (tool-call -> result) rounds before a final answer
                is forced.

  OUTPUT
    The agent's final result dict — the {"done": true, "result": ...} payload.
    On a non-terminating or malformed loop, a fail-safe dict with
    "forced": True. Also returns the tool-call transcript for diagnostics.

  Returns (result_dict, transcript).
  """
  transcript = []  # list of (tool, args, result)
  for round_i in range(max_rounds):
    prompt = _assemble_prompt(persona, task, transcript, force_done=False)
    response = ChatGPT_request(prompt)
    if verbose:
      print(f"[tool-loop round {round_i}] response: {response[:200]}", flush=True)
    parsed = _safe_json(response)
    if parsed is None:
      transcript.append(("(parse-error)", {},
                         "Your last output was not valid JSON. Reply with a "
                         "single JSON object only."))
      continue
    if parsed.get("done"):
      return parsed, transcript
    tool = parsed.get("tool")
    args = parsed.get("args", {})
    result = execute_tool(persona, tool, args)
    transcript.append((tool, args, result))

  # max_rounds exhausted — force a final answer.
  prompt = _assemble_prompt(persona, task, transcript, force_done=True)
  response = ChatGPT_request(prompt)
  parsed = _safe_json(response)
  if parsed and parsed.get("done"):
    parsed["forced"] = True
    return parsed, transcript
  return {"done": True, "result": "", "forced": True}, transcript
