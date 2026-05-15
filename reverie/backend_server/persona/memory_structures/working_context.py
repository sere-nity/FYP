"""
File: working_context.py
Description: V4 (MemGPT / Letta port) — the working context, as a VIEW over Scratch.

MemGPT (Section 2.1): working context is a fixed-size read/write region inside
the LLM's main context window — the key facts the agent wants continuously
available without a retrieval call. Letta evolved MemGPT's single unstructured
region into a set of labeled Blocks (letta/schemas/block.py), each
character-capped, addressable by label, individually read-only-able.

V4 port (view approach — see V4_PORT_PLAN.md): the working context is NOT a
new store. It is a labeled-block VIEW over V1's existing Scratch — the same
methodology used for recall/archival/fifo (views over a_mem). The blocks are
exactly V1's identity-stable-set (get_str_iss) fields, decomposed:

    persona         <- name + age + innate + learned   (read-only aggregate)
    currently       <- scratch.currently               (read/write)
    lifestyle       <- scratch.lifestyle                (read/write)
    daily_plan_req  <- scratch.daily_plan_req           (read/write)

(Current Date is NOT a block — it is a clock read, rendered live by
get_str_iss, not memory.)

Block values are read from / written to Scratch fields live. WorkingContext
owns no data and needs no separate persistence — Scratch.save() already
persists currently / lifestyle / daily_plan_req. There is one source of
truth: Scratch.

Reads: get_str_iss() is reimplemented to render this view (Chunk 3), so all
~10 ISS call sites inherit it. Writes: V1's existing writes to these scratch
fields still function (writing the field IS writing the block); Chunk 2 adds
the agent-driven core_memory_append / core_memory_replace tools, which write
through this view back into Scratch.
"""


# Per-block character cap. Letta's CORE_MEMORY_BLOCK_CHAR_LIMIT is 20000;
# ours is deliberately 10x tighter — V4 runs on a smaller context budget and
# we want Chunk 4's memory-pressure compaction to trigger meaningfully.
DEFAULT_BLOCK_CHAR_LIMIT = 2000


# Editable blocks: (label, scratch attribute, description). Order = render
# order. The read-only `persona` block is handled separately as a computed
# aggregate of the immutable identity fields.
_EDITABLE_BLOCKS = [
  ("currently", "currently",
   "What the agent is currently focused on and doing."),
  ("lifestyle", "lifestyle",
   "The agent's daily rhythm and habits."),
  ("daily_plan_req", "daily_plan_req",
   "The agent's broad-strokes requirement for the day."),
]


class Block:
  """A lightweight, point-in-time view of one working-context block.

  Produced by WorkingContext.blocks(); `value` is a snapshot read from Scratch
  at the moment of construction. Edits do not go through Block — they go
  through WorkingContext.append / .replace, which write back to Scratch.
  """
  def __init__(self, label, value, read_only, limit, description):
    self.label = label
    self.value = value
    self.read_only = read_only
    self.limit = limit
    self.description = description

  def is_over_limit(self):
    return len(self.value or "") > self.limit


class WorkingContext:
  """V4 working context — a labeled-block read/write VIEW over Scratch.

  No data of its own. Block values live in Scratch; this class is the
  MemGPT-style labeled-block interface over Scratch's flat ISS fields.
  """

  def __init__(self, scratch):
    # Reference (not copy) to the persona's Scratch.
    self._scratch = scratch

  # -- block enumeration -----------------------------------------------------

  def _persona_value(self):
    """The read-only identity block — a computed aggregate of the immutable
    Scratch identity fields (mirrors the head of get_str_iss)."""
    s = self._scratch
    return (f"Name: {s.name}\n"
            f"Age: {s.age}\n"
            f"Innate traits: {s.innate}\n"
            f"Learned traits: {s.learned}")

  def blocks(self):
    """All blocks in render order, as point-in-time Block views."""
    out = [Block("persona", self._persona_value(), True,
                 DEFAULT_BLOCK_CHAR_LIMIT,
                 "Immutable identity of the agent.")]
    for label, attr, desc in _EDITABLE_BLOCKS:
      out.append(Block(label, getattr(self._scratch, attr, "") or "",
                        False, DEFAULT_BLOCK_CHAR_LIMIT, desc))
    return out

  def has_block(self, label):
    return label == "persona" or any(l == label
                                     for l, _, _ in _EDITABLE_BLOCKS)

  # -- read ------------------------------------------------------------------

  def get_value(self, label):
    """Live value of a block, read straight from Scratch."""
    if label == "persona":
      return self._persona_value()
    for l, attr, _ in _EDITABLE_BLOCKS:
      if l == label:
        return getattr(self._scratch, attr, "") or ""
    raise KeyError(f"no working-context block labeled '{label}'")

  # -- write (through to Scratch) -------------------------------------------

  def _editable_attr(self, label):
    """Scratch attribute backing an editable block; raises on read-only or
    unknown labels."""
    for l, attr, _ in _EDITABLE_BLOCKS:
      if l == label:
        return attr
    if label == "persona":
      raise PermissionError("block 'persona' is read-only")
    raise KeyError(f"no working-context block labeled '{label}'")

  def append(self, label, content):
    """Append content to an editable block — writes through to Scratch.
    Used by Chunk 2's core_memory_append. Allows the block to exceed its
    limit; Chunk 4's compaction handles overflow (MemGPT issues a
    memory-pressure warning rather than a hard rejection)."""
    attr = self._editable_attr(label)
    curr = getattr(self._scratch, attr, "") or ""
    sep = "\n" if curr else ""
    setattr(self._scratch, attr, curr + sep + content)
    return self.get_value(label)

  def replace(self, label, old, new):
    """Replace a substring in an editable block — writes through to Scratch.
    Used by Chunk 2's core_memory_replace."""
    attr = self._editable_attr(label)
    curr = getattr(self._scratch, attr, "") or ""
    if old not in curr:
      raise ValueError(f"'{old}' not found in block '{label}'")
    setattr(self._scratch, attr, curr.replace(old, new))
    return self.get_value(label)

  def rewrite(self, label, content):
    """Overwrite an editable block's ENTIRE value — writes through to Scratch.
    Used by Chunk 3's core_memory_rewrite (Letta's rethink_memory analog).
    append/replace cannot do a clean wholesale rewrite, which a full identity
    revision (revise_identity) needs."""
    attr = self._editable_attr(label)
    setattr(self._scratch, attr, content)
    return self.get_value(label)

  # -- maintenance / rendering ----------------------------------------------

  def overflowing_blocks(self):
    """Labels of blocks currently over their char limit (Chunk 4 compaction)."""
    return [b.label for b in self.blocks() if b.is_over_limit()]

  def to_prompt_str(self):
    """Render all blocks for ambient injection into a prompt."""
    parts = []
    for b in self.blocks():
      parts.append(f"[{b.label}]\n{b.value}")
    return "\n\n".join(parts)
