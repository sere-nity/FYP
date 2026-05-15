"""
File: fifo_queue.py
Description: V4 (MemGPT / Letta port) — the FIFO queue.

MemGPT (Section 2.1): the FIFO queue is the rolling message history inside
main context — recent messages automatically in-context, oldest evicted to
recall storage. It is the agent's short-term episodic buffer, always ambient.

V4 port: V1 is not conversational, so the analog of "recent messages" is the
agent's recent *experience* — recently perceived events and recent chats.
The FIFO queue is a recency window (a VIEW) over recall storage:

    FIFO  =  the most recent K nodes of (a_mem.seq_event + a_mem.seq_chat)

"Eviction" is not a data move. A node falling out of the recent-K window
simply stops being rendered ambiently; it remains in recall (a_mem) and is
reachable via search_recall. Hence FIFO ⊆ recall — same underlying data,
different access pattern (FIFO = ambient recent window; recall = full,
searched on demand).

The FIFO queue is *ambient*: like working context, it is rendered into every
V4 cognitive prompt. It does not own or persist data — it is reconstructed
each load from the a_mem reference.

Chunk 1 scope: the recency-window view + prompt rendering. The cognitive
loop does not consume it until Chunk 3.
"""


# Number of recent experience nodes kept ambient. MemGPT's FIFO is bounded by
# the context window; here we bound by node count to keep ambient context
# small and predictable.
DEFAULT_FIFO_WINDOW = 20


class FIFOQueue:
  """Recency-window view over recall storage (recent events + chats)."""

  def __init__(self, a_mem, window_size=DEFAULT_FIFO_WINDOW):
    # Reference (not copy) to the persona's AssociativeMemory.
    self._a_mem = a_mem
    self.window_size = window_size

  def recent(self, n=None):
    """The most recent n experience nodes across events + chats, newest-first.

    seq_event and seq_chat are each prepend-ordered (newest-first) but are
    two separate streams — we merge them and re-sort by `created` so the
    window is a true chronological recent slice across both.
    """
    n = self.window_size if n is None else n
    combined = list(self._a_mem.seq_event) + list(self._a_mem.seq_chat)
    combined = sorted(combined, key=lambda node: node.created, reverse=True)
    return combined[:n]

  def count(self):
    """Size of the current window (may be < window_size early in a run)."""
    return min(self.window_size,
               len(self._a_mem.seq_event) + len(self._a_mem.seq_chat))

  def to_prompt_str(self, n=None):
    """Render the recent window for ambient injection into V4 prompts.

    Rendered oldest-first so it reads as a recent-history block."""
    nodes = self.recent(n)
    if not nodes:
      return "(no recent events)"
    lines = []
    for node in reversed(nodes):  # oldest-first for natural reading order
      stamp = node.created.strftime("%b %d %H:%M") if node.created else "--"
      lines.append(f"[{stamp}] {node.description}")
    return "\n".join(lines)
