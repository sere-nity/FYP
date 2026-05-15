"""
File: recall_storage.py
Description: V4 (MemGPT / Letta port) — recall storage.

MemGPT (Section 2.2): recall storage is the complete message database — the
full automatic history, held in external context (outside the prompt window),
reachable only via paginated search. It is *automatic*: the agent did not
choose to put things there; everything that happened lives in recall
indefinitely. Letta's equivalent agent-facing tool is conversation_search
(letta/functions/function_sets/base.py:86).

V4 port (Design B — raw vs distilled split): recall storage is the agent's
*raw transcript* — what was observed and what was said. It is a *view* over
V1's associative-memory event + chat sequences:

    recall  =  a_mem.seq_event  +  a_mem.seq_chat

Reflections (a_mem.seq_thought) are NOT recall — they are distilled, not raw,
and live in archival storage instead. Recall does not own or duplicate data;
persistence is handled by AssociativeMemory.save(). RecallStorage is
reconstructed each load from the a_mem reference.

The FIFO queue (fifo_queue.py) is the recent-K window over this same data —
FIFO ⊆ recall. A node falling out of the FIFO window is not moved; it simply
stops being ambient and remains here, reachable by search.

Search ranking: embedding cosine similarity of each node's stored vector
(a_mem.embeddings[node.embedding_key]) against the query embedding —
relevance-only, faithful to V1's new_retrieve.extract_relevance. Recency is
handled ambiently by the FIFO queue, not as a search-ranking weight (see
V4_PORT_PLAN.md "search ranks by relevance only").

Chunk 1 scope: read interface (embedding-similarity search). The agent-driven
search_recall *tool* that wraps this arrives in Chunk 2.
"""

from numpy import dot
from numpy.linalg import norm


DEFAULT_PAGE_SIZE = 5


def _cos_sim(a, b):
  """Cosine similarity between two embedding vectors."""
  return dot(a, b) / (norm(a) * norm(b))


class RecallStorage:
  """Paginated search view over the agent's raw transcript (events + chats)."""

  def __init__(self, a_mem):
    # Reference (not copy) to the persona's AssociativeMemory.
    self._a_mem = a_mem

  @property
  def all_nodes(self):
    """All raw-transcript ConceptNodes (events + chats). seq_* are
    prepend-ordered; this merged list is sorted newest-first by created."""
    combined = list(self._a_mem.seq_event) + list(self._a_mem.seq_chat)
    return sorted(combined, key=lambda n: n.created, reverse=True)

  def count(self):
    return len(self._a_mem.seq_event) + len(self._a_mem.seq_chat)

  def search(self, query, page=0, page_size=DEFAULT_PAGE_SIZE):
    """Embedding-similarity search over the raw transcript (events + chats),
    paginated.

    Mirrors MemGPT's conversation_search: a query string, a page index, and a
    fixed page size, so a single retrieval can't overflow the context window.
    Ranking is embedding cosine similarity — the relevance term of V1's
    new_retrieve, exposed here as a stand-alone query.

    Returns (results, total_pages) where results is a list of ConceptNode,
    ranked most-relevant-first.
    """
    candidates = list(self._a_mem.seq_event) + list(self._a_mem.seq_chat)
    if not query or not candidates:
      return [], 1
    # Lazy import — keeps memory_structures import-light and avoids any
    # load-order coupling to the prompt-template layer.
    from persona.prompt_template.gpt_structure import get_embedding
    query_emb = get_embedding(query)
    scored = []
    for n in candidates:
      node_emb = self._a_mem.embeddings.get(n.embedding_key)
      if node_emb is None:
        continue  # node with no persisted embedding — skip defensively
      scored.append((_cos_sim(node_emb, query_emb), n))
    scored.sort(key=lambda x: x[0], reverse=True)
    ranked = [n for _, n in scored]
    total_pages = max(1, (len(ranked) + page_size - 1) // page_size)
    page = max(0, min(page, total_pages - 1))
    start = page * page_size
    return ranked[start:start + page_size], total_pages
