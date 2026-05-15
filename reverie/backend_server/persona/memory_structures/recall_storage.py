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

Search ranking: HYBRID — text matching + embedding cosine similarity, mirroring
Letta's conversation_search (which is explicitly "hybrid search (text +
semantic similarity)"). A raw transcript is often searched for an exact
mention, which pure embedding similarity can miss; the text component rewards
literal presence of the query. archival_storage stays pure-semantic (curated
knowledge is searched by concept) — recall is hybrid because a transcript
benefits from exact matching. Recency is handled ambiently by the FIFO queue,
not as a search-ranking weight (see V4_PORT_PLAN.md).

Chunk 1 scope: read interface (hybrid search). The agent-driven search_recall
*tool* that wraps this arrives in Chunk 2.
"""

from numpy import dot
from numpy.linalg import norm


DEFAULT_PAGE_SIZE = 5

# Hybrid-search text-match bonuses, added on top of cosine similarity. ada-002
# cosine spread between related and unrelated text is narrow (~0.05-0.15), so
# these bonuses are sized to lift literal matches clearly above pure-semantic
# ones: exact phrase match > partial term overlap > semantic only.
_EXACT_MATCH_BONUS = 0.5
_TERM_MATCH_BONUS = 0.2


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
    """Hybrid search over the raw transcript (events + chats), paginated.

    Mirrors Letta's conversation_search, which is explicitly hybrid (text +
    semantic similarity). The combined score per node is

        cosine_similarity(node, query)  +  text_match_bonus

    where text_match_bonus rewards literal presence of the query: a full
    exact-substring match scores highest, partial query-term overlap next,
    pure-semantic match last. A query string, a page index, and a fixed page
    size so a single retrieval can't overflow the context window.

    Note hybrid lets a node with no persisted embedding still be found by the
    text component (pure-semantic search would silently drop it).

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
    query_l = query.lower()
    query_terms = set(query_l.split())
    scored = []
    for n in candidates:
      desc_l = (n.description or "").lower()
      # Semantic component (0.0 if the node has no persisted embedding).
      node_emb = self._a_mem.embeddings.get(n.embedding_key)
      sem = _cos_sim(node_emb, query_emb) if node_emb is not None else 0.0
      # Text-match component.
      if query_l in desc_l:
        text_bonus = _EXACT_MATCH_BONUS
      elif query_terms & set(desc_l.split()):
        text_bonus = _TERM_MATCH_BONUS
      else:
        text_bonus = 0.0
      scored.append((sem + text_bonus, n))
    scored.sort(key=lambda x: x[0], reverse=True)
    ranked = [n for _, n in scored]
    total_pages = max(1, (len(ranked) + page_size - 1) // page_size)
    page = max(0, min(page, total_pages - 1))
    start = page * page_size
    return ranked[start:start + page_size], total_pages
