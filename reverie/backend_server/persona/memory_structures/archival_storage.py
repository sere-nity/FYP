"""
File: archival_storage.py
Description: V4 (MemGPT / Letta port) — archival storage.

MemGPT (Sections 2.1 / 2.3): archival storage is a read/write database of
arbitrary-length text objects held in external context. Unlike recall storage
(automatic — captures the raw transcript), archival storage holds *distilled,
curated* knowledge. Letta's equivalent tools are archival_memory_insert /
archival_memory_search (letta/functions/function_sets/base.py:163-244).

V4 port (Design B — raw vs distilled split): archival storage is the agent's
*distilled self-knowledge* — its reflections. It is a view over V1's
associative-memory thought sequence:

    archival  =  a_mem.seq_thought

V1's reflection cycle already populates seq_thought automatically, so archival
is not empty at start — it accumulates the agent's reflective conclusions.
Chunk 2 adds an `archival_insert` agent tool: deliberate commits route through
a_mem.add_thought(), becoming thought nodes, so they land in this same view
and persist via AssociativeMemory.save().

Rationale for reflections-as-archival: archival is curated/distilled, recall
is raw transcript. A person's reflections on experience are distilled, and
(arguably) constitutive of who they are — so they belong in the curated tier,
not the raw transcript. Events + chats (raw) live in recall_storage.

Search ranking: embedding cosine similarity (relevance-only), faithful to
V1's new_retrieve.extract_relevance. See V4_PORT_PLAN.md.

Chunk 1 scope: read interface (embedding-similarity search).
archival_insert arrives Chunk 2.
"""

from numpy import dot
from numpy.linalg import norm


DEFAULT_SEARCH_LIMIT = 5


def _cos_sim(a, b):
  """Cosine similarity between two embedding vectors."""
  return dot(a, b) / (norm(a) * norm(b))


class ArchivalStorage:
  """Searchable long-term store over the agent's reflections (seq_thought)."""

  def __init__(self, a_mem):
    # Reference (not copy) to the persona's AssociativeMemory.
    self._a_mem = a_mem

  @property
  def all_nodes(self):
    """All reflection ConceptNodes. seq_thought is prepend-ordered, so this
    is most-recent-first."""
    return self._a_mem.seq_thought

  def count(self):
    return len(self._a_mem.seq_thought)

  def search(self, query, limit=DEFAULT_SEARCH_LIMIT):
    """Embedding-similarity search over reflections, capped at `limit`.

    Mirrors MemGPT's archival_memory_search. Ranking is embedding cosine
    similarity — the relevance term of V1's new_retrieve, exposed as a
    stand-alone query. Returns a list of ConceptNode, most-relevant-first.

    Chunk 1 provides the read path; archival_memory_insert (deliberate
    commitment) arrives in Chunk 2.
    """
    candidates = list(self._a_mem.seq_thought)
    if not query or not candidates:
      return []
    # Lazy import — see recall_storage.py for rationale.
    from persona.prompt_template.gpt_structure import get_embedding
    query_emb = get_embedding(query)
    scored = []
    for n in candidates:
      node_emb = self._a_mem.embeddings.get(n.embedding_key)
      if node_emb is None:
        continue  # node with no persisted embedding — skip defensively
      scored.append((_cos_sim(node_emb, query_emb), n))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [n for _, n in scored[:limit]]
