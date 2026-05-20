"""
File: graph_memory.py
Description: V5 (Zep / Graphiti port) — the per-sim knowledge-graph memory.

One GraphMemory instance per ReverieServer, shared by all personas. Each
persona's content lives in its own `group_id = persona.name` partition so
subjective views stay isolated: Maria's "Klaus Mueller" entity is different
from Isabella's "Klaus Mueller" entity. Cross-agent entity-resolution
sharing was rejected because Graphiti auto-manages `Entity.summary` from
surrounding edges — a shared node would leak each agent's view of the same
person into every other agent's retrieval surface.

Backed by Kuzu (embedded; no server) at {sim_folder}/graph.kuzu/. The DB
file is the only new persisted artifact V5 adds; V1's a_mem / s_mem /
scratch remain unchanged.

Chunk 1 scope: open/create the DB, build indices, pre-register the cast
(self + 24 others + sector locations) per persona. No ingestion, no
retrieval, no community detection — those land in Chunks 2-4.
"""
import asyncio
import os
import threading
import uuid
from datetime import datetime, timezone


# Deterministic UUID5 namespace for V5 entities. Stable across runs so the
# same (group_id, name) always resolves to the same Kuzu UUID.
_V5_NAMESPACE = uuid.UUID('5ee01000-5e01-5e01-5e01-5e01000005e0')


def _v5_uuid(group_id: str, name: str) -> str:
  """Deterministic UUID for an entity in a persona's graph partition."""
  return str(uuid.uuid5(_V5_NAMESPACE, f"{group_id}/{name}"))


def _extract_sector_locations(s_mem_tree: dict) -> list[str]:
  """Walk a MemoryTree dict (world > sector > arena > [game_objects]) and
  return the sector-level location names. Sectors are the canonical named
  places ("Hobbs Cafe", "Oak Hill College"); arenas and game objects are
  too fine-grained for the social graph."""
  sectors: list[str] = []
  for world, world_sectors in s_mem_tree.items():
    if not isinstance(world_sectors, dict):
      continue
    for sector_name in world_sectors.keys():
      sectors.append(sector_name)
  return sectors


class GraphMemory:
  """V5: per-sim Graphiti instance over a Kuzu DB.

  Owns a long-lived asyncio event loop in a background thread so V1's
  synchronous reverie loop can drive Graphiti's async API without thrashing
  loops at every ingestion / retrieval site.
  """

  def __init__(self, sim_folder: str):
    """Open or create graph.kuzu at sim_folder. Builds indices on first open
    (a fresh DB has no schema; Kuzu's setup_schema runs inside KuzuDriver)."""
    # V1 keeps the OpenAI API key as a Python constant in utils.py rather
    # than in the environment. Lift it into OPENAI_API_KEY so Graphiti's
    # default OpenAIClient / OpenAIEmbedder can pick it up.
    from utils import openai_api_key
    os.environ.setdefault('OPENAI_API_KEY', openai_api_key)

    # Lazy imports so the rest of the codebase still imports if graphiti is
    # not installed (defensive — install is required for use).
    from graphiti_core import Graphiti
    from graphiti_core.driver.kuzu_driver import KuzuDriver
    from graphiti_core.embedder.openai import OpenAIEmbedder
    from graphiti_core.llm_client.openai_client import OpenAIClient

    self.sim_folder = sim_folder
    self.db_path = os.path.join(sim_folder, 'graph.kuzu')

    # Background event loop so sync callers can do `self._run(coro)` and
    # block until completion. One loop, reused for every Graphiti call.
    self._loop = asyncio.new_event_loop()
    self._thread = threading.Thread(target=self._loop.run_forever,
                                    name='GraphMemoryLoop', daemon=True)
    self._thread.start()

    driver = KuzuDriver(db=self.db_path)
    self._graphiti = Graphiti(
        graph_driver=driver,
        llm_client=OpenAIClient(),
        embedder=OpenAIEmbedder(),
    )

    # Idempotent — Kuzu's range-index list is empty, only FTS indices get
    # built; safe to re-run on an existing DB.
    self._run(self._graphiti.build_indices_and_constraints())
    # Note: FTS indices are NOT built here. Kuzu 0.11.3 file-backed FTS is
    # not incremental — an index created on an empty table does not pick
    # up later inserts. They are (re)built by rebuild_fts_indices() after
    # content is inserted (end of pre_register_personas, and again after
    # each ingestion batch in later chunks).

  # The 4 FTS indices Graphiti's hybrid retrieval (BM25 leg) depends on.
  _FTS_INDICES = [
      ("Episodic",       "episode_content",        ["content", "source", "source_description"]),
      ("Entity",         "node_name_and_summary",  ["name", "summary"]),
      ("Community",      "community_name",         ["name"]),
      ("RelatesToNode_", "edge_name_and_fact",     ["name", "fact"]),
  ]

  def rebuild_fts_indices(self):
    """Drop and recreate the 4 FTS indices over current table contents.

    Kuzu 0.11.3 file-backed FTS doesn't auto-refresh — an index only sees
    rows that were present at creation time. Callers must invoke this
    after any content insertion they want to be searchable: at the end of
    pre_register_personas (Chunk 1) and after each ingestion batch
    (Chunk 2 onwards).
    """
    async def _do():
      for table, name, fields in self._FTS_INDICES:
        fields_lit = "[" + ", ".join(f"'{f}'" for f in fields) + "]"
        # DROP first so we get a fresh index over the current contents;
        # swallow if it doesn't yet exist.
        try:
          await self._graphiti.driver.execute_query(
              f"CALL DROP_FTS_INDEX('{table}', '{name}')")
        except Exception:
          pass
        await self._graphiti.driver.execute_query(
            f"CALL CREATE_FTS_INDEX('{table}', '{name}', {fields_lit})")
    self._run(_do())

  # ── async/sync bridge ────────────────────────────────────────────────────

  def _run(self, coro):
    """Run a coroutine on the background loop, blocking the caller until it
    completes. Caller stays sync; Graphiti stays async."""
    future = asyncio.run_coroutine_threadsafe(coro, self._loop)
    return future.result()

  # ── pre-registration (Chunk 1) ──────────────────────────────────────────

  def pre_register_personas(self, personas: dict):
    """For each persona, create their identity-set as Entity rows in their
    own group_id partition:
      - self entity (labelled Persona, Self)
      - one entity per other persona (labelled Persona)
      - one entity per sector-level location (labelled Location)

    Per-persona partitioning preserves subjective views — Maria's "Klaus"
    node is distinct from Isabella's "Klaus" node, so their Entity.summary
    fields don't leak across agents during retrieval."""
    if not personas:
      return

    sector_names = _extract_sector_locations(
        next(iter(personas.values())).s_mem.tree)
    all_persona_names = sorted(personas.keys())
    now = datetime.now(timezone.utc)

    nodes_to_save = []
    for owner_name, owner in personas.items():
      group_id = owner_name
      s = owner.scratch
      self_summary = (f"{s.age}-year-old. Innate traits: {s.innate}. "
                      f"Learned traits: {s.learned}")
      nodes_to_save.append(self._make_entity(
          group_id, owner_name, self_summary,
          ['Entity', 'Persona', 'Self'], now))
      for other_name in all_persona_names:
        if other_name == owner_name:
          continue
        nodes_to_save.append(self._make_entity(
            group_id, other_name, '',
            ['Entity', 'Persona'], now))
      for sector_name in sector_names:
        nodes_to_save.append(self._make_entity(
            group_id, sector_name, '',
            ['Entity', 'Location'], now))

    self._run(self._embed_and_save(nodes_to_save))
    self.rebuild_fts_indices()

  def _make_entity(self, group_id: str, name: str, summary: str,
                   labels: list[str], created_at: datetime):
    """Construct an EntityNode with our deterministic UUID and labels."""
    from graphiti_core.nodes import EntityNode
    return EntityNode(
        uuid=_v5_uuid(group_id, name),
        name=name,
        group_id=group_id,
        labels=labels,
        summary=summary,
        created_at=created_at,
    )

  async def _embed_and_save(self, nodes):
    """Embed names in parallel, then persist each node."""
    await asyncio.gather(
        *(n.generate_name_embedding(self._graphiti.embedder) for n in nodes))
    for n in nodes:
      await n.save(self._graphiti.driver)

  # ── diagnostics ─────────────────────────────────────────────────────────

  def count_entities(self, group_id: str | None = None) -> int:
    """Count Entity rows, optionally filtered by group_id. Used by the
    Chunk 1 smoke; not part of the cognitive API."""
    return self._run(self._count_entities(group_id))

  async def _count_entities(self, group_id: str | None) -> int:
    if group_id is None:
      query = "MATCH (n:Entity) RETURN count(n) AS c"
      params: dict = {}
    else:
      query = "MATCH (n:Entity {group_id: $gid}) RETURN count(n) AS c"
      params = {'gid': group_id}
    records, _, _ = await self._graphiti.driver.execute_query(query, **params)
    return int(records[0]['c']) if records else 0

  # ── lifecycle ───────────────────────────────────────────────────────────

  def close(self):
    """Flush and shut down. Called from ReverieServer.save() / shutdown."""
    try:
      self._run(self._graphiti.close())
    finally:
      self._loop.call_soon_threadsafe(self._loop.stop)
      self._thread.join(timeout=5.0)
