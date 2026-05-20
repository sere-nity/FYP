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

# Module-level lock for FTS rebuild. Required because ReverieServer's
# ThreadPoolExecutor (max_workers=8) runs up to 8 persona.move() calls
# in parallel; each can trigger ensure_fts_fresh, and without coordination
# two threads can both see _fts_dirty=True and race into rebuild_fts_indices,
# causing CREATE_FTS_INDEX to fail with "already exists" on the loser.
_FTS_REBUILD_LOCK = threading.Lock()


# Deterministic UUID5 namespace for V5 entities. Stable across runs so the
# same (group_id, name) always resolves to the same Kuzu UUID.
_V5_NAMESPACE = uuid.UUID('5ee01000-5e01-5e01-5e01-5e01000005e0')


def _group_id(persona_name: str) -> str:
  """Graphiti restricts group_id to [A-Za-z0-9_-] (see helpers.validate_group_id).
  V1 persona names contain spaces ("Klaus Mueller"), so sanitize every name
  used as a group_id. Underscore is a 1-to-1 mapping that keeps names readable
  and avoids collisions in practice."""
  return ''.join(c if c.isalnum() or c in '_-' else '_' for c in persona_name)


def _v5_uuid(group_id: str, name: str) -> str:
  """Deterministic UUID for an entity in a persona's graph partition.
  `group_id` is expected to be already-sanitized (call _group_id first)."""
  return str(uuid.uuid5(_V5_NAMESPACE, f"{group_id}/{name}"))


def _extract_sector_locations(s_mem_tree: dict) -> list[str]:
  """Walk a MemoryTree dict (world > sector > arena > [game_objects]) and
  return the sector-level location names. Sectors are the canonical named
  places ("Hobbs Cafe", "Oak Hill College"); arenas and game objects are
  too fine-grained for the social graph."""
  sectors: list[str] = []
  for _, world_sectors in s_mem_tree.items():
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
    # Filter set for ingest_event; populated by pre_register_personas or
    # set_persona_names (the latter is for the V5-to-V5-fork case where
    # the graph is inherited and pre_register doesn't run).
    self._persona_names: set[str] = set()
    # FTS dirty flag — set by any ingestion, cleared by rebuild. Kuzu
    # 0.11.3 file-backed FTS is not incremental, so search results would
    # miss recently-inserted rows until the indices are rebuilt over
    # current contents. ensure_fts_fresh() lazily rebuilds when needed.
    self._fts_dirty: bool = False
    # Tracks the sim-date of the last community rebuild. Kuzu's
    # remove_communities is unscoped (wipes ALL communities every call),
    # so per-persona builds would clobber each other; we coordinate via
    # this flag so the first revise_identity of each sim-day fires a single
    # global rebuild over all persona partitions.
    self._last_community_build_date = None  # type: ignore
    # Bootstrap flag: the dynamic community-extension on add_episode
    # (update_communities=True) only EXTENDS existing communities. Before
    # any communities exist, dynamic extension has nothing to attach to,
    # so the first non-event ingestion triggers a one-shot build to seed
    # the structure. After that, dynamic extension takes over and midnight
    # rebuilds correct accumulated divergence.
    self._bootstrap_communities_built: bool = False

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
    rows present at creation time. Most callers should use ensure_fts_fresh()
    instead, which only rebuilds when the dirty flag is set."""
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
        # CREATE made idempotent too: under concurrent rebuild attempts
        # (which the lock above should prevent, but belt-and-braces) the
        # loser's CREATE would fail with "already exists" otherwise.
        try:
          await self._graphiti.driver.execute_query(
              f"CALL CREATE_FTS_INDEX('{table}', '{name}', {fields_lit})")
        except Exception as e:
          if 'already exists' not in str(e).lower():
            raise
    self._run(_do())
    self._fts_dirty = False

  def ensure_fts_fresh(self):
    """Rebuild FTS indices only if something has been ingested since the
    last rebuild. Call this before any search that needs to see recent
    ingestions; cheap no-op when nothing has changed.

    Lock-guarded: with ThreadPoolExecutor running 8 personas' move() in
    parallel, two threads can both observe _fts_dirty=True and race into
    rebuild_fts_indices, causing CREATE_FTS_INDEX("already exists") on
    the loser. The lock serialises the dirty check + rebuild so only the
    first thread rebuilds; the rest see the just-cleared flag and skip."""
    with _FTS_REBUILD_LOCK:
      if self._fts_dirty:
        self.rebuild_fts_indices()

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
    self._persona_names = set(personas.keys())

    sector_names = _extract_sector_locations(
        next(iter(personas.values())).s_mem.tree)
    all_persona_names = sorted(personas.keys())
    now = datetime.now(timezone.utc)

    nodes_to_save = []
    for owner_name, owner in personas.items():
      group_id = _group_id(owner_name)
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

  # ── ingestion (Chunk 2) ─────────────────────────────────────────────────

  def set_persona_names(self, names):
    """Tell GraphMemory which names count as 'a persona' for the event
    ingestion filter. ReverieServer calls this whether the graph is fresh
    or inherited, so the filter always knows the cast."""
    self._persona_names = set(names)


  def ingest_event(self, group_id: str, event_node) -> bool:
    """Ingest one perceived event as a self-loop fact-edge in `group_id`'s
    partition. Filter: subject must be a pre-registered persona AND the
    event mustn't be the mechanical "X is idle" pattern.

    Why self-loop: V1 events have shape (agent, is, free-text-activity);
    there is no second entity. We register the agent as both source and
    target and let the fact field carry the description — fully searchable
    via FTS (`edge_name_and_fact` index) + fact_embedding (cosine) +
    valid_at (temporal), but graphically degenerate.

    Returns True if the event was ingested, False if it was filtered out.
    """
    subj = getattr(event_node, 'subject', None)
    if subj not in self._persona_names:
      return False
    if 'idle' in (getattr(event_node, 'embedding_key', '') or ''):
      return False
    try:
      self._run(self._add_event_triplet(_group_id(group_id), event_node))
    except Exception as e:
      print(f"V5 ingest_event error [{group_id}]: {e}", flush=True)
      return False
    self._fts_dirty = True
    return True

  async def _add_event_triplet(self, sanitized_group_id: str, event_node):
    from graphiti_core.edges import EntityEdge
    from graphiti_core.nodes import EntityNode

    src_uuid = _v5_uuid(sanitized_group_id, event_node.subject)
    src = await EntityNode.get_by_uuid(self._graphiti.driver, src_uuid)
    when = getattr(event_node, 'created', None) or datetime.now(timezone.utc)
    edge = EntityEdge(
        source_node_uuid=src_uuid,
        target_node_uuid=src_uuid,                       # self-loop
        name=getattr(event_node, 'predicate', None) or 'is',
        fact=getattr(event_node, 'description', None)
             or getattr(event_node, 'embedding_key', '') or '',
        group_id=sanitized_group_id,
        created_at=when,
        valid_at=when,
    )
    await self._graphiti.add_triplet(src, edge, src)

  def ingest_thought(self, group_id: str, thought_node):
    """Ingest a thought/reflection as a text episode. Graphiti's extraction
    pulls entities/facts from the description and links them into the graph.
    Unconditional — every thought is meaningful enough to ingest."""
    desc = (getattr(thought_node, 'description', None)
            or getattr(thought_node, 'embedding_key', '') or '')
    if not desc:
      return False
    when = getattr(thought_node, 'created', None) or datetime.now(timezone.utc)
    try:
      self._run(self._add_episode(_group_id(group_id), 'thought', desc, when, 'text'))
    except Exception as e:
      print(f"V5 ingest_thought error [{group_id}]: {e}", flush=True)
      return False
    self._fts_dirty = True
    return True

  def ingest_chat(self, group_id: str, transcript: str, when: datetime):
    """Ingest a completed conversation transcript as a message episode.
    Graphiti's extraction earns its cost here — chats are dense, conversational,
    and entity/fact-rich. Called on chat-end, once per conversation per agent."""
    if not transcript:
      return False
    try:
      self._run(self._add_episode(_group_id(group_id), 'chat',
                                   transcript, when, 'message'))
    except Exception as e:
      print(f"V5 ingest_chat error [{group_id}]: {e}", flush=True)
      return False
    self._fts_dirty = True
    return True

  def ingest_scratch_rewrite(self, group_id: str, fields: dict, when: datetime):
    """Ingest a scratch-rewrite (currently / daily_plan_req / etc.) as a JSON
    episode at a new-day boundary. This is where Graphiti's bi-temporal edge
    invalidation does its real work — yesterday's identity facts get t_invalid
    set when today's contradict them."""
    if not fields:
      return False
    import json
    body = json.dumps(fields)
    try:
      self._run(self._add_episode(_group_id(group_id), 'scratch_rewrite',
                                   body, when, 'json'))
    except Exception as e:
      print(f"V5 ingest_scratch_rewrite error [{group_id}]: {e}", flush=True)
      return False
    self._fts_dirty = True
    return True

  async def _add_episode(self, sanitized_group_id, name, body, when, source):
    """Dispatch to graphiti.add_episode with the right EpisodeType.

    Uses update_communities=True for Zep-paper-faithful dynamic community
    extension: each newly-extracted entity gets attached to a neighboring
    community via single-step label propagation, and the community summary
    is updated. This only works with our local patch to graphiti-core
    0.29.0's tuple-unpack bug (see PR #1421 / issue #1396); without that
    patch, the call fails on any episode whose extracted-entity count is
    not exactly 2.

    Bootstraps the community structure on the first non-event ingestion
    so dynamic extension has something to extend (label propagation needs
    pre-existing communities).

    Workaround for the same library: add_episode reads
    self.driver._database to decide whether to clone the driver into a
    different physical database for the given group_id (Neo4j multi-DB
    pattern). Kuzu is single-DB and KuzuDriver doesn't set _database.
    Pre-setting it makes the equality check pass without cloning."""
    from graphiti_core.nodes import EpisodeType
    source_enum = {'message': EpisodeType.message,
                   'text':    EpisodeType.text,
                   'json':    EpisodeType.json}[source]
    self._graphiti.driver._database = sanitized_group_id

    # Ingest the episode FIRST — entities + facts must land in the graph
    # before bootstrap, otherwise label-propagation only sees the
    # pre-registered cast and produces sparse meta-fail communities.
    await self._graphiti.add_episode(
        name=name,
        episode_body=body,
        source_description=f'V5 ingestion ({source})',
        reference_time=when,
        source=source_enum,
        group_id=sanitized_group_id,
        update_communities=True,
    )

    # One-shot bootstrap: now that the first non-event episode has landed,
    # label propagation has enough graph signal to form a meaningful
    # community structure.
    if not self._bootstrap_communities_built:
      try:
        await self._do_build_communities()
        self._bootstrap_communities_built = True
        # Stamp the date so maybe_build_communities doesn't fire a
        # redundant same-day rebuild after this bootstrap.
        bootstrap_day = when.date() if hasattr(when, 'date') else None
        if bootstrap_day is not None:
          self._last_community_build_date = bootstrap_day
      except Exception as e:
        print(f"V5 community bootstrap warn: {e}", flush=True)

  # ── communities (Chunk 4) ───────────────────────────────────────────────

  def maybe_build_communities(self, when):
    """Trigger a global community rebuild if we haven't already today.

    Called from each persona's revise_identity at the new-day boundary;
    the first call of each sim-day actually rebuilds, the rest are no-ops.
    A single global rebuild is required because Kuzu's remove_communities
    is unscoped: per-group_id builds would clobber every other group's
    communities."""
    if when is None:
      return False
    day = when.date() if hasattr(when, 'date') else when
    if day == self._last_community_build_date:
      return False
    self._last_community_build_date = day
    try:
      self._run(self._do_build_communities())
      self._bootstrap_communities_built = True
    except Exception as e:
      print(f"V5 maybe_build_communities warn: {e}", flush=True)
      return False
    return True

  async def _do_build_communities(self):
    group_ids = [_group_id(n) for n in sorted(self._persona_names)]
    if not group_ids:
      return
    # Same _database workaround as ingestion.
    self._graphiti.driver._database = group_ids[0]
    await self._graphiti.build_communities(group_ids=group_ids)

  def get_community_summary(self, group_id: str, top_n: int = 3) -> str:
    """Return a short rendered summary of this persona's top communities,
    suitable for inclusion as an ambient ISS tail. Empty string if no
    communities have been built yet (early sim, or first day before
    revise_identity runs)."""
    try:
      return self._run(self._get_community_summary(_group_id(group_id), top_n))
    except Exception as e:
      print(f"V5 get_community_summary warn: {e}", flush=True)
      return ""

  async def _get_community_summary(self, sanitized_group_id, top_n):
    # Order by member count so singleton/empty communities drop off the
    # top-N. Graphiti's per-community summarisation tends to produce
    # meaningless meta-text ("The summary is empty...") for clusters with
    # one or two members; the populous ones carry the real signal.
    # In Graphiti's CommunityNode, the LLM-generated content lives in
    # `name` (despite the name; see paper Section 2.3) and `summary` is
    # often empty — prefer name, fall back to summary.
    # Pull a wider pool (top_n * 5) of candidates, then filter + rank in
    # Python. Two-tier ranking: prefer multi-member communities first
    # (more meaningful in dense data), then within a tier prefer longer
    # content (better signal in sparse data where everything is a
    # singleton). Drop short meta-fail summaries and any text containing
    # the LLM's "I have nothing to say" templates.
    records, _, _ = await self._graphiti.driver.execute_query(
        "MATCH (c:Community {group_id: $g}) "
        "OPTIONAL MATCH (c)-[:HAS_MEMBER]->(m) "
        "WITH c, count(m) AS members "
        "ORDER BY members DESC LIMIT $pool "
        "RETURN c.name AS name, c.summary AS summary, members",
        g=sanitized_group_id, pool=top_n * 5)
    if not records:
      return ""
    candidates = []
    for r in records:
      name = (r.get('name', '') or '').strip()
      summary = (r.get('summary', '') or '').strip()
      content = summary or name
      if not content or len(content) < 100:
        continue
      low = content.lower()
      if any(p in low for p in (
          'is empty', 'no information', 'no content', 'no summary',
          'contains no', 'without content', 'empty and', 'currently empty')):
        continue
      members = r.get('members', 0) or 0
      candidates.append((members, len(content), content))
    if not candidates:
      return ""
    candidates.sort(key=lambda c: (-c[0], -c[1]))
    return "\n".join(f"- {c[2]}" for c in candidates[:top_n])

  # ── retrieval (Chunk 3) ─────────────────────────────────────────────────

  def search(self, query: str, group_id: str, k: int = 30):
    """Hybrid graph search over a persona's partition.

    Returns the top-k EntityEdges for `query` from the agent's graph
    partition, using EDGE_HYBRID_SEARCH_RRF (cosine over fact_embedding +
    BM25 over fact text, fused with reciprocal-rank fusion). Lazily
    rebuilds FTS first if anything has been ingested since the last
    rebuild — so callers don't need to track freshness."""
    self.ensure_fts_fresh()
    return self._run(self._do_search(_group_id(group_id), query, k))

  async def _do_search(self, sanitized_group_id: str, query: str, k: int):
    # Same _database workaround as ingestion — see _add_episode for why.
    self._graphiti.driver._database = sanitized_group_id
    return await self._graphiti.search(
        query=query,
        group_ids=[sanitized_group_id],
        num_results=k,
    )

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
      # Accept raw persona names; sanitize the same way ingestion does.
      query = "MATCH (n:Entity {group_id: $gid}) RETURN count(n) AS c"
      params = {'gid': _group_id(group_id)}
    records, _, _ = await self._graphiti.driver.execute_query(query, **params)
    return int(records[0]['c']) if records else 0

  # ── lifecycle ───────────────────────────────────────────────────────────

  def close(self):
    """Flush and shut down. Called from ReverieServer.save() / shutdown.
    Refreshes FTS first if anything is dirty so a re-open or follow-on
    inspection sees searchable indices without a manual rebuild."""
    try:
      if self._fts_dirty:
        try: self.rebuild_fts_indices()
        except Exception as e: print(f"V5 close: FTS rebuild warn: {e}", flush=True)
      self._run(self._graphiti.close())
    finally:
      self._loop.call_soon_threadsafe(self._loop.stop)
      self._thread.join(timeout=5.0)
