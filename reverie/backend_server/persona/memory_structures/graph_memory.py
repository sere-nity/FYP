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

Backed by Neo4j 5.x (server, default localhost:7687). Originally backed by
Kuzu, but Kuzu 0.11.3 hit two distinct native-crash bugs in its storage
layer under sustained writes on macOS (SparseFrontier BFS race and a
NodeTable::initScanState wild-pointer dereference); upstream master had
been dormant for 7+ months at that point, so the backend was swapped to
graphiti's reference Neo4j driver. The Neo4j DB is shared across sims and
must be cleared (clear_graph()) when starting a fresh run.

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
# same (group_id, name) always resolves to the same entity UUID.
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
  """V5: per-sim Graphiti instance over Neo4j.

  Owns a long-lived asyncio event loop in a background thread so V1's
  synchronous reverie loop can drive Graphiti's async API without thrashing
  loops at every ingestion / retrieval site.
  """

  def __init__(self, sim_folder: str):
    """Connect to the Neo4j server (uri/user/password from env, with sane
    localhost defaults) and build graphiti's range + fulltext indices.

    `sim_folder` is retained for symmetry with V1's other memory structures
    but the graph state itself lives in Neo4j, not in the sim folder.
    Callers that want a clean DB for a fresh sim should call clear_graph()
    after construction."""
    # V1 keeps the OpenAI API key as a Python constant in utils.py rather
    # than in the environment. Lift it into OPENAI_API_KEY so Graphiti's
    # default OpenAIClient / OpenAIEmbedder can pick it up.
    from utils import openai_api_key
    os.environ.setdefault('OPENAI_API_KEY', openai_api_key)

    # Lazy imports so the rest of the codebase still imports if graphiti is
    # not installed (defensive — install is required for use).
    from graphiti_core import Graphiti
    from graphiti_core.driver.neo4j_driver import Neo4jDriver
    from graphiti_core.embedder.openai import OpenAIEmbedder
    from graphiti_core.llm_client.openai_client import OpenAIClient
    from openai import AsyncOpenAI
    import httpx

    self.sim_folder = sim_folder

    # Background event loop so sync callers can do `self._run(coro)` and
    # block until completion. One loop, reused for every Graphiti call.
    self._loop = asyncio.new_event_loop()
    self._thread = threading.Thread(target=self._loop.run_forever,
                                    name='GraphMemoryLoop', daemon=True)
    self._thread.start()

    uri = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
    user = os.environ.get('NEO4J_USER', 'neo4j')
    password = os.environ.get('NEO4J_PASSWORD', 'v5password')
    driver = Neo4jDriver(uri=uri, user=user, password=password)

    # CRITICAL: explicit HTTP timeouts on the OpenAI client. graphiti opens
    # Neo4j transactions and awaits LLM calls inside them; a single hung
    # call (occasional TCP-level stall, no socket-level timeout from openai
    # client defaults) leaves the transaction open indefinitely, queueing
    # every subsequent V5 coro behind it. With timeouts, hung calls fail
    # cleanly after 60s, graphiti's tenacity retries, and the deadlock
    # window closes. Without this, max_workers=8 in reverie hangs on the
    # first stuck OpenAI request.
    _llm_timeout = httpx.Timeout(connect=10.0, read=60.0,
                                 write=10.0, pool=60.0)
    _shared_openai = AsyncOpenAI(timeout=_llm_timeout, max_retries=3)
    self._graphiti = Graphiti(
        graph_driver=driver,
        llm_client=OpenAIClient(client=_shared_openai),
        embedder=OpenAIEmbedder(client=_shared_openai),
    )
    # Filter set for ingest_event; populated by pre_register_personas or
    # set_persona_names (the latter is for the V5-to-V5-fork case where
    # the graph is inherited and pre_register doesn't run).
    self._persona_names: set[str] = set()
    # Tracks the sim-time of the last community rebuild. Graphiti's
    # remove_communities is unscoped (wipes ALL communities every call),
    # so per-persona builds would clobber each other; we coordinate via
    # this timestamp + lock so only one move() per rebuild interval
    # actually fires the global rebuild, the rest are no-ops.
    self._last_community_build_time = None  # type: ignore
    self._community_build_lock = threading.Lock()

    # Build range + fulltext indices. Idempotent — graphiti uses
    # CREATE INDEX IF NOT EXISTS. Neo4j fulltext is incremental, so once
    # the indices exist they stay current as writes land — no manual
    # rebuild required (unlike Kuzu 0.11.3 file-backed FTS which we used
    # to ship).
    self._run(self._graphiti.build_indices_and_constraints())

  def clear_graph(self):
    """Wipe every node and relationship from the Neo4j DB. Use this before
    starting a fresh sim — graphiti's Neo4j is server-side and shared
    across sims, so leftover state from a previous run would leak in."""
    async def _do():
      await self._graphiti.driver.execute_query("MATCH (n) DETACH DELETE n")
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
    fields don't leak across agents during retrieval.

    Clears the Neo4j DB first. graphiti's Neo4j is server-side and shared
    across sims; without this, leftover state from a previous run (smoke
    probes, earlier macro attempts) would leak in. This branch only fires
    on a fresh fork, so V5-to-V5 checkpoint continuations are unaffected."""
    if not personas:
      return
    self.clear_graph()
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

  # V1 reflect emits a fail-safe thought {"this is blank": "node_1"} when
  # thought generation yields nothing, and get_embedding substitutes empty
  # text with the literal "this is blank". Either way these are content-free
  # placeholders — skip them so graphiti doesn't run entity extraction on junk.
  _JUNK_THOUGHTS = {'this is blank', ''}

  def ingest_thought(self, group_id: str, thought_node):
    """Ingest a thought/reflection as a text episode. Graphiti's extraction
    pulls entities/facts from the description and links them into the graph.
    Skips V1's empty-thought fail-safe placeholders."""
    desc = (getattr(thought_node, 'description', None)
            or getattr(thought_node, 'embedding_key', '') or '')
    if desc.strip().lower() in self._JUNK_THOUGHTS:
      return False
    when = getattr(thought_node, 'created', None) or datetime.now(timezone.utc)
    try:
      self._run(self._add_episode(_group_id(group_id), 'thought', desc, when, 'text'))
    except Exception as e:
      print(f"V5 ingest_thought error [{group_id}]: {e}", flush=True)
      return False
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

    Note on graphiti's multi-DB cloning: add_episode compares group_id to
    self.driver._database and, if they differ, calls driver.clone(database=
    group_id) to retarget. Neo4jDriver inherits the base clone() which is
    a no-op (`return self`), so all groups end up writing to the default
    `neo4j` database with partitioning via the group_id property on
    nodes/edges. No workaround required here."""
    from graphiti_core.nodes import EpisodeType
    source_enum = {'message': EpisodeType.message,
                   'text':    EpisodeType.text,
                   'json':    EpisodeType.json}[source]

    await self._graphiti.add_episode(
        name=name,
        episode_body=body,
        source_description=f'V5 ingestion ({source})',
        reference_time=when,
        source=source_enum,
        group_id=sanitized_group_id,
        update_communities=True,
    )
    # Note: no community bootstrap here. On day 1, the graph is mostly
    # disconnected pre-registered cast nodes — bootstrapping would create
    # ~800 singleton communities (one LLM call each to summarise), taking
    # ~60-90 min of invisible startup work. The first community build
    # fires at the day-1 → day-2 midnight rebuild via maybe_build_communities,
    # by which point the graph has real edges from a day of interactions
    # and the resulting communities are meaningful, not singletons.
    # Trade-off: day-1 personas have no Social context tail in their ISS,
    # which is honest — they don't know each other yet beyond pre-reg.

  # ── communities (Chunk 4) ───────────────────────────────────────────────

  # Periodic global community rebuild interval, in sim-hours. Zep paper §2.3
  # describes communities as maintained via dynamic extension + periodic
  # full rebuilds for drift correction. Dynamic extension only ATTACHES new
  # entities — it never merges or splits clusters — so the rebuild interval
  # bounds drift. First run used 12h; observed per-rebuild cost was modest
  # (~1000 communities, minutes wall-clock), so tightened to 6h. For an
  # 8,640-step sim-day this gives 4 rebuilds/day: ~06:00, 12:00, 18:00, 00:00.
  COMMUNITY_REBUILD_INTERVAL_HOURS = 6

  def maybe_build_communities(self, when):
    """Trigger a global community rebuild if more than COMMUNITY_REBUILD_
    INTERVAL_HOURS of sim time have passed since the last one. Safe to call
    from every persona's move(); the lock-guarded check-and-set means only
    the first call past the threshold actually rebuilds — the rest are
    no-ops once they see the updated timestamp.

    A single global rebuild is required because graphiti's
    remove_communities is unscoped: per-group_id builds would clobber
    every other group's communities."""
    if when is None:
      return False
    with self._community_build_lock:
      if self._last_community_build_time is None:
        # First call ever: seed the clock, do NOT build. The graph at
        # sim start is just the disconnected pre-registered cast —
        # building now produces ~825 singleton communities (one LLM
        # summary each) and reintroduces the bootstrap problem. First
        # real rebuild fires one full interval later (≈ sim noon).
        self._last_community_build_time = when
        return False
      elapsed_h = (when - self._last_community_build_time).total_seconds() / 3600
      if elapsed_h < self.COMMUNITY_REBUILD_INTERVAL_HOURS:
        return False
      self._last_community_build_time = when
    try:
      self._run(self._do_build_communities())
    except Exception as e:
      print(f"V5 maybe_build_communities warn: {e}", flush=True)
      return False
    return True

  async def _do_build_communities(self):
    import time
    group_ids = [_group_id(n) for n in sorted(self._persona_names)]
    if not group_ids:
      return
    print(f"[V5] build_communities starting over {len(group_ids)} "
          f"partitions — this is legitimately slow, watch for completion log",
          flush=True)
    t0 = time.perf_counter()
    nodes, edges = await self._graphiti.build_communities(group_ids=group_ids)
    print(f"[V5] build_communities done in {time.perf_counter()-t0:.1f}s "
          f"({len(nodes)} community nodes, {len(edges)} membership edges)",
          flush=True)

  def get_community_summary(self, group_id: str, top_n: int = 3) -> str:
    """Return a short rendered summary of this persona's top communities,
    suitable for inclusion as an ambient ISS tail.

    Two-tier fallback strategy:
      1. Community summary (preferred): meaningful once midnight rebuild
         has produced multi-member communities from a day of interaction.
      2. Recent facts (fallback): on day 1 — and any time the community
         path yields nothing — render the top-N most recent fact edges
         in this persona's partition directly. Sparse-graph-friendly,
         no LLM, single cheap Cypher.

    Without this fallback, day 1 personas (before any midnight rebuild)
    would have no graph-derived ISS context at all, reducing V5 to V1
    for the first sim-day. The recent-facts path keeps graph-derived
    coupling active from the very first ingestion."""
    sanitized = _group_id(group_id)
    try:
      summary = self._run(self._get_community_summary(sanitized, top_n))
      if summary:
        return summary
      return self._run(self._get_recent_facts(sanitized, top_n))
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

  async def _get_recent_facts(self, sanitized_group_id, top_n):
    """Sparse-graph fallback for the ISS ambient tail. Surfaces the
    persona's most recent fact edges directly, deduped by fact text so a
    persona repeatedly thinking about the same thing doesn't crowd out
    other content. Cheap (single indexed Cypher, no LLM)."""
    records, _, _ = await self._graphiti.driver.execute_query(
        "MATCH (:Entity {group_id: $g})-[e:RELATES_TO {group_id: $g}]->(:Entity) "
        "WHERE e.fact IS NOT NULL AND e.fact <> '' "
        "RETURN e.fact AS fact, e.created_at AS t "
        "ORDER BY t DESC LIMIT $pool",
        g=sanitized_group_id, pool=top_n * 4)
    if not records:
      return ""
    seen: set = set()
    facts: list = []
    for r in records:
      fact = (r.get('fact', '') or '').strip()
      if not fact or fact in seen:
        continue
      seen.add(fact)
      facts.append(fact)
      if len(facts) >= top_n:
        break
    if not facts:
      return ""
    return "\n".join(f"- {f}" for f in facts)

  # ── retrieval (Chunk 3) ─────────────────────────────────────────────────

  def search(self, query: str, group_id: str, k: int = 30):
    """Hybrid graph search over a persona's partition.

    Returns the top-k EntityEdges for `query` from the agent's graph
    partition, using EDGE_HYBRID_SEARCH_RRF (cosine over fact_embedding +
    BM25 over fact text, fused with reciprocal-rank fusion). Neo4j
    fulltext is incremental, so recent ingestions are visible without
    any explicit refresh."""
    return self._run(self._do_search(_group_id(group_id), query, k))

  async def _do_search(self, sanitized_group_id: str, query: str, k: int):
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
    Closes the Neo4j connection; index state is server-side and persists."""
    try:
      self._run(self._graphiti.close())
    finally:
      self._loop.call_soon_threadsafe(self._loop.stop)
      self._thread.join(timeout=5.0)
