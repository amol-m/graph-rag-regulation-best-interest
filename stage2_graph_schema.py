"""
Stage 2 — Neo4j Graph Schema + Entity Extraction
Graph RAG: Reg BI + FINRA 2111 Regulatory Cross-Reference System

What this stage does:
  1. Connects to Neo4j and creates constraints + vector index
  2. Loads the Stage 1 corpus JSON
  3. Commits Document and Chunk nodes
  4. Wires NEXT edges (sequential chunk chain per document)
  5. Wires REFERENCES edges from pre-seeded cross_refs (zero LLM cost)
  6. Runs LLM entity extraction on each chunk via LLMGraphTransformer
  7. Commits extracted entities (RegulatoryRule, Obligation, Definition,
     Institution, Threshold) and their edges into the graph
  8. Generates embeddings and loads them into the Neo4j vector index
  9. Prints a validation summary

Prerequisites:
  pip install langchain langchain-neo4j langchain-openai neo4j python-dotenv

Environment variables (create a .env file):
  NEO4J_URI=bolt://localhost:7687
  NEO4J_USER=neo4j
  NEO4J_PASSWORD=your_password
  OPENAI_API_KEY=your_openai_key        # or use Azure OpenAI — see bottom

Neo4j setup (Docker — quickest):
  docker run -d --name neo4j-regbi \\
    -p 7474:7474 -p 7687:7687 \\
    -e NEO4J_AUTH=neo4j/your_password \\
    -e NEO4J_PLUGINS='["apoc","graph-data-science"]' \\
    neo4j:5.18
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

TMP = Path(tempfile.gettempdir())


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "your_password")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# How many chunks to extract entities from per batch
# Lower this if you hit OpenAI rate limits
EXTRACTION_BATCH_SIZE = 20

# Skip entity extraction for chunks under this word count
# (headers, short references — not worth LLM cost)
MIN_WORDS_FOR_EXTRACTION = 40

# Vector index name — used in Stage 4 retrieval
VECTOR_INDEX_NAME = "chunk_embeddings"
VECTOR_DIMENSIONS = 1536   # text-embedding-3-small


# ─────────────────────────────────────────────────────────────────────────────
# Neo4j schema setup
# ─────────────────────────────────────────────────────────────────────────────

SCHEMA_QUERIES = [
    # ── Uniqueness constraints (also create indexes) ──────────────────────
    "CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
    "CREATE CONSTRAINT rule_id IF NOT EXISTS FOR (r:RegulatoryRule) REQUIRE r.rule_id IS UNIQUE",
    "CREATE CONSTRAINT obligation_id IF NOT EXISTS FOR (o:Obligation) REQUIRE o.obligation_id IS UNIQUE",
    "CREATE CONSTRAINT definition_id IF NOT EXISTS FOR (d:Definition) REQUIRE d.definition_id IS UNIQUE",
    "CREATE CONSTRAINT institution_id IF NOT EXISTS FOR (i:Institution) REQUIRE i.institution_id IS UNIQUE",
    "CREATE CONSTRAINT threshold_id IF NOT EXISTS FOR (t:Threshold) REQUIRE t.threshold_id IS UNIQUE",

    # ── Standard indexes for frequent lookups ─────────────────────────────
    "CREATE INDEX chunk_doc_id IF NOT EXISTS FOR (c:Chunk) ON (c.doc_id)",
    "CREATE INDEX chunk_section IF NOT EXISTS FOR (c:Chunk) ON (c.section_id)",
    "CREATE INDEX rule_number IF NOT EXISTS FOR (r:RegulatoryRule) ON (r.rule_number)",
    "CREATE INDEX obligation_type IF NOT EXISTS FOR (o:Obligation) ON (o.obligation_type)",
]

CREATE_VECTOR_INDEX = """
CREATE VECTOR INDEX {name} IF NOT EXISTS
FOR (c:Chunk) ON (c.embedding)
OPTIONS {{
  indexConfig: {{
    `vector.dimensions`: {dims},
    `vector.similarity_function`: 'cosine'
  }}
}}
""".format(name=VECTOR_INDEX_NAME, dims=VECTOR_DIMENSIONS)


# ─────────────────────────────────────────────────────────────────────────────
# Entity extraction prompt  — the most important design decision in Stage 2
# ─────────────────────────────────────────────────────────────────────────────
#
# This prompt tells the LLM exactly what to extract from each regulatory chunk.
# It is deliberately narrow — we want precision over recall.
# Better to miss a mention than to hallucinate a relationship.
#
# Node types the LLM may create:
#   RegulatoryRule  — a named rule or regulation (Reg BI, Rule 2111, Form CRS)
#   Obligation      — a specific duty imposed by a rule (Care Obligation)
#   Definition      — a defined term and its meaning (Retail Customer, Recommendation)
#   Institution     — a covered entity type (Broker-Dealer, RIA, MSB)
#   Threshold       — a quantitative trigger or limit ($1000, 3 business days)
#
# Relationship types the LLM may create:
#   REFERENCES      — rule cites another rule
#   HAS_OBLIGATION  — rule imposes an obligation
#   SUPERSEDES      — rule replaces or raises standard of another rule
#   APPLIES_TO      — rule/obligation applies to an institution type
#   DEFINES         — chunk/rule defines a term
#   TRIGGERS        — obligation activates at a threshold
#   CONFLICTS_WITH  — two rules or obligations are in tension

EXTRACTION_SYSTEM_PROMPT = """
You are a regulatory knowledge graph extraction assistant specialising in
US financial regulation, specifically Regulation Best Interest (Reg BI),
FINRA Rules 2111 and 2330, and Form CRS.

Your task: extract named entities and relationships from the regulatory text
provided. Be precise and conservative — only extract what is explicitly stated.
Do not infer or hallucinate relationships.

ENTITY TYPES (extract only these):
- RegulatoryRule: a named regulation, rule, or statute
    Properties: rule_id (e.g. "reg_bi", "finra_2111"), name (full name),
                rule_number (e.g. "15l-1", "2111"), regulator ("SEC" or "FINRA"),
                cfr_cite (e.g. "17 CFR 240.15l-1")
- Obligation: a specific duty or requirement imposed on a regulated entity
    Properties: obligation_id (slug), name (short label), obligation_type
                (one of: disclosure, care, conflict_of_interest, compliance,
                suitability, supervision, training),
                standard ("best_interest" or "suitability" or "reasonable_basis")
- Definition: a defined term and its regulatory meaning
    Properties: definition_id (slug of term), term (the defined word/phrase),
                definition_text (the regulatory definition, max 100 words)
- Institution: a type of regulated entity or person
    Properties: institution_id (slug), institution_type (e.g. "broker_dealer",
                "investment_adviser", "retail_customer", "registered_rep"),
                description (one sentence)
- Threshold: a quantitative trigger, limit, or timeframe
    Properties: threshold_id (slug), value (the number), unit (dollars, days, percent),
                condition (what triggers this threshold)

RELATIONSHIP TYPES (extract only these, with exact spelling):
- REFERENCES: (RegulatoryRule)-[:REFERENCES]->(RegulatoryRule)
- HAS_OBLIGATION: (RegulatoryRule)-[:HAS_OBLIGATION]->(Obligation)
- SUPERSEDES: (RegulatoryRule)-[:SUPERSEDES {context: "..."}]->(RegulatoryRule)
- APPLIES_TO: (RegulatoryRule|Obligation)-[:APPLIES_TO]->(Institution)
- DEFINES: (RegulatoryRule)-[:DEFINES]->(Definition)
- TRIGGERS: (Obligation)-[:TRIGGERS {condition: "..."}]->(Threshold)
- CONFLICTS_WITH: (Obligation|RegulatoryRule)-[:CONFLICTS_WITH {note: "..."}]->(Obligation|RegulatoryRule)

RULES:
1. Only extract entities and relationships explicitly present in the text.
2. Use consistent IDs: snake_case, lowercase (e.g. "care_obligation", "retail_customer").
3. If the same entity appears in multiple chunks, use the SAME id so Neo4j
   merges them into one node (MERGE behaviour).
4. Do not extract generic legal terms as entities (e.g. "person", "firm" alone).
5. Threshold values must include a unit — never extract a bare number.
6. Return valid JSON only, no markdown, no explanation.

OUTPUT FORMAT:
{
  "nodes": [
    {"label": "RegulatoryRule", "properties": {"rule_id": "...", "name": "...", ...}},
    ...
  ],
  "relationships": [
    {"type": "HAS_OBLIGATION", "from_label": "RegulatoryRule", "from_id_key": "rule_id",
     "from_id_val": "...", "to_label": "Obligation", "to_id_key": "obligation_id",
     "to_id_val": "...", "properties": {}},
    ...
  ]
}
"""

EXTRACTION_USER_TEMPLATE = """
Extract regulatory entities and relationships from this text.
Source document: {doc_title}
Section: {section_id}

TEXT:
{text}
"""


# ─────────────────────────────────────────────────────────────────────────────
# Neo4j driver wrapper
# ─────────────────────────────────────────────────────────────────────────────

class Neo4jConnection:
    def __init__(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        log.info("Connected to Neo4j at %s", uri)

    def query(self, cypher: str, params: dict | None = None) -> list:
        with self._driver.session() as session:
            result = session.run(cypher, params or {})
            return [dict(r) for r in result]

    def close(self):
        self._driver.close()


# ─────────────────────────────────────────────────────────────────────────────
# Schema initialisation
# ─────────────────────────────────────────────────────────────────────────────

def init_schema(conn: Neo4jConnection) -> None:
    log.info("Initialising Neo4j schema …")
    for q in SCHEMA_QUERIES:
        try:
            conn.query(q)
        except Exception as exc:
            log.warning("Schema query skipped (already exists?): %s", exc)
    try:
        conn.query(CREATE_VECTOR_INDEX)
        log.info("Vector index '%s' ready", VECTOR_INDEX_NAME)
    except Exception as exc:
        log.warning("Vector index creation: %s", exc)


# ─────────────────────────────────────────────────────────────────────────────
# Document + Chunk node creation
# ─────────────────────────────────────────────────────────────────────────────

def commit_documents_and_chunks(conn: Neo4jConnection, chunks: list[dict]) -> None:
    """
    MERGE Document nodes and CREATE Chunk nodes.
    Uses batched Cypher UNWIND for performance.
    """
    # Collect unique documents
    docs = {}
    for c in chunks:
        did = c["doc_id"]
        if did not in docs:
            docs[did] = {
                "id":        did,
                "title":     c["doc_title"],
                "regulator": c["regulator"],
                "cfr_title": c.get("cfr_title", ""),
            }

    # Commit Document nodes
    conn.query("""
        UNWIND $docs AS d
        MERGE (doc:Document {id: d.id})
        SET doc.title     = d.title,
            doc.regulator = d.regulator,
            doc.cfr_title = d.cfr_title
    """, {"docs": list(docs.values())})
    log.info("Committed %d Document nodes", len(docs))

    # Commit Chunk nodes in batches
    batch_size = 200
    total = 0
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i: i + batch_size]
        params = [
            {
                "chunk_id":    c["chunk_id"],
                "doc_id":      c["doc_id"],
                "section_id":  c["section_id"],
                "text":        c["text"],
                "seq":         c["seq"],
                "source_url":  c["source_url"],
                "rule_number": c.get("rule_number", ""),
                "product_type":c.get("product_type", ""),
                "is_footnote": c.get("is_footnote", False),
                "is_definition":c.get("is_definition", False),
                "cross_refs":  c.get("cross_refs", []),
            }
            for c in batch
        ]
        conn.query("""
            UNWIND $chunks AS c
            MERGE (ch:Chunk {chunk_id: c.chunk_id})
            SET ch.doc_id       = c.doc_id,
                ch.section_id   = c.section_id,
                ch.text         = c.text,
                ch.seq          = c.seq,
                ch.source_url   = c.source_url,
                ch.rule_number  = c.rule_number,
                ch.product_type = c.product_type,
                ch.is_footnote  = c.is_footnote,
                ch.is_definition= c.is_definition,
                ch.cross_refs   = c.cross_refs
            WITH ch, c
            MATCH (doc:Document {id: c.doc_id})
            MERGE (doc)-[:CONTAINS]->(ch)
        """, {"chunks": params})
        total += len(batch)
        log.info("  Committed %d / %d chunks", total, len(chunks))

    log.info("All chunks committed to Neo4j")


# ─────────────────────────────────────────────────────────────────────────────
# NEXT chain (sequential links within each document)
# ─────────────────────────────────────────────────────────────────────────────

def wire_next_edges(conn: Neo4jConnection, chunks: list[dict]) -> None:
    """
    Create NEXT edges between consecutive chunks within the same document.
    Enables context-window expansion at query time (grab surrounding chunks).
    """
    log.info("Wiring NEXT edges …")
    from collections import defaultdict
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        by_doc[c["doc_id"]].append(c)

    total_edges = 0
    for doc_id, doc_chunks in by_doc.items():
        sorted_chunks = sorted(doc_chunks, key=lambda x: x["seq"])
        pairs = [
            {"a": sorted_chunks[i]["chunk_id"], "b": sorted_chunks[i + 1]["chunk_id"]}
            for i in range(len(sorted_chunks) - 1)
        ]
        if pairs:
            conn.query("""
                UNWIND $pairs AS p
                MATCH (a:Chunk {chunk_id: p.a})
                MATCH (b:Chunk {chunk_id: p.b})
                MERGE (a)-[:NEXT]->(b)
            """, {"pairs": pairs})
            total_edges += len(pairs)

    log.info("Created %d NEXT edges", total_edges)


# ─────────────────────────────────────────────────────────────────────────────
# Pre-seeded REFERENCES edges (regex cross_refs — zero LLM cost)
# ─────────────────────────────────────────────────────────────────────────────

# Map known cross-ref strings → canonical rule_ids in the graph
CROSS_REF_MAP = {
    "2111":       "finra_2111",
    "2330":       "finra_2330",
    "15l-1":      "reg_bi",
    "240.15l-1":  "reg_bi",
    "17a-14":     "form_crs",
    "240.17a-14": "form_crs",
    "BI":         "reg_bi",
    "S-P":        "reg_sp",
}

# Canonical RegulatoryRule nodes to pre-create so REFERENCES edges have targets
SEED_RULES = [
    {"rule_id": "reg_bi",    "name": "Regulation Best Interest",         "rule_number": "15l-1",  "regulator": "SEC",   "cfr_cite": "17 CFR 240.15l-1"},
    {"rule_id": "finra_2111","name": "FINRA Rule 2111 — Suitability",    "rule_number": "2111",   "regulator": "FINRA", "cfr_cite": ""},
    {"rule_id": "finra_2330","name": "FINRA Rule 2330 — Variable Annuities","rule_number":"2330", "regulator": "FINRA", "cfr_cite": ""},
    {"rule_id": "form_crs",  "name": "Form CRS — Relationship Summary",  "rule_number": "17a-14", "regulator": "SEC",   "cfr_cite": "17 CFR 240.17a-14"},
    {"rule_id": "reg_sp",    "name": "Regulation S-P",                   "rule_number": "S-P",    "regulator": "SEC",   "cfr_cite": "17 CFR 248"},
]

def wire_cross_ref_edges(conn: Neo4jConnection, chunks: list[dict]) -> None:
    """
    For every chunk with pre-seeded cross_refs, create MENTIONS edges from
    the Chunk to the referenced RegulatoryRule nodes.
    This is pure regex output — zero LLM cost.
    """
    # Ensure seed rules exist
    conn.query("""
        UNWIND $rules AS r
        MERGE (rule:RegulatoryRule {rule_id: r.rule_id})
        SET rule.name        = r.name,
            rule.rule_number = r.rule_number,
            rule.regulator   = r.regulator,
            rule.cfr_cite    = r.cfr_cite
    """, {"rules": SEED_RULES})
    log.info("Seed RegulatoryRule nodes committed")

    edges = 0
    for c in chunks:
        for ref in c.get("cross_refs", []):
            rule_id = CROSS_REF_MAP.get(ref)
            if not rule_id:
                continue
            conn.query("""
                MATCH (ch:Chunk {chunk_id: $chunk_id})
                MATCH (rule:RegulatoryRule {rule_id: $rule_id})
                MERGE (ch)-[:MENTIONS]->(rule)
            """, {"chunk_id": c["chunk_id"], "rule_id": rule_id})
            edges += 1

    log.info("Pre-seeded %d MENTIONS edges from cross_refs", edges)


# ─────────────────────────────────────────────────────────────────────────────
# LLM entity extraction
# ─────────────────────────────────────────────────────────────────────────────

def _call_llm_extract(chunk: dict, llm) -> dict | None:
    """
    Send one chunk to the LLM and parse the JSON extraction response.
    Returns parsed dict or None on failure.
    """
    prompt = EXTRACTION_USER_TEMPLATE.format(
        doc_title  = chunk["doc_title"],
        section_id = chunk["section_id"],
        text       = chunk["text"],
    )
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        response = llm.invoke([
            SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])
        raw = response.content.strip()
        # Strip any accidental markdown fences
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        log.warning("JSON parse failed for chunk %s: %s", chunk["chunk_id"], exc)
        return None
    except Exception as exc:
        log.error("LLM call failed for chunk %s: %s", chunk["chunk_id"], exc)
        return None


def _commit_extracted_graph(conn: Neo4jConnection, extraction: dict, chunk_id: str) -> None:
    """
    Write extracted nodes and relationships into Neo4j.
    Uses MERGE so re-runs are idempotent.
    """
    label_id_map = {
        "RegulatoryRule": "rule_id",
        "Obligation":     "obligation_id",
        "Definition":     "definition_id",
        "Institution":    "institution_id",
        "Threshold":      "threshold_id",
    }

    # Commit nodes
    for node in extraction.get("nodes", []):
        label    = node.get("label")
        id_key   = label_id_map.get(label)
        props    = node.get("properties", {})
        if not label or not id_key or id_key not in props:
            continue
        set_clause = ", ".join(f"n.{k} = ${k}" for k in props if k != id_key)
        params     = {k: v for k, v in props.items()}
        params["_id_val"] = props[id_key]
        cypher = f"""
            MERGE (n:{label} {{{id_key}: $_id_val}})
            {"SET " + set_clause if set_clause else ""}
        """
        try:
            conn.query(cypher, params)
        except Exception as exc:
            log.warning("Node commit failed (%s): %s", label, exc)

        # Wire MENTIONS from the chunk to every extracted entity
        try:
            conn.query(f"""
                MATCH (ch:Chunk {{chunk_id: $chunk_id}})
                MATCH (n:{label} {{{id_key}: $id_val}})
                MERGE (ch)-[:MENTIONS]->(n)
            """, {"chunk_id": chunk_id, "id_val": props[id_key]})
        except Exception as exc:
            log.warning("MENTIONS edge failed: %s", exc)

    # Commit relationships
    for rel in extraction.get("relationships", []):
        rel_type     = rel.get("type")
        from_label   = rel.get("from_label")
        from_id_key  = rel.get("from_id_key")
        from_id_val  = rel.get("from_id_val")
        to_label     = rel.get("to_label")
        to_id_key    = rel.get("to_id_key")
        to_id_val    = rel.get("to_id_val")
        rel_props    = rel.get("properties", {})

        if not all([rel_type, from_label, from_id_key, from_id_val,
                    to_label, to_id_key, to_id_val]):
            continue

        set_clause = ""
        if rel_props:
            set_clause = "SET " + ", ".join(f"r.{k} = $rel_{k}" for k in rel_props)
        params = {
            "from_id": from_id_val,
            "to_id":   to_id_val,
            **{f"rel_{k}": v for k, v in rel_props.items()},
        }
        cypher = f"""
            MATCH (a:{from_label} {{{from_id_key}: $from_id}})
            MATCH (b:{to_label} {{{to_id_key}: $to_id}})
            MERGE (a)-[r:{rel_type}]->(b)
            {set_clause}
        """
        try:
            conn.query(cypher, params)
        except Exception as exc:
            log.warning("Relationship commit failed (%s): %s", rel_type, exc)


def run_entity_extraction(
    conn: Neo4jConnection,
    chunks: list[dict],
    llm,
    max_chunks: int | None = None,
) -> None:
    """
    Extract entities from eligible chunks and commit to Neo4j.

    Args:
        max_chunks: cap for development runs (None = all chunks)
    """
    eligible = [
        c for c in chunks
        if len(c["text"].split()) >= MIN_WORDS_FOR_EXTRACTION
        and not c.get("is_footnote", False)
    ]

    if max_chunks:
        eligible = eligible[:max_chunks]

    log.info("Running entity extraction on %d chunks (of %d total) …",
             len(eligible), len(chunks))

    success = 0
    for i, chunk in enumerate(eligible):
        extraction = _call_llm_extract(chunk, llm)
        if extraction:
            _commit_extracted_graph(conn, extraction, chunk["chunk_id"])
            success += 1

        if (i + 1) % EXTRACTION_BATCH_SIZE == 0:
            log.info("  Extracted %d / %d chunks  (%d succeeded)",
                     i + 1, len(eligible), success)
            time.sleep(1)   # polite rate-limit pause

    log.info("Entity extraction complete: %d / %d chunks succeeded", success, len(eligible))


# ─────────────────────────────────────────────────────────────────────────────
# Embedding generation + vector index load
# ─────────────────────────────────────────────────────────────────────────────

def generate_and_store_embeddings(
    conn: Neo4jConnection,
    chunks: list[dict],
    embeddings_model,
) -> None:
    """
    Generate embeddings for all chunks and store them on the Chunk nodes.
    The Neo4j vector index (created in init_schema) is then automatically
    queryable via db.index.vector.queryNodes().
    """
    log.info("Generating embeddings for %d chunks …", len(chunks))
    batch_size = 100
    total = 0

    for i in range(0, len(chunks), batch_size):
        batch  = chunks[i: i + batch_size]
        texts  = [c["text"] for c in batch]
        ids    = [c["chunk_id"] for c in batch]

        try:
            vectors = embeddings_model.embed_documents(texts)
        except Exception as exc:
            log.error("Embedding batch %d failed: %s", i // batch_size, exc)
            continue

        params = [
            {"chunk_id": cid, "embedding": vec}
            for cid, vec in zip(ids, vectors)
        ]
        conn.query("""
            UNWIND $params AS p
            MATCH (c:Chunk {chunk_id: p.chunk_id})
            SET c.embedding = p.embedding
        """, {"params": params})

        total += len(batch)
        log.info("  Embedded %d / %d chunks", total, len(chunks))

    log.info("All embeddings stored on Chunk nodes")


# ─────────────────────────────────────────────────────────────────────────────
# Validation queries
# ─────────────────────────────────────────────────────────────────────────────

def validate_graph(conn: Neo4jConnection) -> None:
    queries = {
        "Document nodes":         "MATCH (d:Document) RETURN count(d) AS n",
        "Chunk nodes":            "MATCH (c:Chunk) RETURN count(c) AS n",
        "RegulatoryRule nodes":   "MATCH (r:RegulatoryRule) RETURN count(r) AS n",
        "Obligation nodes":       "MATCH (o:Obligation) RETURN count(o) AS n",
        "Definition nodes":       "MATCH (d:Definition) RETURN count(d) AS n",
        "Institution nodes":      "MATCH (i:Institution) RETURN count(i) AS n",
        "Threshold nodes":        "MATCH (t:Threshold) RETURN count(t) AS n",
        "CONTAINS edges":         "MATCH ()-[:CONTAINS]->() RETURN count(*) AS n",
        "NEXT edges":             "MATCH ()-[:NEXT]->() RETURN count(*) AS n",
        "MENTIONS edges":         "MATCH ()-[:MENTIONS]->() RETURN count(*) AS n",
        "REFERENCES edges":       "MATCH ()-[:REFERENCES]->() RETURN count(*) AS n",
        "HAS_OBLIGATION edges":   "MATCH ()-[:HAS_OBLIGATION]->() RETURN count(*) AS n",
        "Chunks with embeddings": "MATCH (c:Chunk) WHERE c.embedding IS NOT NULL RETURN count(c) AS n",
    }

    W = 56
    print("\n" + "=" * W)
    print("  GRAPH VALIDATION REPORT")
    print("=" * W)
    for label, cypher in queries.items():
        try:
            result = conn.query(cypher)
            n = result[0]["n"] if result else 0
        except Exception:
            n = "ERROR"
        print(f"  {label:<30} {str(n):>8}")
    print("=" * W + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Sample Cypher queries (run after Stage 2 to sanity-check the graph)
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_QUERIES = {
    "Rules that reference Reg BI": """
        MATCH (r:RegulatoryRule)-[:REFERENCES]->(regbi:RegulatoryRule {rule_id: 'reg_bi'})
        RETURN r.name AS rule, r.rule_number AS number
    """,

    "All obligations of Reg BI with their types": """
        MATCH (r:RegulatoryRule {rule_id: 'reg_bi'})-[:HAS_OBLIGATION]->(o:Obligation)
        RETURN o.name AS obligation, o.obligation_type AS type, o.standard AS standard
        ORDER BY o.obligation_type
    """,

    "Chunks that mention both Rule 2111 and Reg BI": """
        MATCH (c:Chunk)-[:MENTIONS]->(r1:RegulatoryRule {rule_id: 'finra_2111'})
        MATCH (c)-[:MENTIONS]->(r2:RegulatoryRule {rule_id: 'reg_bi'})
        RETURN c.chunk_id, c.section_id, left(c.text, 120) AS preview
        LIMIT 5
    """,

    "2-hop: Reg BI obligations that apply to broker-dealers": """
        MATCH (r:RegulatoryRule {rule_id: 'reg_bi'})
              -[:HAS_OBLIGATION]->(o:Obligation)
              -[:APPLIES_TO]->(i:Institution)
        WHERE i.institution_type CONTAINS 'broker'
        RETURN o.name AS obligation, i.institution_type AS applies_to
    """,

    "Definition chunks (high value for entity grounding)": """
        MATCH (c:Chunk {is_definition: true})
        RETURN c.doc_id, c.section_id, left(c.text, 100) AS preview
        LIMIT 10
    """,
}


def run_sample_queries(conn: Neo4jConnection) -> None:
    print("\n── Sample query results ─────────────────────────────")
    for name, cypher in SAMPLE_QUERIES.items():
        print(f"\n{name}:")
        try:
            rows = conn.query(cypher)
            if rows:
                for row in rows[:3]:
                    print("  ", row)
            else:
                print("  (no results yet — run after entity extraction)")
        except Exception as exc:
            print(f"  ERROR: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(
    corpus_path: str | None = None,
    extract_entities: bool = True,
    max_extraction_chunks: int | None = None,
    skip_embeddings: bool = False,
) -> None:

    # ── Load corpus ──────────────────────────────────────────────────────────
    src = Path(corpus_path) if corpus_path else (TMP / "reg_bi_corpus.json")
    if not src.exists():
        log.error("Corpus not found at %s — run Stage 1 first", src)
        sys.exit(1)

    with open(src, encoding="utf-8") as fh:
        chunks = json.load(fh)
    log.info("Loaded %d chunks from %s", len(chunks), src)

    # ── Connect to Neo4j ─────────────────────────────────────────────────────
    conn = Neo4jConnection(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)

    # ── Schema ───────────────────────────────────────────────────────────────
    init_schema(conn)

    # ── Structural graph (no LLM) ─────────────────────────────────────────
    commit_documents_and_chunks(conn, chunks)
    wire_next_edges(conn, chunks)
    wire_cross_ref_edges(conn, chunks)

    # ── Entity extraction (LLM) ───────────────────────────────────────────
    if extract_entities:
        if not OPENAI_API_KEY:
            log.warning("OPENAI_API_KEY not set — skipping entity extraction")
        else:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model="gpt-4o-mini",      # cheapest model that handles JSON well
                temperature=0,
                api_key=OPENAI_API_KEY,
            )
            run_entity_extraction(conn, chunks, llm,
                                  max_chunks=max_extraction_chunks)

    # ── Embeddings ────────────────────────────────────────────────────────
    if not skip_embeddings:
        if not OPENAI_API_KEY:
            log.warning("OPENAI_API_KEY not set — skipping embeddings")
        else:
            from langchain_openai import OpenAIEmbeddings
            emb = OpenAIEmbeddings(
                model="text-embedding-3-small",
                api_key=OPENAI_API_KEY,
            )
            generate_and_store_embeddings(conn, chunks, emb)

    # ── Validation ────────────────────────────────────────────────────────
    validate_graph(conn)
    run_sample_queries(conn)

    conn.close()
    log.info("Stage 2 complete — graph ready for Stage 3 retrieval")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Stage 2 — Neo4j Graph Schema + Entity Extraction")
    ap.add_argument("--corpus",        default=None,
                    help="Path to Stage 1 JSON corpus (default: system temp dir)")
    ap.add_argument("--no-extraction", action="store_true",
                    help="Skip LLM entity extraction (structural graph only)")
    ap.add_argument("--max-chunks",    type=int, default=None,
                    help="Cap LLM extraction to N chunks (dev mode, e.g. --max-chunks 50)")
    ap.add_argument("--no-embeddings", action="store_true",
                    help="Skip embedding generation")
    args = ap.parse_args()

    main(
        corpus_path            = args.corpus,
        extract_entities       = not args.no_extraction,
        max_extraction_chunks  = args.max_chunks,
        skip_embeddings        = args.no_embeddings,
    )
