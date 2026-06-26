"""
PPTX → Qdrant RAG Pipeline with Gemini Embeddings
===================================================
Production-ready: only NEW or CHANGED .pptx files are chunked and embedded.
Deleted files are automatically purged from the vector store.

How change detection works
──────────────────────────
A second Qdrant collection ("pptx_rag_manifest") acts as the file registry.
Each record stores:
    • filename (used as the point ID via MD5)
    • sha256 of the file bytes  ← change detection key
    • indexed_at timestamp
    • chunk_count

On every run:
    1. Load the manifest from Qdrant (one scroll call).
    2. Hash every .pptx on disk.
    3. Diff:
         NEW     → file not in manifest        → extract + embed + upsert + write manifest
         CHANGED → file in manifest, hash diff → delete old chunks, then treat as NEW
         DELETED → file in manifest, gone on disk → delete chunks + delete manifest entry
         UNCHANGED → skip entirely

Dependencies:
    pip install python-pptx google-generativeai qdrant-client tqdm

Environment variables:
    GEMINI_API_KEY   - https://aistudio.google.com/app/apikey  (free)
    QDRANT_URL       - https://<your-cluster>.qdrant.io
    QDRANT_API_KEY   - Qdrant Cloud API key
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
import google.generativeai as genai
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    ScrollRequest,
    VectorParams,
)
from tqdm import tqdm


# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY")
QDRANT_URL     = os.getenv("QDRANT_URL",     "https://your-cluster.qdrant.io")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "YOUR_QDRANT_API_KEY")

COLLECTION_NAME          = "pptx_rag"
MANIFEST_COLLECTION_NAME = "pptx_rag_manifest"   # file-level registry
EMBEDDING_MODEL          = "models/text-embedding-004"  # 768-dim, free
EMBEDDING_DIM            = 768
CHUNK_MAX_TOKENS         = 400
EMBED_BATCH_SIZE         = 100
EMBED_SLEEP_SEC          = 0.05


# ──────────────────────────────────────────────
# DATA MODEL
# ──────────────────────────────────────────────

@dataclass
class Chunk:
    text: str
    chunk_type: str   # "slide_body" | "table" | "notes" | "chart_title"
    source_file: str
    slide_index: int
    slide_title: str
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def uid(self) -> str:
        """Deterministic chunk ID — stable across re-runs of the same file."""
        raw = f"{self.source_file}|{self.slide_index}|{self.chunk_type}|{self.text[:80]}"
        return hashlib.md5(raw.encode()).hexdigest()

    def to_payload(self) -> dict:
        return {
            "text":        self.text,
            "chunk_type":  self.chunk_type,
            "source_file": self.source_file,
            "slide_index": self.slide_index,
            "slide_title": self.slide_title,
            **self.extra,
        }


@dataclass
class ManifestEntry:
    filename: str      # e.g. "Q3_Results.pptx"
    sha256: str        # hex digest of raw file bytes
    indexed_at: str    # ISO-8601 UTC
    chunk_count: int

    @property
    def uid(self) -> str:
        """Stable ID derived from filename so we can fetch/delete by file."""
        return hashlib.md5(self.filename.encode()).hexdigest()

    def to_payload(self) -> dict:
        return {
            "filename":    self.filename,
            "sha256":      self.sha256,
            "indexed_at":  self.indexed_at,
            "chunk_count": self.chunk_count,
        }


# ──────────────────────────────────────────────
# FILE HASHING
# ──────────────────────────────────────────────

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


# ──────────────────────────────────────────────
# MANIFEST  (stored in Qdrant as a zero-vector collection)
# ──────────────────────────────────────────────

def ensure_manifest_collection(client: QdrantClient) -> None:
    """
    The manifest uses 1-dimensional zero vectors — we only care about the
    payload (filename, sha256, etc.), never about ANN search on this collection.
    """
    existing = {c.name for c in client.get_collections().collections}
    if MANIFEST_COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=MANIFEST_COLLECTION_NAME,
            vectors_config=VectorParams(size=1, distance=Distance.DOT),
        )
        print(f"✅ Created manifest collection '{MANIFEST_COLLECTION_NAME}'")


def load_manifest(client: QdrantClient) -> dict[str, ManifestEntry]:
    """Return {filename → ManifestEntry} for all indexed files."""
    manifest: dict[str, ManifestEntry] = {}
    offset = None

    while True:
        result = client.scroll(
            collection_name=MANIFEST_COLLECTION_NAME,
            scroll_filter=None,
            limit=250,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points, next_offset = result
        for pt in points:
            p = pt.payload
            entry = ManifestEntry(
                filename=p["filename"],
                sha256=p["sha256"],
                indexed_at=p["indexed_at"],
                chunk_count=p["chunk_count"],
            )
            manifest[entry.filename] = entry
        if next_offset is None:
            break
        offset = next_offset

    return manifest


def write_manifest_entry(client: QdrantClient, entry: ManifestEntry) -> None:
    client.upsert(
        collection_name=MANIFEST_COLLECTION_NAME,
        points=[PointStruct(
            id=entry.uid,
            vector=[0.0],          # placeholder; never searched
            payload=entry.to_payload(),
        )],
    )


def delete_manifest_entry(client: QdrantClient, entry: ManifestEntry) -> None:
    client.delete(
        collection_name=MANIFEST_COLLECTION_NAME,
        points_selector=[entry.uid],
    )


# ──────────────────────────────────────────────
# PURGE CHUNKS FOR A SPECIFIC FILE
# ──────────────────────────────────────────────

def delete_chunks_for_file(client: QdrantClient, filename: str) -> None:
    """Remove every vector chunk whose payload.source_file == filename."""
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=Filter(
            must=[FieldCondition(
                key="source_file",
                match=MatchValue(value=filename),
            )]
        ),
    )
    print(f"  🗑️  Deleted existing chunks for '{filename}'")


# ──────────────────────────────────────────────
# EXTRACT
# ──────────────────────────────────────────────

def _shape_text(shape) -> str:
    if not shape.has_text_frame:
        return ""
    lines = []
    for para in shape.text_frame.paragraphs:
        line = "".join(run.text for run in para.runs).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def _slide_title(slide) -> str:
    if slide.shapes.title:
        return (slide.shapes.title.text or "").strip()
    return ""


def _extract_tables(slide) -> list[str]:
    tables = []
    for shape in slide.shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.TABLE:
            rows = []
            for row in shape.table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                rows.append(" | ".join(cells))
            tables.append("\n".join(rows))
    return tables


def _extract_chart_titles(slide) -> list[str]:
    titles = []
    for shape in slide.shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.CHART:
            try:
                ct = shape.chart.chart_title.text_frame.text.strip()
                if ct:
                    titles.append(ct)
            except Exception:
                pass
    return titles


def _sliding_window(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks, start = [], 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += max_words - overlap
    return chunks


def extract_chunks_from_pptx(pptx_path: Path) -> list[Chunk]:
    prs   = Presentation(str(pptx_path))
    fname = pptx_path.name
    chunks: list[Chunk] = []

    for idx, slide in enumerate(prs.slides):
        title = _slide_title(slide)

        # Body text
        body_parts = []
        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            txt = _shape_text(shape)
            if txt:
                body_parts.append(txt)
        body_text = "\n\n".join(body_parts).strip()
        if body_text:
            for chunk_text in _sliding_window(body_text, CHUNK_MAX_TOKENS, overlap=50):
                chunks.append(Chunk(text=chunk_text, chunk_type="slide_body",
                                    source_file=fname, slide_index=idx, slide_title=title))

        # Tables
        for tbl_text in _extract_tables(slide):
            if tbl_text.strip():
                chunks.append(Chunk(text=f"[Table on slide '{title}']:\n{tbl_text}",
                                    chunk_type="table", source_file=fname,
                                    slide_index=idx, slide_title=title))

        # Chart titles
        for ct in _extract_chart_titles(slide):
            chunks.append(Chunk(text=f"[Chart title on slide '{title}']: {ct}",
                                chunk_type="chart_title", source_file=fname,
                                slide_index=idx, slide_title=title))

        # Speaker notes
        try:
            notes_text = slide.notes_slide.notes_text_frame.text.strip()
            if notes_text:
                for chunk_text in _sliding_window(notes_text, CHUNK_MAX_TOKENS, overlap=50):
                    chunks.append(Chunk(
                        text=f"[Speaker notes for slide '{title}']:\n{chunk_text}",
                        chunk_type="notes", source_file=fname,
                        slide_index=idx, slide_title=title))
        except Exception:
            pass

    return chunks


# ──────────────────────────────────────────────
# EMBED
# ──────────────────────────────────────────────

def embed_chunks(chunks: list[Chunk]) -> list[list[float]]:
    genai.configure(api_key=GEMINI_API_KEY)
    texts      = [c.text for c in chunks]
    embeddings: list[list[float]] = []

    for i in tqdm(range(0, len(texts), EMBED_BATCH_SIZE), desc="  Embedding", leave=False):
        batch  = texts[i : i + EMBED_BATCH_SIZE]
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=batch,
            task_type="RETRIEVAL_DOCUMENT",
        )
        embeddings.extend(result["embedding"])
        time.sleep(EMBED_SLEEP_SEC)

    return embeddings


# ──────────────────────────────────────────────
# UPSERT CHUNKS
# ──────────────────────────────────────────────

def upsert_chunks(client: QdrantClient, chunks: list[Chunk],
                  embeddings: list[list[float]], batch_size: int = 200) -> None:
    points = [
        PointStruct(id=chunk.uid, vector=emb, payload=chunk.to_payload())
        for chunk, emb in zip(chunks, embeddings)
    ]
    for i in range(0, len(points), batch_size):
        client.upsert(collection_name=COLLECTION_NAME,
                      points=points[i : i + batch_size])


def ensure_main_collection(client: QdrantClient) -> None:
    existing = {c.name for c in client.get_collections().collections}
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        print(f"✅ Created vector collection '{COLLECTION_NAME}'")


# ──────────────────────────────────────────────
# INCREMENTAL SYNC  ← the new production logic
# ──────────────────────────────────────────────

def sync_folder(folder: Path, client: QdrantClient) -> None:
    """
    Diff the folder against the manifest and process only what changed.

    Decision tree per file
    ──────────────────────
    NEW      → index + write manifest
    CHANGED  → purge old chunks → index + update manifest
    DELETED  → purge chunks + remove manifest entry
    SAME     → skip (zero API calls)
    """
    pptx_files = {p.name: p for p in folder.rglob("*.pptx")}
    manifest   = load_manifest(client)

    new_files     = [name for name in pptx_files if name not in manifest]
    changed_files = [name for name in pptx_files
                     if name in manifest
                     and sha256_file(pptx_files[name]) != manifest[name].sha256]
    deleted_files = [name for name in manifest if name not in pptx_files]
    unchanged     = [name for name in pptx_files
                     if name in manifest and name not in changed_files]

    print(f"\n📂 Folder scan: {len(pptx_files)} files found")
    print(f"   ✨ New:       {len(new_files)}")
    print(f"   ✏️  Changed:   {len(changed_files)}")
    print(f"   🗑️  Deleted:   {len(deleted_files)}")
    print(f"   ✅ Unchanged: {len(unchanged)} (skipped)\n")

    # ── Handle deletions ──
    for name in deleted_files:
        print(f"[DELETED] {name}")
        delete_chunks_for_file(client, name)
        delete_manifest_entry(client, manifest[name])

    # ── Handle new + changed ──
    to_index = [
        (name, pptx_files[name], "NEW")     for name in new_files
    ] + [
        (name, pptx_files[name], "CHANGED") for name in changed_files
    ]

    for name, path, reason in to_index:
        print(f"[{reason}] {name}")
        file_hash = sha256_file(path)

        if reason == "CHANGED":
            delete_chunks_for_file(client, name)

        try:
            chunks = extract_chunks_from_pptx(path)
            if not chunks:
                print(f"  ⚠️  No extractable content — skipping")
                continue

            embeddings = embed_chunks(chunks)
            upsert_chunks(client, chunks, embeddings)

            entry = ManifestEntry(
                filename=name,
                sha256=file_hash,
                indexed_at=datetime.now(timezone.utc).isoformat(),
                chunk_count=len(chunks),
            )
            write_manifest_entry(client, entry)
            print(f"  ✅ Indexed {len(chunks)} chunks")

        except Exception as e:
            print(f"  ❌ Error processing '{name}': {e}")
            # Leave manifest untouched so next run retries this file


# ──────────────────────────────────────────────
# QUERY HELPER
# ──────────────────────────────────────────────

def search(query: str, client: QdrantClient, top_k: int = 5) -> list[dict]:
    genai.configure(api_key=GEMINI_API_KEY)
    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=query,
        task_type="RETRIEVAL_QUERY",
    )
    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=result["embedding"],
        limit=top_k,
        with_payload=True,
    ).points

    return [
        {
            "score":       h.score,
            "text":        h.payload.get("text", ""),
            "slide_title": h.payload.get("slide_title", ""),
            "source_file": h.payload.get("source_file", ""),
            "slide_index": h.payload.get("slide_index"),
            "chunk_type":  h.payload.get("chunk_type", ""),
        }
        for h in hits
    ]


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

def main(pptx_folder: str = "./presentations") -> None:
    folder = Path(pptx_folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    ensure_main_collection(client)
    ensure_manifest_collection(client)

    print("=" * 60)
    print("INCREMENTAL SYNC")
    print("=" * 60)
    sync_folder(folder, client)

    print("\n" + "=" * 60)
    print("SMOKE TEST QUERY")
    print("=" * 60)
    test_query = "What are the key findings?"
    results = search(test_query, client, top_k=3)
    print(f"\nQuery: '{test_query}'\n")
    for i, r in enumerate(results, 1):
        print(f"  [{i}] score={r['score']:.4f}  file={r['source_file']}  "
              f"slide={r['slide_index']}  type={r['chunk_type']}")
        print(f"       title: {r['slide_title']}")
        print(f"       text:  {r['text'][:120].replace(chr(10), ' ')}…\n")


if __name__ == "__main__":
    import sys
    folder = sys.argv[1] if len(sys.argv) > 1 else "./presentations"
    main(folder)