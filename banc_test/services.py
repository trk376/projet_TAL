"""Contexte d'exécution, accès aux services et index Qdrant de test.

Toutes les suites passent par ce module : il garantit qu'elles utilisent le même code
que le pipeline (pipeline_glpi.embed, pipeline_glpi.reranker, bench_boucle, pretraitement)
et la même configuration, qu'il s'agisse des vrais services ou des doublures (--simulate).
"""
from __future__ import annotations

import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from banc_test.cache import DiskCache


# --------------------------------------------------------------------------- #
# Configuration des services
# --------------------------------------------------------------------------- #
def _strip_chat(url: str) -> str:
    return (url or "").removesuffix("/v1/chat/completions").rstrip("/")


@dataclass
class Services:
    embed_url: str
    embed_model: str
    rerank_url: str
    rerank_model: str
    gen_base_url: str
    gen_model: str
    small_base_url: str
    small_model: str
    judge_base_url: str
    judge_model: str
    judge2_base_url: str
    judge2_model: str
    qdrant_url: str
    mock: bool = False
    web_url: str = ""

    @classmethod
    def from_env(cls) -> "Services":
        gen_base = _strip_chat(os.getenv("GENERATION_LLM_BASE_URL") or os.getenv("GENERATION_LLM_URL")
                               or os.getenv("LLM_BASE_URL") or os.getenv("LLM_URL", ""))
        gen_model = os.getenv("GENERATION_LLM_MODEL") or os.getenv("LLM_MODEL") or "google/gemma-3-27b-it"
        small_base = _strip_chat(os.getenv("SMALL_LLM_BASE_URL") or os.getenv("SMALL_LLM_URL")
                                 or os.getenv("LLM_BASE_URL") or gen_base)
        small_model = (os.getenv("SMALL_LLM_MODEL") or os.getenv("PREPROCESS_LLM_MODEL")
                       or os.getenv("LLM_MODEL") or "google/gemma-3-4b-it")
        judge_base = _strip_chat(os.getenv("JUGE_URL") or gen_base)
        judge_model = os.getenv("JUGE_MODEL") or gen_model
        # Juge secondaire : JUGE_2_* si configuré, sinon le petit modèle (famille différente
        # en taille, pas en lignée : l'accord reste un indicateur, pas une validation).
        judge2_base = _strip_chat(os.getenv("JUGE_2_URL") or small_base)
        judge2_model = os.getenv("JUGE_2_MODEL") or small_model
        return cls(
            embed_url=os.getenv("EMBED_URL", "").removesuffix("/v1/embeddings").rstrip("/"),
            embed_model=os.getenv("EMBED_MODEL", "BAAI/bge-multilingual-gemma2"),
            rerank_url=os.getenv("RERANK_URL", ""),
            rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-gemma"),
            gen_base_url=gen_base, gen_model=gen_model,
            small_base_url=small_base, small_model=small_model,
            judge_base_url=judge_base, judge_model=judge_model,
            judge2_base_url=judge2_base, judge2_model=judge2_model,
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/"),
            web_url=os.getenv("WEB_SEARCH_URL", "").rstrip("/"),
        )

    @classmethod
    def from_mock(cls, mock) -> "Services":
        env = mock.env()
        return cls(
            embed_url=env["EMBED_URL"], embed_model=env["EMBED_MODEL"],
            rerank_url=env["RERANK_URL"], rerank_model=env["RERANK_MODEL"],
            gen_base_url=env["GENERATION_LLM_BASE_URL"], gen_model=env["GENERATION_LLM_MODEL"],
            small_base_url=env["SMALL_LLM_BASE_URL"], small_model=env["SMALL_LLM_MODEL"],
            judge_base_url=env["GENERATION_LLM_BASE_URL"], judge_model=env["GENERATION_LLM_MODEL"],
            judge2_base_url=env["SMALL_LLM_BASE_URL"], judge2_model=env["SMALL_LLM_MODEL"],
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/"),
            mock=True, web_url=env.get("WEB_SEARCH_URL", ""),
        )

    def pipeline_env(self) -> dict[str, str]:
        """Variables transmises au sous-processus pipeline_glpi.py."""
        return {
            "EMBED_URL": self.embed_url, "EMBED_MODEL": self.embed_model,
            "RERANK_URL": self.rerank_url, "RERANK_MODEL": self.rerank_model,
            "GENERATION_LLM_URL": self.gen_base_url + "/v1/chat/completions",
            "GENERATION_LLM_BASE_URL": self.gen_base_url, "GENERATION_LLM_MODEL": self.gen_model,
            "SMALL_LLM_URL": self.small_base_url + "/v1/chat/completions",
            "SMALL_LLM_BASE_URL": self.small_base_url, "SMALL_LLM_MODEL": self.small_model,
            "QDRANT_URL": self.qdrant_url, "PREPROCESS_LLM_MODEL": self.small_model,
            "LLM_URL": self.small_base_url + "/v1/chat/completions", "LLM_BASE_URL": self.gen_base_url,
            "LLM_MODEL": self.gen_model, "WEB_SEARCH_URL": self.web_url,
        }

    @property
    def judge_independent(self) -> bool:
        return self.judge_model != self.gen_model or self.judge_base_url != self.gen_base_url


def configure_modules(services: Services) -> None:
    """Aligne les globales des modules du pipeline sur la configuration du banc."""
    import bench_boucle
    import pipeline_glpi
    import pretraitement

    pipeline_glpi.EMBED_URL = services.embed_url
    pipeline_glpi.EMBED_MODEL = services.embed_model
    pipeline_glpi.RERANK_URL = services.rerank_url
    pipeline_glpi.RERANK_MODEL = services.rerank_model
    pipeline_glpi.QDRANT_URL = services.qdrant_url
    pipeline_glpi.GENERATION_LLM_BASE_URL = services.gen_base_url
    pipeline_glpi.GENERATION_LLM_MODEL = services.gen_model
    pipeline_glpi.SMALL_LLM_BASE_URL = services.small_base_url
    pipeline_glpi.SMALL_LLM_URL = services.small_base_url + "/v1/chat/completions"
    pipeline_glpi.SMALL_LLM_MODEL = services.small_model
    bench_boucle.BASE_URL = services.gen_base_url
    bench_boucle.MODEL = services.gen_model
    bench_boucle.SMALL_BASE_URL = services.small_base_url
    bench_boucle.SMALL_MODEL = services.small_model
    pretraitement.LLM_URL = services.small_base_url + "/v1/chat/completions"
    pretraitement.LLM_MODEL = services.small_model
    pipeline_glpi.RERANK_TIMEOUT = float(os.getenv("RERANK_TIMEOUT", "30"))
    try:
        import ingestqdrant
        ingestqdrant.EMBED_URL = services.embed_url
        ingestqdrant.QDRANT_URL = services.qdrant_url
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Contexte d'exécution
# --------------------------------------------------------------------------- #
@dataclass
class Context:
    run_id: str
    output: Path
    profile: dict
    root: Path
    simulate: bool
    no_cache: bool
    services: Services | None = None
    mock: Any = None
    params: dict = field(default_factory=dict)
    _cache: DiskCache | None = None
    _log_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def cache(self) -> DiskCache:
        if self._cache is None:
            self._cache = DiskCache(self.output.parent / "cache", not self.no_cache)
        return self._cache

    @property
    def workers(self) -> int:
        return max(1, int(self.profile.get("workers", 1)))

    @property
    def seed(self) -> int:
        return int(self.profile.get("seed", 20260314))

    @property
    def mode(self) -> str:
        return "SIMULATION" if self.simulate else "REEL"

    def log(self, suite: str, message: str) -> None:
        with self._log_lock:
            print(f"[{suite}] {message}", flush=True)

    def dataset_dir(self) -> Path:
        """Les jeux générés par LLM en simulation ne doivent pas polluer data_test/."""
        if self.simulate:
            path = self.output / "data_simulation"
            path.mkdir(parents=True, exist_ok=True)
            return path
        return self.root / "data_test"


def parallel_map(func: Callable, items: Iterable, workers: int) -> list:
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [func(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(func, items))


# --------------------------------------------------------------------------- #
# Appels avec cache
# --------------------------------------------------------------------------- #
def embed(context: Context, text: str) -> list[float]:
    import pipeline_glpi

    payload = {"model": context.services.embed_model, "text": text}
    cached = context.cache.get("emb", payload)
    if cached is not None:
        return cached
    vector = pipeline_glpi.embed(text)
    context.cache.put("emb", payload, vector)
    return vector


def chat(base_url: str, model: str, system: str, user: str, *, temperature: float = 0.0,
         max_tokens: int = 600) -> tuple[str, dict, float]:
    import bench_boucle

    return bench_boucle.llm_call(system, user, temperature=temperature, max_tokens=max_tokens,
                                 base_url=base_url, model=model)


def preprocess_det(text: str) -> dict:
    """Prétraitement déterministe (regex) : même code que le pipeline, sans LLM."""
    import pretraitement

    return pretraitement.preprocess(text, use_llm=False)


def clean_text(text: str) -> str:
    """Texte tel que le pipeline l'enverrait aux modèles (prétraitement sans LLM)."""
    result = preprocess_det(text)
    return str(result.get("texte_final") or "").strip()


def chatbot_services(context: Context, index: "TestIndex | None" = None, *, recherche_web: bool = True):
    """`chatbot.ServicesIA` branché sur les services du banc (cache d'embeddings, index de test).

    Permet d'exécuter l'assistant en mémoire (suites 04, 09) exactement comme le pipeline,
    sans sous-processus ni GLPI."""
    import chatbot
    import pipeline_glpi
    import recherche_web as web

    configure_modules(context.services)
    s = context.services

    def llm(system, user, *, role="gros", temperature=0.7, max_tokens=800, timeout=None):
        base, model = (s.small_base_url, s.small_model) if role == "petit" else (s.gen_base_url, s.gen_model)
        import bench_boucle
        return bench_boucle.llm_call(system, user, temperature=temperature, max_tokens=max_tokens,
                                     base_url=base, model=model, timeout=timeout)

    return chatbot.ServicesIA(
        pretraiter=pipeline_glpi.pretraiter_complet, llm=llm,
        embed=(lambda texte: embed(context, texte)) if index is not None else None,
        chercher=(lambda vecteur, k: index.search(vecteur, k)) if index is not None else None,
        reranker=pipeline_glpi.reranker if s.rerank_url else None,
        web=web.RechercheWeb(url=s.web_url) if recherche_web and s.web_url else None,
        pretraiter_rapide=pipeline_glpi.pretraiter_rapide,
        trier=pipeline_glpi.trier_demande,
    )


# --------------------------------------------------------------------------- #
# Index Qdrant de test
# --------------------------------------------------------------------------- #
class TestIndex:
    """Collection Qdrant jetable `test_banc_*` remplie avec (ref, texte, solution).

    Utilisée comme gestionnaire de contexte : la collection est supprimée à la sortie,
    même en cas d'erreur. La collection de production n'est jamais touchée.
    """

    __test__ = False  # pas une classe de test pytest

    def __init__(self, context: Context, suffix: str, rows: list[dict]):
        from banc_test.safety import validate_collection

        clean_run = re.sub(r"[^A-Za-z0-9_-]", "_", context.run_id)
        self.name = f"test_banc_{clean_run}_{suffix}_{uuid.uuid4().hex[:6]}"
        validate_collection(self.name)
        self.context = context
        self.rows = rows
        self.client = None
        self.index_seconds = 0.0
        self.solutions: dict[str, set[str]] = {}

    def __enter__(self) -> "TestIndex":
        from qdrant_client import QdrantClient
        from qdrant_client.models import (Distance, PayloadSchemaType, PointStruct,
                                          VectorParams)

        started = time.perf_counter()
        self.client = QdrantClient(url=self.context.services.qdrant_url, timeout=30)
        # « texte_index » : ce qui est vectorisé, s'il diffère du ticket (10_representation) ;
        # le payload garde le ticket, que lit le reranker
        vectors = parallel_map(lambda row: embed(self.context, row.get("texte_index") or row["texte"]), self.rows,
                               self.context.workers)
        dim = len(vectors[0]) if vectors else len(embed(self.context, "sonde dimension"))
        self.client.create_collection(
            collection_name=self.name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        self.client.create_payload_index(self.name, field_name="statut",
                                         field_schema=PayloadSchemaType.KEYWORD)
        points = []
        for index, (row, vector) in enumerate(zip(self.rows, vectors), start=1):
            points.append(PointStruct(id=index, vector=vector, payload={
                "ticket_id": row["ref"], "ticket": row["texte"],
                "solution": row.get("solution", ""), "statut": "resolu",
            }))
            self.solutions.setdefault(str(row.get("solution", "")).strip(), set()).add(row["ref"])
        for start in range(0, len(points), 64):
            self.client.upsert(collection_name=self.name, points=points[start:start + 64])
        self.index_seconds = time.perf_counter() - started
        return self

    def __exit__(self, *exc) -> None:
        if self.client is not None:
            try:
                self.client.delete_collection(collection_name=self.name)
            finally:
                self.client.close()

    def search(self, vector: list[float], k: int) -> list[Any]:
        from simtest import chercher  # même requête filtrée que le pipeline

        return chercher(self.client, self.name, vector, k)

    def refs_for_solution(self, solution: str) -> set[str]:
        return self.solutions.get(solution.strip(), set())


def delete_test_collections(qdrant_url: str) -> list[str]:
    from qdrant_client import QdrantClient

    from banc_test.safety import validate_collection

    client = QdrantClient(url=qdrant_url, timeout=10)
    deleted = []
    try:
        for collection in client.get_collections().collections:
            try:
                validate_collection(collection.name)
            except PermissionError:
                continue
            client.delete_collection(collection.name)
            deleted.append(collection.name)
    finally:
        client.close()
    return deleted
