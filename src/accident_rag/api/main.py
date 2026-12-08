"""API web : expose la recherche et le RAG complet par HTTP.

Lancement :
    uv run uvicorn accident_rag.api.main:app --port 8000

Documentation interactive (générée par FastAPI) : http://localhost:8000/docs

Routes :
- GET  /health : état du service (index chargés, Ollama joignable) ;
- POST /search : recherche seule, les accidents les plus proches d'une situation ;
- POST /ask    : RAG complet. Par défaut, la réponse est envoyée au fil de sa rédaction, une
  ligne JSON par événement (format NDJSON) ; avec "stream": false, en une seule réponse JSON.

Les index de recherche sont chargés une seule fois, au démarrage, et non à chaque question.
"""

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from accident_rag.config import load_config, project_path
from accident_rag.pipeline import RAGPipeline

# --- Schémas des requêtes et des réponses (validés automatiquement par FastAPI) -------------


class SearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000, description="Situation décrite")
    k: int = Field(10, ge=1, le=50, description="Nombre d'accidents à renvoyer")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000, description="Situation décrite")
    k: int = Field(5, ge=1, le=10, description="Accidents fournis au modèle")
    stream: bool = Field(True, description="Envoyer la réponse au fil de sa rédaction")


class Accident(BaseModel):
    numero_aria: int
    titre: str
    date: str
    url: str
    score: float


class SearchResponse(BaseModel):
    accidents: list[Accident]


class AskResponse(BaseModel):
    reponse: str
    accidents: list[Accident]
    citations: list[int] = Field(description="Numéros ARIA cités et fournis au modèle")
    citations_inventees: list[int] = Field(description="Numéros cités mais non fournis")
    durees: dict[str, float] = Field(description="Durée de chaque étape, en secondes")


def public_accident(accident: dict) -> dict:
    """Champs d'un accident renvoyés par l'API (sans le récit complet)."""
    return {key: accident[key] for key in Accident.model_fields}


# --- Construction du pipeline réel à partir de la configuration -----------------------------


def build_pipeline() -> RAGPipeline:
    """Charge les données, la méthode de recherche et le modèle de langage (au démarrage)."""
    from accident_rag.data import load_processed
    from accident_rag.generation import OllamaGenerator
    from accident_rag.retrieval.factory import load_retriever

    config = load_config()
    settings = config["generation"]
    accidents = load_processed(project_path(config["data"]["processed_path"]))
    generator = OllamaGenerator(
        settings["model"],
        host=config["embeddings"]["ollama_host"],
        temperature=settings["temperature"],
        num_ctx=settings["num_ctx"],
    )
    retriever = load_retriever(config, settings["retriever"])
    return RAGPipeline(retriever, generator, accidents, k=settings["k"])


def ollama_is_reachable() -> bool:
    """Vrai si le serveur Ollama répond."""
    import ollama

    try:
        ollama.Client(host=load_config()["embeddings"]["ollama_host"], timeout=5).list()
        return True
    except Exception:
        return False


# --- Application -----------------------------------------------------------------------------


class HideHealthChecks(logging.Filter):
    """Retire /health du journal des requêtes.

    Docker interroge /health toutes les 30 secondes : sans ce filtre, ces lignes noieraient
    les requêtes utiles (/search, /ask).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return "/health" not in record.getMessage()


def create_app(
    pipeline_factory: Callable[[], RAGPipeline] = build_pipeline,
    check_ollama: Callable[[], bool] = ollama_is_reachable,
) -> FastAPI:
    """Crée l'application. Les tests fournissent un faux pipeline à la place du vrai."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline_factory()  # une seule fois, au démarrage
        log_filter = HideHealthChecks()
        logging.getLogger("uvicorn.access").addFilter(log_filter)
        yield
        logging.getLogger("uvicorn.access").removeFilter(log_filter)

    app = FastAPI(
        title="Recherche d'accidents industriels similaires",
        description="RAG sur la base ARIA du BARPI : recherche hybride et réponse sourcée.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict:
        pipeline = request.app.state.pipeline
        return {
            "statut": "ok",
            "accidents_indexes": len(pipeline.accidents),
            "ollama": check_ollama(),
        }

    @app.post("/search", response_model=SearchResponse)
    def search(body: SearchRequest, request: Request) -> dict:
        accidents = request.app.state.pipeline.retrieve(body.question, k=body.k)
        return {"accidents": [public_accident(a) for a in accidents]}

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request):
        pipeline = request.app.state.pipeline
        if body.stream:
            return StreamingResponse(
                ndjson_events(pipeline, body.question, body.k),
                media_type="application/x-ndjson",
            )
        try:
            answer = pipeline.answer(body.question, k=body.k)
        except Exception as error:  # par exemple : Ollama injoignable
            detail = f"Génération impossible : {error}"
            raise HTTPException(status_code=503, detail=detail) from error
        return {
            "reponse": answer.text,
            "accidents": [public_accident(a) for a in answer.accidents],
            "citations": answer.cited,
            "citations_inventees": answer.invalid_citations,
            "durees": answer.durations,
        }

    return app


def ndjson_events(pipeline: RAGPipeline, question: str, k: int) -> Iterator[str]:
    """Convertit les événements du pipeline en lignes JSON, envoyées dès qu'elles existent."""
    try:
        for event in pipeline.stream(question, k):
            if event["type"] == "accidents":
                event = {**event, "accidents": [public_accident(a) for a in event["accidents"]]}
            yield json.dumps(event, ensure_ascii=False) + "\n"
    except Exception as error:  # l'en-tête HTTP est déjà parti : on signale l'erreur en ligne
        yield json.dumps({"type": "erreur", "detail": str(error)}, ensure_ascii=False) + "\n"


app = create_app()
