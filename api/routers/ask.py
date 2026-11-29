from fastapi import APIRouter, HTTPException

from rag.analyst import answer_question
from rag.providers import RagError

from ..schemas import AskRequest, AskResponse

router = APIRouter(tags=["ai-analyst"])


@router.post("/ask", response_model=AskResponse,
             responses={503: {"description": "LLM / embedding provider unavailable"}})
def ask(req: AskRequest):
    """RAG financial analyst: retrieves filing passages (pgvector + full-text) and live SQL/ML data,
    then answers with citations ([D1] = document passage, [DATA] = live market data)."""
    try:
        return answer_question(req.question, req.symbol)
    except RagError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
