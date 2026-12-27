"""REST API, mounted under /api next to the Streamlit interface."""

import threading
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .llm import ModelError
from .parsing import UnreadableDocument
from .service import NotFound, Refused, Service, get_service


class Review(BaseModel):
    status: Literal["accepted", "corrected", "rejected"]
    reviewer: str = Field(min_length=1, max_length=80)
    summary: str | None = Field(default=None, max_length=1000)


class Question(BaseModel):
    question: str = Field(min_length=5, max_length=500)


def client_id(request: Request) -> str:
    """Render sits behind Cloudflare, which sets this header itself. Locally there is only the socket address."""
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "unknown")


Backend = Annotated[Service, Depends(get_service)]
Client = Annotated[str, Depends(client_id)]


def create_api() -> FastAPI:
    api = FastAPI(title="Legal Contract Intelligence", version="1.0.0")

    @api.exception_handler(NotFound)
    def not_found(_: Request, exc: NotFound) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, 404)

    @api.exception_handler(Refused)
    def refused(_: Request, exc: Refused) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, exc.code)

    @api.exception_handler(ModelError)
    def model_error(_: Request, exc: ModelError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, 502)

    @api.get("/status")
    def status(service: Backend) -> dict:
        return {"status": "ok", "model_ready": service.model_ready, "model": service.settings.model}

    @api.post("/contracts", status_code=201)
    def upload(service: Backend, file: Annotated[UploadFile, File()]) -> dict:
        content = file.file.read(service.settings.max_upload_mb * 1_000_000 + 1)
        try:
            contract_id = service.add(file.filename or "contract", content)
        except UnreadableDocument as exc:
            raise HTTPException(422, str(exc)) from exc
        return service.view(contract_id)

    @api.get("/contracts/{contract_id}")
    def read(contract_id: str, service: Backend) -> dict:
        return service.view(contract_id)

    @api.delete("/contracts/{contract_id}", status_code=204)
    def delete(contract_id: str, service: Backend) -> None:
        service.delete(contract_id)

    @api.get("/contracts/{contract_id}/clauses")
    def clauses(contract_id: str, service: Backend, q: str | None = None) -> list[dict]:
        found = service.search(contract_id, q[:500]) if q else service.clauses(contract_id)
        return [c.dict() for c in found]

    @api.post("/contracts/{contract_id}/analysis", status_code=202)
    def analyse(contract_id: str, service: Backend, client: Client) -> dict:
        """Starts in the background. Poll the contract until its status is `analysed` or `failed`."""
        current = service.view(contract_id)["status"]
        if current not in ("new", "failed"):
            raise Refused("This contract was already analysed or is being analysed.", 409)
        if not service.model_ready:
            raise Refused("No model key is configured on this server.", 503)

        def run() -> None:
            try:
                service.analyse(contract_id, client)
            except (Refused, ModelError, NotFound):
                pass  # the reason is stored on the contract

        threading.Thread(target=run, daemon=True).start()
        return {"status": "analysing"}

    @api.post("/contracts/{contract_id}/findings/{finding_id}/review")
    def review(contract_id: str, finding_id: int, body: Review, service: Backend) -> dict:
        try:
            service.review(contract_id, finding_id, body.status, body.reviewer, body.summary)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return service.view(contract_id)

    @api.post("/contracts/{contract_id}/questions")
    def ask(contract_id: str, body: Question, service: Backend, client: Client) -> dict:
        return service.ask(contract_id, body.question, client)

    @api.get("/contracts/{contract_id}/report", response_class=PlainTextResponse)
    def report(contract_id: str, service: Backend) -> str:
        return service.report(contract_id)

    return api
