"""Standardized error models, exceptions, and FastAPI handlers for agent-orchestrator."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel


class ErrorDetail(BaseModel):
    """Machine-readable error code and human-readable message."""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """Standard root error envelope defined by docs/CONTRACTS.md."""

    error: ErrorDetail


class OrchestratorError(Exception):
    """Domain exception mapped to the standard CardioAgent-Ops error envelope."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(message)


def error_response(status_code: int, code: str, message: str) -> JSONResponse:
    """Build a JSONResponse conforming to ErrorResponse."""
    payload = ErrorResponse(error=ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def register_exception_handlers(app: FastAPI) -> None:
    """Register uniform exception handlers on the FastAPI application."""

    @app.exception_handler(OrchestratorError)
    async def handle_orchestrator_error(
        _: Request, exc: OrchestratorError
    ) -> JSONResponse:
        return error_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first_err.get("loc", []))
        msg = first_err.get("msg", "Request payload failed validation.")
        detail = f"{loc}: {msg}" if loc else msg
        return error_response(422, "VALIDATION_ERROR", detail)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, __: Exception) -> JSONResponse:
        return error_response(
            500,
            "INTERNAL_SERVER_ERROR",
            "An unexpected internal error occurred.",
        )
