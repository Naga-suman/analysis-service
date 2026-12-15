"""Errors carrying an HTTP status, translated to JSON by a handler in ``app.main``."""

from __future__ import annotations


class AnalysisServiceError(Exception):
    status_code: int = 500

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class ConfigurationError(AnalysisServiceError):
    status_code = 500


class NotFoundError(AnalysisServiceError):
    status_code = 404


class BadRequestError(AnalysisServiceError):
    status_code = 422


class InsufficientDataError(AnalysisServiceError):
    """Not enough candles for a calculator."""

    status_code = 422


class GatewayError(AnalysisServiceError):
    """The gateway (kite-connect-analysis) failed or is unreachable."""

    status_code = 502
