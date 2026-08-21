"""Application errors, and how they map onto HTTP.

Every error carries the status the API should return, so the exception handler
is one function rather than a chain of isinstance checks that drifts out of
sync with the routes.
"""

from __future__ import annotations


class CiteboundError(Exception):
    """Base class. ``status`` is the HTTP code an API layer should use."""

    status = 500
    code = "internal_error"

    def __init__(self, message: str, *, detail: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail or {}

    def as_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {"error": self.code, "message": self.message}
        if self.detail:
            payload["detail"] = self.detail
        return payload


class NotFound(CiteboundError):
    status = 404
    code = "not_found"


class Unauthorized(CiteboundError):
    status = 401
    code = "unauthorized"


class BadRequest(CiteboundError):
    status = 400
    code = "bad_request"


class UnsupportedMediaType(CiteboundError):
    status = 415
    code = "unsupported_media_type"


class PayloadTooLarge(CiteboundError):
    status = 413
    code = "payload_too_large"


class ExtractionFailed(BadRequest):
    """The file was the right type but could not be read."""

    code = "extraction_failed"


class DependencyMissing(CiteboundError):
    """An optional extra is needed for this format or provider."""

    status = 501
    code = "dependency_missing"

    def __init__(self, what: str, package: str, extra: str) -> None:
        super().__init__(
            f"{what} needs the '{package}' package. "
            f"Install it with: pip install 'citebound[{extra}]'",
            detail={"package": package, "extra": extra},
        )


class NoEvidence(CiteboundError):
    """Retrieval found nothing above the relevance floor.

    Deliberately an error rather than an empty answer. The whole point of the
    service is that an answer comes with citations; returning prose with an
    empty citation list is the failure mode it exists to prevent.
    """

    status = 422
    code = "no_evidence"
