"""Optional OpenAI-compatible HTTP proxy.

The firewall core has no web dependencies. Install ``llmfw[proxy]`` to use
this module. Point an existing OpenAI client at ``http://localhost:8000/v1``
and set ``LLMFW_UPSTREAM`` to the real base URL.
"""

import os
from typing import Any

from .core import Firewall
from .types import Action, response_text


def create_app(
    upstream: str | None = None,
    *,
    firewall: Firewall | None = None,
    profile: str | None = None,
) -> Any:
    try:
        import httpx
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse
    except ImportError as exc:  # pragma: no cover - exercised by deployment, not core tests
        raise RuntimeError("install the proxy extra: pip install 'llmfw[proxy]'") from exc

    upstream = (upstream or os.environ.get("LLMFW_UPSTREAM") or "").rstrip("/")
    fw = firewall or Firewall(profile=profile or os.environ.get("LLMFW_POLICY", "chat"))

    app = FastAPI(title="llmfw proxy", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body = await request.json()
        messages = body.get("messages", [])

        decision = fw.scan(messages)
        if decision.action is Action.BLOCK:
            return JSONResponse(
                status_code=403,
                content={
                    "error": {
                        "type": "llmfw_blocked",
                        "message": "request blocked by llmfw",
                        "decision": decision.to_dict(),
                    }
                },
            )
        if decision.action is Action.REDACT and decision.sanitized_messages is not None:
            body["messages"] = decision.sanitized_messages

        if not upstream:
            return JSONResponse(
                status_code=502,
                content={"error": {"type": "llmfw_config", "message": "LLMFW_UPSTREAM not set"}},
            )

        headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in {"host", "content-length", "content-type"}
        }
        headers["content-type"] = "application/json"

        async with httpx.AsyncClient(timeout=120.0) as client:
            try:
                response = await client.post(
                    f"{upstream}/chat/completions", json=body, headers=headers
                )
            except httpx.HTTPError as exc:
                return JSONResponse(
                    status_code=502,
                    content={"error": {"type": "llmfw_upstream", "message": str(exc)}},
                )

        try:
            data = response.json()
        except ValueError:
            return JSONResponse(
                status_code=502,
                content={"error": {"type": "llmfw_upstream", "message": "non-JSON upstream"}},
            )

        text = response_text(data)
        if text:
            output = fw.scan_output(text)
            if output.action is Action.BLOCK:
                return JSONResponse(
                    status_code=403,
                    content={
                        "error": {
                            "type": "llmfw_output_blocked",
                            "message": "response blocked by llmfw",
                            "decision": output.to_dict(),
                        }
                    },
                )
            if output.action is Action.REDACT and output.sanitized_text is not None:
                try:
                    data["choices"][0]["message"]["content"] = output.sanitized_text
                except (KeyError, IndexError, TypeError):
                    pass

        return JSONResponse(status_code=response.status_code, content=data)

    return app


app = create_app()  # pragma: no cover - uvicorn entry point
