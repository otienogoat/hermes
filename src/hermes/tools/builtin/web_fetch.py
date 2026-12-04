"""`web_fetch`: read one URL as text, without a browser.

Fetch-only by design: no JavaScript, no cookies, no form posts. That keeps the side effect honest
(it is a GET) and the failure modes legible. Any HTTP status is returned as a result, so a 404 or a
403 is information the model can act on rather than a crash.

The tool is `network`-approved and names the URL as its approval subject, so a policy can allow
`docs.python.org` and still ask about everything else.
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel, ConfigDict, Field

from hermes.core.result import Err
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import ApprovalKind, ToolErrorCode, ToolFailure, ToolOutput, ToolSpec
from hermes.tools.web.fetch import HTML_TYPES, fetch_url, html_to_text

MAX_TIMEOUT_S = 30.0


class WebFetchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(
        min_length=8,
        max_length=2000,
        description="Absolute http:// or https:// URL to fetch.",
    )
    extract_text: bool = Field(
        default=True,
        description="Convert an HTML response to readable text. False returns the raw body.",
    )


@register
class WebFetch(Tool):
    spec = ToolSpec(
        name="web_fetch",
        summary="Fetch an http(s) URL and return its text content.",
        description=(
            "Performs one HTTP GET and returns the status, content type, and body. HTML is "
            "converted to readable text unless extract_text is false. There is no JavaScript "
            "execution and no authentication, so pages that need either will look empty or "
            "incomplete. Non-2xx statuses are normal results, not errors."
        ),
        parameters=WebFetchArgs,
        approval=ApprovalKind.NETWORK,
        subject="url",
        timeout_s=MAX_TIMEOUT_S,
        max_output_bytes=64 * 1024,
        concurrency_safe=True,
        idempotent=True,
        tags=frozenset({"web", "read", "network"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, WebFetchArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected WebFetchArgs")
            )

        config = ctx.config.web
        result = await asyncio.to_thread(
            fetch_url,
            args.url,
            timeout_s=min(config.fetch_timeout_s, self.spec.timeout_s),
            max_bytes=config.max_fetch_bytes,
            user_agent=config.user_agent,
        )
        if isinstance(result, Err):
            return ToolOutput.failed(result.error)

        fetched = result.value
        body = fetched.text()
        if args.extract_text and fetched.content_type in HTML_TYPES:
            title, text = html_to_text(body)
            body = f"{title}\n\n{text}" if title else text

        header = "\n".join(
            (
                f"url: {fetched.url}",
                f"status: {fetched.status}",
                f"content_type: {fetched.content_type or '(unknown)'}",
                f"bytes: {len(fetched.body)}",
                f"truncated: {str(fetched.truncated).lower()}",
            )
        )
        return ToolOutput.success(
            f"{header}\n\n{body}",
            truncated=fetched.truncated,
            metadata={
                "status": str(fetched.status),
                "content_type": fetched.content_type,
                "bytes": str(len(fetched.body)),
            },
        )
