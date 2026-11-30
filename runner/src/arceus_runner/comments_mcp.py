"""The agent's comments in Google Docs and Figma, as an MCP server over stdio (started by Claude Code from mcp.json).

    comment_on_text    a comment on a quoted piece of a Google Doc (documents.batchUpdate insertComment)
    comment_on_frame   a comment pinned to a layer of a Figma Design file (POST comments, client_meta FrameOffset)

Both are native comments: Docs highlights the quoted text, Figma keeps the pin on the frame. The credentials are read
here (GOOGLE_SERVICE_ACCOUNT_KEY_FILE, FIGMA_TOKEN_FILE) and never reach the agent; a tool whose credential is not
set is not offered. Nothing else is written: no edits, resolves or deletes.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import httpx
from google.auth.transport.requests import Request
from google.oauth2 import service_account

PROTOCOL = "2025-06-18"
TIMEOUT = 30.0
DOC_URL = re.compile(r"^/document/d/([A-Za-z0-9_-]+)")
FIGMA_URL = re.compile(r"^/(?:design|file)/([A-Za-z0-9]+)(?:/branch/([A-Za-z0-9]+))?(?:/|$)")
NODE_ID = re.compile(r"^I?\d+:\d+(?:;\d+:\d+)*$")
LOST = "{} did not answer, so the comment may or may not exist. Do not post it again: say so to a person."

TOOLS = {
    "comment_on_text": {
        "name": "comment_on_text",
        "description": "Leaves a comment on a piece of text in a Google Doc; Docs highlights that text. url is the "
                       "doc's link (its tab= picks the tab, the first tab otherwise), quote is the exact text to "
                       "highlight as it reads in the doc. A quote found more than once is refused: quote more of it. "
                       "The comment is visible to everyone with access to the doc, the client included.",
        "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}, "quote": {"type": "string"},
                                                         "message": {"type": "string"}},
                        "required": ["url", "quote", "message"]}},
    "comment_on_frame": {
        "name": "comment_on_frame",
        "description": "Leaves a comment pinned to a frame (or another layer) of a Figma Design file; the pin moves "
                       "with the frame. url is the frame's link with node-id (Copy link to selection); a branch's "
                       "link comments on the branch. x and y place the pin inside the frame, in pixels from its top "
                       "left corner (0, 0 when left out). The comment is visible to everyone with access to the file.",
        "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}, "message": {"type": "string"},
                                                         "x": {"type": "number", "minimum": 0},
                                                         "y": {"type": "number", "minimum": 0}},
                        "required": ["url", "message"]}},
}


class CommentError(Exception):
    """An answer for the agent; unless it says otherwise, nothing was posted."""


def _refusal(service: str, resp: httpx.Response) -> CommentError:
    try:
        body = resp.json()
        said = (body.get("error") or {}).get("message") if isinstance(body.get("error"), dict) else body.get("err")
    except ValueError:
        said = resp.text[:300]
    return CommentError(f"{service} refused it (HTTP {resp.status_code}): {said or 'no reason given'}. "
                        "Nothing was posted. On 403 or 404, the file may need sharing with the agent's account.")


def _quoted_range(content: list[dict], quote: str) -> tuple[int, int]:
    """The document indexes (UTF-16, end exclusive) of the one place the quote is found."""
    text, starts = [], []
    for run in _text_runs(content):
        index = run["startIndex"]
        for char in run["textRun"]["content"]:
            text.append(char)
            starts.append(index)
            index += len(char.encode("utf-16-le")) // 2
    joined = "".join(text)
    found = [m.start() for m in re.finditer(re.escape(quote), joined)]
    if len(found) != 1:
        raise CommentError(f"The quote is found {len(found)} times in this tab: quote "
                           f"{'more of it' if found else 'the text exactly as it reads'}. Nothing was posted.")
    last = found[0] + len(quote) - 1
    return starts[found[0]], starts[last] + len(joined[last].encode("utf-16-le")) // 2


def _text_runs(content: list[dict]):
    for element in content:
        for part in (element.get("paragraph") or {}).get("elements", []):
            if "textRun" in part:
                yield part
        for row in (element.get("table") or {}).get("tableRows", []):
            for cell in row.get("tableCells", []):
                yield from _text_runs(cell.get("content", []))


class Comments:
    def __init__(self, google_key: Path | None, figma_token: str | None, transport: httpx.BaseTransport | None = None):
        self.google = google_key and service_account.Credentials.from_service_account_file(
            google_key, scopes=["https://www.googleapis.com/auth/documents"])
        self.figma_token = figma_token
        self.http = httpx.Client(timeout=TIMEOUT, transport=transport)

    def tools(self) -> list[dict]:
        return [TOOLS[name] for name, ready in (("comment_on_text", self.google),
                                                ("comment_on_frame", self.figma_token)) if ready]

    def call(self, name: str, args: dict) -> dict:
        if name not in [tool["name"] for tool in self.tools()]:
            raise CommentError(f"No tool {name}.")
        message = str(args.get("message") or "").strip()
        if not message:
            raise CommentError("The message is empty.")
        if name == "comment_on_text":
            return self.on_text(str(args.get("url") or ""), str(args.get("quote") or ""), message)
        return self.on_frame(str(args.get("url") or ""), message, float(args.get("x") or 0), float(args.get("y") or 0))

    def on_text(self, url: str, quote: str, message: str) -> dict:
        parts = urlsplit(url.strip())
        doc = DOC_URL.match(parts.path) if parts.hostname == "docs.google.com" else None
        if not doc:
            raise CommentError("Not a Google Doc link (docs.google.com/document/d/...).")
        if not quote.strip():
            raise CommentError("The quote is empty: say which text the comment is about.")
        if not self.google.valid:
            self.google.refresh(Request())
        api = f"https://docs.googleapis.com/v1/documents/{doc.group(1)}"
        headers = {"Authorization": f"Bearer {self.google.token}"}
        resp = self.http.get(api, params={"includeTabsContent": "true"}, headers=headers)
        if resp.status_code >= 400:
            raise _refusal("Google Docs", resp)
        tab_id = parse_qs(parts.query).get("tab", [""])[0]
        tabs = [tab for tab in _all_tabs(resp.json().get("tabs", []))
                if tab_id in ("", tab["tabProperties"]["tabId"])]
        if not tabs:
            raise CommentError(f"The doc has no tab {tab_id}.")
        tab = tabs[0]
        start, end = _quoted_range(tab["documentTab"]["body"]["content"], quote)
        request = {"insertComment": {"content": message, "range": {
            "startIndex": start, "endIndex": end, "tabId": tab["tabProperties"]["tabId"]}}}
        try:
            resp = self.http.post(f"{api}:batchUpdate", json={"requests": [request]}, headers=headers)
        except httpx.TransportError:
            raise CommentError(LOST.format("Google Docs")) from None
        if resp.status_code >= 400:
            raise _refusal("Google Docs", resp)
        result = resp.json()
        if result.get("commentUpdateState") != "ALL_SAVED":
            raise CommentError(f"Google Docs did not save the comment ({result.get('commentUpdateState')}).")
        thread = result["replies"][0]["insertComment"]["commentThread"]
        return {"comment_id": thread["commentId"], "quote": thread.get("plainTextQuote"), "link": url}

    def on_frame(self, url: str, message: str, x: float, y: float) -> dict:
        parts = urlsplit(url.strip())
        path = FIGMA_URL.match(parts.path) if parts.hostname in ("figma.com", "www.figma.com") else None
        if not path:
            raise CommentError("Not a Figma Design link (figma.com/design/...).")
        node_id = unquote(parse_qs(parts.query).get("node-id", [""])[0]).replace("-", ":")
        if not NODE_ID.match(node_id):
            raise CommentError("The link has no node-id of a layer: copy the link to the frame itself.")
        if x < 0 or y < 0:
            raise CommentError("x and y count from the frame's top left corner, so they are not negative.")
        api = f"https://api.figma.com/v1/files/{path.group(2) or path.group(1)}"
        headers = {"X-Figma-Token": self.figma_token}
        resp = self.http.get(f"{api}/nodes", params={"ids": node_id, "depth": 1}, headers=headers)
        if resp.status_code >= 400:
            raise _refusal("Figma", resp)
        node = ((resp.json().get("nodes") or {}).get(node_id) or {}).get("document")
        if not node:
            raise CommentError(f"There is no layer {node_id} in this file. Nothing was posted.")
        body = {"message": message, "client_meta": {"node_id": node_id, "node_offset": {"x": x, "y": y}}}
        try:
            resp = self.http.post(f"{api}/comments", json=body, headers=headers)
        except httpx.TransportError:
            raise CommentError(LOST.format("Figma")) from None
        if resp.status_code >= 400:
            raise _refusal("Figma", resp)
        return {"comment_id": resp.json().get("id"), "layer": node.get("name"), "link": url}


def _all_tabs(tabs: list[dict]):
    for tab in tabs:
        yield tab
        yield from _all_tabs(tab.get("childTabs", []))


def serve(comments: Comments, stdin=sys.stdin, stdout=sys.stdout) -> None:
    """MCP over stdio: one JSON-RPC message per line."""
    for line in stdin:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:
            continue
        if method == "initialize":
            result = {"protocolVersion": (msg.get("params") or {}).get("protocolVersion") or PROTOCOL,
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "comments", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": comments.tools()}
        elif method == "tools/call":
            params = msg.get("params") or {}
            try:
                text, error = json.dumps(comments.call(str(params.get("name")), params.get("arguments") or {}),
                                         ensure_ascii=False), False
            except CommentError as exc:
                text, error = str(exc), True
            except Exception as exc:  # noqa: BLE001 - a tool failure is an answer to Claude, not a crash
                text, error = f"The tool failed ({type(exc).__name__}).", True
            result = {"content": [{"type": "text", "text": text}], "isError": error}
        else:
            result = {}
        stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}, ensure_ascii=False) + "\n")
        stdout.flush()


def main() -> None:
    key = os.environ.get("GOOGLE_SERVICE_ACCOUNT_KEY_FILE")
    token = os.environ.get("FIGMA_TOKEN_FILE")
    serve(Comments(Path(key) if key else None, Path(token).read_text().strip() if token else None))
