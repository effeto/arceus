"""The agent's comments: on a quoted piece of a Google Doc and on a Figma frame, through the `comments` MCP server,
never without one clear target, with the credentials kept from the agent's own tools."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from arceus_runner.comments_mcp import CommentError, Comments, serve
from arceus_runner.config import Config
from arceus_runner.engine import Engine

from .conftest import example_raw

DOC = "https://docs.google.com/document/d/1VSIpIx_Z-2u/edit?tab=t.1"
FRAME_LINK = "https://www.figma.com/design/AbC123/Shop?node-id=12-34&t=x"


def _paragraph(start: int, *texts: str) -> dict:
    elements = []
    for text in texts:
        end = start + len(text.encode("utf-16-le")) // 2
        elements.append({"startIndex": start, "endIndex": end, "textRun": {"content": text}})
        start = end
    return {"paragraph": {"elements": elements}}


def _tab(tab_id: str, *content: dict, children: tuple = ()) -> dict:
    return {"tabProperties": {"tabId": tab_id}, "documentTab": {"body": {"content": list(content)}},
            "childTabs": list(children)}


TABS = [_tab("t.0", _paragraph(1, "Pay now\n")),
        _tab("t.1", _paragraph(1, "😀 Pay ", "now", " or later\n"),
             {"table": {"tableRows": [{"tableCells": [{"content": [_paragraph(20, "Total due\n")]}]}]}})]


class FakeApis:
    def __init__(self, tabs=TABS, saved="ALL_SAVED", status=200, node=True):
        self.tabs, self.saved, self.status, self.node = tabs, saved, status, node
        self.posts: list[tuple[str, dict]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "The caller does not have permission"}})
        if request.method == "POST":
            body = json.loads(request.content)
            self.posts.append((request.url.path, body))
            if request.url.host == "api.figma.com":
                return httpx.Response(200, json={"id": "77"})
            thread = {"commentId": "c1", "plainTextQuote": "Pay now"}
            return httpx.Response(200, json={"replies": [{"insertComment": {"commentThread": thread}}],
                                             "commentUpdateState": self.saved})
        if request.url.host == "api.figma.com":
            ids = request.url.params["ids"]
            return httpx.Response(200, json={"nodes": {ids: {"document": {"name": "Checkout"}} if self.node else None}})
        return httpx.Response(200, json={"tabs": self.tabs})


def _comments(fake: FakeApis, google: bool = True, figma: bool = True) -> Comments:
    comments = Comments(None, "figd_token" if figma else None, transport=httpx.MockTransport(fake))
    if google:
        comments.google = SimpleNamespace(valid=True, token="ya29")
    return comments


def test_the_quote_is_highlighted_where_it_is_in_the_tab_the_link_names():
    fake = FakeApis()
    result = _comments(fake).call("comment_on_text", {"url": DOC, "quote": "Pay now", "message": "Which currency?"})
    # The emoji takes two UTF-16 units, and the quote runs over two text runs.
    assert fake.posts == [("/v1/documents/1VSIpIx_Z-2u:batchUpdate", {"requests": [{"insertComment": {
        "content": "Which currency?", "range": {"startIndex": 4, "endIndex": 11, "tabId": "t.1"}}}]})]
    assert result == {"comment_id": "c1", "quote": "Pay now", "link": DOC}


def test_text_in_a_table_and_in_a_child_tab_is_found():
    fake = FakeApis(tabs=[_tab("t.0", _paragraph(1, "x\n"), children=(TABS[1],))])
    _comments(fake).call("comment_on_text", {"url": DOC, "quote": "due", "message": "m"})
    assert fake.posts[0][1]["requests"][0]["insertComment"]["range"] == {"startIndex": 26, "endIndex": 29,
                                                                          "tabId": "t.1"}


@pytest.mark.parametrize("quote, said", [("o", "found 3 times"), ("Pay later", "found 0 times")])
def test_a_quote_found_twice_or_not_at_all_posts_nothing(quote, said):
    fake = FakeApis()
    with pytest.raises(CommentError, match=said):
        _comments(fake).call("comment_on_text", {"url": DOC, "quote": quote, "message": "m"})
    assert fake.posts == []


def test_a_comment_google_did_not_save_is_an_error():
    with pytest.raises(CommentError, match="did not save"):
        _comments(FakeApis(saved="ALL_FAILED_UNKNOWN_REASON")).call(
            "comment_on_text", {"url": DOC, "quote": "Pay now", "message": "m"})


def test_no_access_is_said_with_googles_words():
    with pytest.raises(CommentError, match="HTTP 403.*does not have permission.*sharing"):
        _comments(FakeApis(status=403)).call("comment_on_text", {"url": DOC, "quote": "Pay now", "message": "m"})


def test_the_figma_comment_is_pinned_to_the_frame_at_the_point_inside_it():
    fake = FakeApis()
    result = _comments(fake).call("comment_on_frame", {"url": FRAME_LINK, "message": "Cut text", "x": 40, "y": 8})
    assert fake.posts == [("/v1/files/AbC123/comments", {"message": "Cut text", "client_meta": {
        "node_id": "12:34", "node_offset": {"x": 40.0, "y": 8.0}}})]
    assert result == {"comment_id": "77", "layer": "Checkout", "link": FRAME_LINK}


def test_a_branch_link_comments_on_the_branch():
    fake = FakeApis()
    _comments(fake).call("comment_on_frame", {"url": "https://www.figma.com/design/AbC123/branch/Br9/Shop?node-id=1-2",
                                              "message": "m"})
    assert fake.posts[0][0] == "/v1/files/Br9/comments"


@pytest.mark.parametrize("url, said", [("https://www.figma.com/design/AbC123/Shop", "no node-id"),
                                       ("https://www.figma.com/board/AbC123/Jam?node-id=1-2", "Not a Figma Design")])
def test_a_link_without_one_frame_posts_nothing(url, said):
    fake = FakeApis()
    with pytest.raises(CommentError, match=said):
        _comments(fake).call("comment_on_frame", {"url": url, "message": "m"})
    assert fake.posts == []


def test_a_deleted_layer_posts_nothing():
    fake = FakeApis(node=False)
    with pytest.raises(CommentError, match="no layer 12:34"):
        _comments(fake).call("comment_on_frame", {"url": FRAME_LINK, "message": "m"})
    assert fake.posts == []


def test_a_lost_answer_is_not_posted_again():
    def lose(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            raise httpx.ReadTimeout("lost", request=request)
        return FakeApis()(request)

    comments = _comments(FakeApis())
    comments.http = httpx.Client(transport=httpx.MockTransport(lose))
    with pytest.raises(CommentError, match="Do not post it again"):
        comments.call("comment_on_frame", {"url": FRAME_LINK, "message": "m"})


def test_only_the_tools_with_a_credential_are_offered_over_stdio():
    lines = [{"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
              "params": {"name": "comment_on_text", "arguments": {"url": DOC, "quote": "x", "message": "m"}}}]
    out = io.StringIO()
    serve(_comments(FakeApis(), google=False), io.StringIO("\n".join(json.dumps(line) for line in lines)), out)
    listed, called = (json.loads(line)["result"] for line in out.getvalue().splitlines())
    assert [tool["name"] for tool in listed["tools"]] == ["comment_on_frame"]
    assert called["isError"] is True


def _engine(tmp_path: Path, servers: dict) -> Engine:
    mcp = tmp_path / "mcp.json"
    mcp.write_text(json.dumps({"mcpServers": servers}))
    raw = example_raw()
    raw["bulava"]["mcp_config"] = str(mcp)
    raw["paths"] = {"secrets": str(tmp_path / "secrets.env"), "bulava_env": str(tmp_path / "bulava.env"),
                    "db": str(tmp_path / "runner.db")}
    return Engine(Config.model_validate(raw))


def test_an_unattended_run_may_use_the_comments_server_and_its_tools_never_read_the_credentials(tmp_path):
    key, token = tmp_path / "google" / "service-account.json", tmp_path / "figma" / "token"
    engine = _engine(tmp_path, {
        "google": {"command": "workspace-mcp", "env": {"GOOGLE_SERVICE_ACCOUNT_KEY_FILE": str(key)}},
        "comments": {"command": "arceus-comments-mcp",
                     "env": {"GOOGLE_SERVICE_ACCOUNT_KEY_FILE": str(key), "FIGMA_TOKEN_FILE": str(token)}}})
    assert engine.env()["SUPERVISOR_ALLOW_TOOLS"] == "google,comments"
    hidden = engine.env()["SUPERVISOR_SERVER_EXTRA_SECRET_PATHS"].split()
    assert str(tmp_path / "google") in hidden and str(tmp_path / "figma") in hidden
