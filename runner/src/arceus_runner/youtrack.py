"""YouTrack as Arceus's issue tracker: the provider that ships with it (integrations.IssueTracker).

Three layers, top to bottom: the `tracker: {type: youtrack}` config section (YouTrackConfig), the
adapter the runner's flow calls (YouTrackTracker), and the REST client with only the calls it needs
(YouTrack, YouTrackWriter). A new tracker can follow the same shape.

Collections are paged with $top/$skip (YouTrack returns 42 items by default
without $top); the activity stream is paged with its cursor.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from urllib.parse import quote, urlsplit

from pydantic import Field, field_validator

from arceus_runner.checks import Check
from arceus_runner.config import HttpConfig, IssueTrackerConfig, _url
from arceus_runner.http import AuthError, ServiceClient, ServiceError, json_body
from arceus_runner.integrations import Attachment, Comment, Dependency, Issue, IssueDetails, Trigger, TrackerType

PAGE = 100
UPLOAD_TIMEOUT = 120  # seconds: a recording is megabytes, more than the usual read timeout allows
DOWNLOAD_SECONDS = 120  # one attachment, whole
# YouTrack's own link types, by the names it ships them with. A directed one reads one way from each side: on a ticket,
# Depend INWARD ("depends on") lists what it depends on, OUTWARD ("is required for") what depends on it; Subtask
# OUTWARD ("parent for") lists its subtasks, INWARD ("subtask of") its parent.
DEPEND = "Depend"
SUBTASK = "Subtask"


@dataclass(frozen=True)
class TagEvent:
    activity_id: str
    author: str
    timestamp: int  # ms since epoch, as YouTrack reports it


def last_tag_setter(activities: Iterable[dict], tag: str) -> TagEvent | None:
    """From an issue's tag changes, oldest first, the one that put `tag` on last; None when a later one took it off or
    none put it on. The assistant reads its tickets' history with this too."""
    last: TagEvent | None = None
    for a in activities:
        added = {t.get("name") for t in (a.get("added") or []) if isinstance(t, dict)}
        removed = {t.get("name") for t in (a.get("removed") or []) if isinstance(t, dict)}
        if tag in removed:
            last = None
        if tag in added:
            last = TagEvent(activity_id=a["id"], author=(a.get("author") or {}).get("login") or "",
                            timestamp=int(a.get("timestamp") or 0))
    return last


def mentions(bot: str) -> re.Pattern:
    """`@login` as YouTrack writes a mention, in any case: not part of an e-mail address or of a longer login, which
    may go on with a dot (`@agent.smith` is not `@agent`)."""
    return re.compile(rf"(?<![\w.@-])@{re.escape(bot)}(?![\w-]|\.\w)", re.IGNORECASE)


def query_value(v: str) -> str:
    """Quote a value for YouTrack search syntax: {To Do} is safe for spaces and dashes."""
    if "}" in v:
        raise ValueError(f"cannot use {v!r} in a YouTrack query")
    return "{" + v + "}"


def _ordinal(value: object) -> int | None:
    o = value.get("ordinal") if isinstance(value, dict) else None
    return o if isinstance(o, int) and not isinstance(o, bool) else None


def field_order(custom_fields: list[dict], names: Sequence[str]) -> tuple[tuple[int | None, str], ...]:
    """An issue's values of the fields `names`, in that order, for Issue.order: each the value's place in the field's
    list (its `ordinal`, 0 first) and its name; (None, "") for a field that is empty or missing. A field of several
    values counts by the most urgent of them. A value with no place in a list (a field of text or numbers, which
    check_youtrack refuses) keeps its name and counts as empty."""
    by_name = {f.get("name"): f.get("value") for f in custom_fields if isinstance(f, dict)}
    out: list[tuple[int | None, str]] = []
    for name in names:
        value = by_name.get(name)
        values = [v for v in (value if isinstance(value, list) else [value]) if v is not None]
        placed = [v for v in values if _ordinal(v) is not None]
        if placed:
            top = min(placed, key=_ordinal)
            out.append((_ordinal(top), str(top.get("name") or "")))
        elif values:
            v = values[0]
            out.append((None, str(v.get("name") or "") if isinstance(v, dict) else str(v)))
        else:
            out.append((None, ""))
    return tuple(out)


def linked(links: object, link_type: str, direction: str) -> list[dict]:
    """From an issue's `links` (an entry for each link type and direction, empty ones too), the issues it is linked to
    by `link_type` in `direction`, in YouTrack's order and each once. An issue without a key is left out; one the bot
    may not see YouTrack does not list at all."""
    found: dict[str, dict] = {}
    for link in links if isinstance(links, list) else []:
        if not isinstance(link, dict) or link.get("direction") != direction \
                or (link.get("linkType") or {}).get("name") != link_type:
            continue
        for i in link.get("issues") or []:
            if isinstance(i, dict) and i.get("idReadable"):
                found.setdefault(i["idReadable"], i)
    return list(found.values())


class YouTrack:
    def __init__(self, client: ServiceClient):
        self.c = client

    def paged(self, path: str, params: dict | None = None, page: int = PAGE) -> Iterator[dict]:
        skip = 0
        while True:
            batch = self.c.get_json(path, {**(params or {}), "$top": page, "$skip": skip})
            if not isinstance(batch, list):
                raise ValueError(f"YouTrack {path}: expected a list, got {type(batch).__name__}")
            yield from batch
            if len(batch) < page:
                return
            skip += page

    def me(self) -> dict:
        return self.c.get_json("/api/users/me", {"fields": "id,login,name,banned"})

    def find_project(self, short_name: str) -> dict | None:
        for p in self.paged("/api/admin/projects", {"fields": "id,shortName,name,archived"}):
            if p.get("shortName") == short_name:
                return p
        return None

    def project_fields(self, project_id: str) -> list[dict]:
        fields = "id,$type,field(name),bundle(values(name,ordinal,archived))"
        return list(self.paged(f"/api/admin/projects/{quote(project_id)}/customFields", {"fields": fields}))

    def tag_names(self) -> set[str]:
        return {t["name"] for t in self.paged("/api/tags", {"fields": "id,name"}) if t.get("name")}

    def link_types(self) -> dict[str, bool]:
        """Every link type between issues by name, and whether it is directed (reads one way from each side)."""
        return {t["name"]: bool(t.get("directed"))
                for t in self.paged("/api/issueLinkTypes", {"fields": "name,directed"}) if t.get("name")}

    def user_exists(self, login: str) -> bool:
        params = {"fields": "login,banned", "query": login}
        return any(u.get("login") == login and not u.get("banned") for u in self.paged("/api/users", params))

    def search(self, query: str, order: Sequence[str] = ()) -> Iterator[Issue]:
        """`order`: fields whose values each issue comes with (Issue.order), read in the same request."""
        fields = "id,idReadable,summary,created,updated"
        if order:
            fields += ",customFields(name,value(name,ordinal))"
        for i in self.paged("/api/issues", {"fields": fields, "query": query}):
            yield Issue(
                db_id=i["id"],
                key=i["idReadable"],
                summary=i.get("summary") or "",
                created=int(i.get("created") or 0),
                updated=int(i.get("updated") or 0),
                order=field_order(i.get("customFields") or [], order) if order else (),
            )

    def queued_issues(self, project: str, tag: str, state_field: str, state: str,
                      order: Sequence[str] = ()) -> list[Issue]:
        q = (
            f"project: {query_value(project)} tag: {query_value(tag)} "
            f"{state_field}: {query_value(state)} sort by: created asc"
        )
        return list(self.search(q, order))

    def issues_in_state(self, project: str, state_field: str, state: str) -> list[Issue]:
        q = f"project: {query_value(project)} {state_field}: {query_value(state)} sort by: updated desc"
        return list(self.search(q))

    def tag_activities(self, issue_id: str) -> Iterator[dict]:
        """All tag changes of an issue, oldest first, following the cursor to the end."""
        return self._activities(issue_id, "TagsCategory", "id,timestamp,author(login),added(name),removed(name)")

    def field_activities(self, issue_id: str) -> Iterator[dict]:
        """All changes of an issue's custom fields, oldest first, each with the field's name (`presentation`) and the
        values it added and removed."""
        return self._activities(issue_id, "CustomFieldCategory", "id,field(presentation),added(name),removed(name)")

    def _activities(self, issue_id: str, category: str, fields: str) -> Iterator[dict]:
        """The issue's history of one category, oldest first, following the cursor to the end."""
        fields = f"afterCursor,hasAfter,activities({fields})"
        cursor: str | None = None
        while True:
            params = {"categories": category, "fields": fields, "$top": PAGE}
            if cursor:
                params["cursor"] = cursor
            page = self.c.get_json(f"/api/issues/{quote(issue_id)}/activitiesPage", params)
            yield from page.get("activities") or []
            if not page.get("hasAfter") or not page.get("afterCursor"):
                return
            cursor = page["afterCursor"]

    def tag_setter(self, issue_id: str, tag: str) -> TagEvent | None:
        """Who put the tag on most recently. None if the tag is not on the issue per history."""
        return last_tag_setter(self.tag_activities(issue_id), tag)


@dataclass(frozen=True)
class YouTrackIssue:
    db_id: str
    key: str
    summary: str
    description: str
    fields: dict[str, list[str]]  # custom field name -> value names (logins for users)
    writers: tuple[str, ...] = ()  # who reported it and who changed it last: the text may be theirs
    parent: str = ""  # the issue this one is a subtask of
    resolved: bool = False  # YouTrack set `resolved`: the issue is in a state its project marks as resolved
    depends_on: tuple[Dependency, ...] = ()  # its Depend INWARD issues, each resolved or not
    subtasks: tuple[Dependency, ...] = ()  # its Subtask OUTWARD issues, each resolved or not


def _value_names(value: object) -> list[str]:
    items = value if isinstance(value, list) else [value]
    out = []
    for v in items:
        if isinstance(v, dict):
            name = v.get("name") or v.get("login") or v.get("text")
            if name:
                out.append(str(name))
        elif v is not None:
            out.append(str(v))
    return out


class YouTrackWriter(YouTrack):
    """The calls that change an issue. Each one is safe to repeat."""

    def __init__(self, client: ServiceClient):
        super().__init__(client)
        self._tag_ids: dict[str, str] = {}

    def issue(self, issue_id: str) -> YouTrackIssue:
        data = self.c.get_json(
            f"/api/issues/{quote(issue_id)}",
            {"fields": "id,idReadable,summary,description,resolved,reporter(login),updater(login),"
                       "customFields(name,value(name,login,text)),parent(issues(idReadable)),"
                       "links(direction,linkType(name),issues(idReadable,resolved))"},
        )
        fields = {f["name"]: _value_names(f.get("value")) for f in data.get("customFields") or [] if f.get("name")}
        writers = tuple(dict.fromkeys(u["login"] for u in (data.get("reporter"), data.get("updater"))
                                      if isinstance(u, dict) and u.get("login")))
        parents = [i.get("idReadable") for i in (data.get("parent") or {}).get("issues") or [] if i.get("idReadable")]
        links = data.get("links")
        return YouTrackIssue(data["id"], data["idReadable"], data.get("summary") or "", data.get("description") or "",
                             fields, writers, parents[0] if parents else "", data.get("resolved") is not None,
                             depends_on=tuple(Dependency(i["idReadable"], i.get("resolved") is not None)
                                              for i in linked(links, DEPEND, "INWARD")),
                             subtasks=tuple(Dependency(i["idReadable"], i.get("resolved") is not None)
                                            for i in linked(links, SUBTASK, "OUTWARD")))

    def comments(self, issue_id: str) -> list[Comment]:
        fields = "id,text,created,author(login),deleted"
        return [
            Comment(c["id"], c.get("text") or "", (c.get("author") or {}).get("login") or "", int(c.get("created") or 0))
            for c in self.paged(f"/api/issues/{quote(issue_id)}/comments", {"fields": fields})
            if not c.get("deleted")
        ]

    def attachments(self, issue_id: str) -> list[Attachment]:
        """The issue's own files and its comments' (`comment` says which), drafts and removed ones left out."""
        fields = "id,name,mimeType,size,created,author(login),url,comment(id),removed,draft"
        out = [
            Attachment(a["id"], a.get("name") or "", a.get("mimeType") or "", int(a.get("size") or 0),
                       (a.get("author") or {}).get("login") or "", int(a.get("created") or 0),
                       (a.get("comment") or {}).get("id"), a.get("url") or "")
            for a in self.paged(f"/api/issues/{quote(issue_id)}/attachments", {"fields": fields})
            if not a.get("removed") and not a.get("draft")
        ]
        return sorted(out, key=lambda a: (a.created, a.id))

    def add_comment(self, issue_id: str, text: str) -> tuple[str, int]:
        resp = self.c.request("POST", f"/api/issues/{quote(issue_id)}/comments", params={"fields": "id,created"},
                              json={"text": text})
        data = json_body(resp)
        return data["id"], int(data.get("created") or 0)

    def update_comment(self, issue_id: str, comment_id: str, text: str) -> None:
        """Replace the text of a comment (the bot's own): the same id, so a link to it stays good."""
        self.c.request("POST", f"/api/issues/{quote(issue_id)}/comments/{quote(comment_id)}", params={"fields": "id"},
                       json={"text": text})

    def attach_to_comment(self, issue_id: str, comment_id: str, name: str, data: bytes, mime: str) -> None:
        self.c.request("POST", f"/api/issues/{quote(issue_id)}/comments/{quote(comment_id)}/attachments",
                       params={"fields": "id,name"}, files={"file": (name, data, mime)}, timeout=UPLOAD_TIMEOUT)

    def react(self, issue_id: str, comment_id: str, reaction: str, bot: str) -> None:
        path = f"/api/issues/{quote(issue_id)}/comments/{quote(comment_id)}/reactions"
        if any(r.get("reaction") == reaction and (r.get("author") or {}).get("login") == bot
               for r in self.paged(path, {"fields": "reaction,author(login)"})):
            return  # put there before a crash or a failure: one is enough
        self.c.request("POST", path, params={"fields": "id"}, json={"reaction": reaction})

    def set_state(self, issue_id: str, field: str, state: str) -> None:
        self.c.request("POST", f"/api/issues/{quote(issue_id)}", params={"fields": "id"}, json={
            "customFields": [{"name": field, "$type": "StateIssueCustomField", "value": {"name": state}}]})

    def set_assignee(self, issue_id: str, field: str, login: str) -> None:
        self.c.request("POST", f"/api/issues/{quote(issue_id)}", params={"fields": "id"}, json={
            "customFields": [{"name": field, "$type": "SingleUserIssueCustomField", "value": {"login": login}}]})

    def tag_id(self, name: str) -> str:
        if name not in self._tag_ids:
            for t in self.paged("/api/tags", {"fields": "id,name", "query": name}):
                if t.get("name") == name:
                    self._tag_ids[name] = t["id"]
                    break
            else:
                raise LookupError(f"YouTrack tag {name!r} not found")
        return self._tag_ids[name]

    def issue_tags(self, issue_id: str) -> set[str]:
        return {t["name"] for t in self.paged(f"/api/issues/{quote(issue_id)}/tags", {"fields": "id,name"})}

    def add_tag(self, issue_id: str, name: str) -> None:
        if name not in self.issue_tags(issue_id):
            self.c.request("POST", f"/api/issues/{quote(issue_id)}/tags", params={"fields": "id"},
                           json={"id": self.tag_id(name)})

    def remove_tag(self, issue_id: str, name: str) -> None:
        if name in self.issue_tags(issue_id):
            self.c.request("DELETE", f"/api/issues/{quote(issue_id)}/tags/{quote(self.tag_id(name))}")


# -- the issue tracker ------------------------------------------------------------------------------


class YouTrackConfig(IssueTrackerConfig):
    url: str
    project: str = Field(min_length=1)  # short name (ID) of the YouTrack project
    token_env: str = "YOUTRACK_TOKEN"
    state_field: str = "State"  # the project's state field; `states` are its values
    assignee_field: str | None = "Assignee"  # set to the bot when a task is taken; null to leave it

    _check_url = field_validator("url")(_url)


class YouTrackTracker:
    """integrations.IssueTracker on YouTrack: the queue tag and state from a search, the tag's author from
    the issue's activity stream, states in a custom field."""

    name = "youtrack"
    label = "YouTrack"
    engine_source = "youtrack"
    supports_attachments = True
    reads_attachments = True

    def __init__(self, cfg: YouTrackConfig, client: ServiceClient):
        self.cfg = cfg
        self.client = client
        self.api = YouTrackWriter(client)
        self._mention = mentions(cfg.bot_user)

    def identity(self) -> str:
        return f"youtrack {self.cfg.url} project {self.cfg.project}"

    def describe(self) -> str:
        return f"YouTrack at {self.cfg.url}, project {self.cfg.project}"

    def queued(self) -> list[Issue]:
        c = self.cfg
        return self.api.queued_issues(c.project, c.tags.queue, c.state_field, c.states.queued, c.queue_order)

    def in_state(self, state: str) -> list[Issue]:
        return self.api.issues_in_state(self.cfg.project, self.cfg.state_field, state)

    def trigger(self, issue: Issue) -> Trigger | None:
        event = self.api.tag_setter(issue.db_id, self.cfg.tags.queue)
        return Trigger(event.activity_id, event.author, event.timestamp) if event else None

    def issue(self, key: str) -> IssueDetails:
        i = self.api.issue(key)
        return IssueDetails(i.db_id, i.key, i.summary, i.description, (i.fields.get(self.cfg.state_field) or [""])[0],
                            i.writers, i.parent, i.resolved, depends_on=i.depends_on, subtasks=i.subtasks)

    def was_in_state(self, db_id: str, state: str) -> bool:
        """Whether the issue's history shows it in `state` at some time (State changes, any author): moved into it, or
        moved out of it (an issue created in that state has no change into it)."""
        return any((a.get("field") or {}).get("presentation") == self.cfg.state_field
                   and any(isinstance(v, dict) and v.get("name") == state
                           for v in (a.get("added") or []) + (a.get("removed") or []))
                   for a in self.api.field_activities(db_id))

    def tags(self, db_id: str) -> set[str]:
        return self.api.issue_tags(db_id)

    def tag_author(self, db_id: str, tag: str) -> str | None:
        event = self.api.tag_setter(db_id, tag)
        return event.author or None if event else None

    def add_tag(self, db_id: str, name: str) -> None:
        self.api.add_tag(db_id, name)

    def remove_tag(self, db_id: str, name: str) -> None:
        self.api.remove_tag(db_id, name)

    def set_state(self, db_id: str, state: str) -> None:
        self.api.set_state(db_id, self.cfg.state_field, state)

    def assign_to_bot(self, db_id: str) -> None:
        if self.cfg.assignee_field:
            self.api.set_assignee(db_id, self.cfg.assignee_field, self.cfg.bot_user)

    def comments(self, db_id: str) -> list[Comment]:
        return self.api.comments(db_id)

    def add_comment(self, db_id: str, text: str) -> tuple[str, int]:
        return self.api.add_comment(db_id, text)

    def edit_comment(self, db_id: str, comment_id: str, text: str) -> None:
        self.api.update_comment(db_id, comment_id, text)

    def attachments(self, db_id: str) -> list[Attachment]:
        return self.api.attachments(db_id)

    def react(self, db_id: str, comment_id: str, reaction: str) -> None:
        self.api.react(db_id, comment_id, reaction, self.cfg.bot_user)

    def download(self, attachment: Attachment, limit: int) -> bytes:
        return self.client.download(self.file_path(attachment.ref), what=f"GET attachment {attachment.id}",
                                    limit=limit, seconds=DOWNLOAD_SECONDS)

    def file_path(self, url: str) -> str:
        """An attachment's `url` as a path below the configured address. YouTrack gives it relative to the host
        with the installation's own prefix (`/youtrack/api/files/…?sign=…`), and the client already has that
        prefix. Anything that leads off the configured server is refused: the bot's token goes with the request."""
        base = urlsplit(self.cfg.url)
        u = urlsplit(url)
        prefix = base.path.rstrip("/")
        if (u.scheme or u.netloc) and (u.scheme, u.netloc) != (base.scheme, base.netloc) \
                or not u.path.startswith("/") or ".." in u.path.split("/"):
            raise ValueError("the attachment's address is not on the configured YouTrack")
        path = u.path[len(prefix):] if prefix and u.path.startswith(prefix + "/") else u.path
        if not path.startswith("/api/files/"):
            raise ValueError("the attachment's address is not a YouTrack file")
        return path + (f"?{u.query}" if u.query else "")

    def attach(self, db_id: str, comment_id: str, name: str, data: bytes, mime: str) -> None:
        self.api.attach_to_comment(db_id, comment_id, name, data, mime)

    def attachment_markdown(self, name: str, caption: str, width: int | None = None) -> str:
        # YouTrack shows a comment's own attachment in place when the text names it: images and a video player.
        # A sized image is a preview: `{width=}` scales its height with it, and a click opens the original in
        # YouTrack's own viewer. No link goes around it: the name in a link becomes the file's signed address,
        # a download, and the click then saves the file as well as opening the viewer.
        if not width:
            return f"![{caption}]({name})"
        return f"![{caption}]({name}){{width={width}}}"

    def attachment_link(self, name: str, caption: str) -> str:
        # The name is resolved the same way in a link: to the file's signed address, opened in a new tab.
        return f"[Open the screenshot: {caption}]({name})"

    def issue_url(self, key: str) -> str:
        return f"{self.cfg.url}/issue/{key}"

    def mention(self, user: str) -> str:
        return f"@{user}"

    def mentions_bot(self, text: str) -> bool:
        return bool(self._mention.search(text))

    def user_exists(self, login: str) -> bool:
        return self.api.user_exists(login)

    def check(self) -> list[Check]:
        return check_youtrack(self.cfg, self.api)


def youtrack_client(cfg: YouTrackConfig, token: str, http: HttpConfig, transport=None) -> ServiceClient:
    return ServiceClient("youtrack", cfg.url, {"Authorization": f"Bearer {token}", "Accept": "application/json"},
                         http, transport=transport)


def check_youtrack(c: YouTrackConfig, yt: YouTrack) -> list[Check]:
    """Every mistake in the section on its own line: the token, the bot, the project, its states and tags, and the
    link types a ticket's dependencies and subtasks are read by."""
    out: list[Check] = []
    try:
        me = yt.me()
    except AuthError as e:
        return [Check("youtrack.auth", "fail", str(e))]
    except ServiceError as e:
        return [Check("youtrack.reachable", "fail", str(e))]
    if me.get("login") != c.bot_user:
        out.append(Check("youtrack.bot_user", "fail",
                         f"token belongs to {me.get('login')!r}, config says {c.bot_user!r}"))
    else:
        out.append(Check("youtrack.bot_user", "ok", c.bot_user))

    project = yt.find_project(c.project)
    if not project:
        out.append(Check("youtrack.project", "fail", f"project {c.project!r} not found or not visible to the bot"))
        return out
    if project.get("archived"):
        out.append(Check("youtrack.project", "fail", f"project {c.project!r} is archived"))
        return out
    out.append(Check("youtrack.project", "ok", f"{c.project} ({project.get('name')})"))

    fields = {f["field"]["name"]: f for f in yt.project_fields(project["id"]) if f.get("field")}

    def bundle_values(field: dict) -> list[str]:
        return [v["name"] for v in ((field.get("bundle") or {}).get("values") or []) if not v.get("archived")]

    state = fields.get(c.state_field)
    if not state:
        out.append(Check("youtrack.state_field", "fail",
                         f"field {c.state_field!r} not in project; fields: {', '.join(sorted(fields))}"))
    else:
        values = bundle_values(state)
        for key in ("queued", "in_progress", "code_review", "merged", "answered"):
            want = c.states.answered_state if key == "answered" else getattr(c.states, key)
            if want is None:
                continue
            if want in values:
                out.append(Check(f"youtrack.states.{key}", "ok", want))
            elif key == "merged" and "merged" not in c.states.model_fields_set:
                out.append(Check(f"youtrack.states.{key}", "warn",
                                 f"the default {want!r} is not a {c.state_field} value, so merged tickets stay where "
                                 f"they are; set tracker.states.merged to this board's column or null. Available: "
                                 f"{', '.join(values)}"))
            else:
                out.append(Check(f"youtrack.states.{key}", "fail",
                                 f"{want!r} is not a {c.state_field} value; available: {', '.join(values)}"))

    for name in c.queue_order:
        out.append(_queue_order_check(name, fields.get(name), sorted(fields)))

    tags = yt.tag_names()
    for key in ("queue", "needs_input", "failed", "research"):
        want = getattr(c.tags, key)
        if want in tags:
            out.append(Check(f"youtrack.tags.{key}", "ok", want))
        elif key == "research":
            # Only research tickets need it: everything else works without, so it is not a reason to stop.
            out.append(Check(f"youtrack.tags.{key}", "warn",
                             f"tag {want!r} does not exist or is not shared with {c.bot_user}, so nobody can ask "
                             "the agent a research question; create it to use research tickets"))
        else:
            out.append(Check(f"youtrack.tags.{key}", "fail",
                             f"tag {want!r} does not exist or is not shared with {c.bot_user}"))
    for step in type(c.tags_on).model_fields:
        names = getattr(c.tags_on, step).names
        if not names:
            continue
        missing = [n for n in names if n not in tags]
        if missing:
            # Only those tags are skipped (event ticket_tag_refused): the tasks themselves end as before.
            out.append(Check(f"youtrack.tags_on.{step}", "warn",
                             f"tags {missing} do not exist or are not shared with {c.bot_user}, so they are not "
                             f"set when a ticket is {step}; create them in YouTrack"))
        else:
            out.append(Check(f"youtrack.tags_on.{step}", "ok", ", ".join(names)))
    out += _link_checks(yt)
    return out


def _queue_order_check(name: str, field: dict | None, known: list[str]) -> Check:
    """A field of tracker.queue_order: in the project, with a list of values, and the order the queue takes from it."""
    check = f"youtrack.queue_order.{name}"
    if field is None:
        return Check(check, "fail", f"field {name!r} not in project; fields: {', '.join(known)}")
    values = [v for v in ((field.get("bundle") or {}).get("values") or []) if _ordinal(v) is not None]
    if not values:
        return Check(check, "fail", f"field {name!r} has no list of values to order the queue by "
                                    f"({field.get('$type') or 'unknown type'}); name an enum or state field")
    names = [f"{v.get('name')}{' (archived)' if v.get('archived') else ''}" for v in sorted(values, key=_ordinal)]
    return Check(check, "ok", f"first {' > '.join(names)}, then tickets with no {name}")


# The link types `check` looks for: its line, the type, which way it reads, what the runner reads by it, and what is
# lost without it.
LINK_CHECKS = (
    ("youtrack.links.depend", DEPEND, "which ticket depends on which", "dependencies between tickets",
     "a ticket is taken without waiting for those it depends on"),
    ("youtrack.links.subtask", SUBTASK, "which ticket is a subtask of which", "a feature's subtasks",
     "a feature the agent built through its subtasks counts as ready only once it is resolved"),
)


def _link_checks(yt: YouTrack) -> list[Check]:
    """YouTrack's link types for "depends on" and for subtasks, directed, under the names it ships them with, from one
    read of the link types. Without Depend the runner reads no dependencies between tickets; without Subtask no
    feature's subtasks (a ticket's parent is read without it). Only warnings: everything else works without them."""
    try:
        types = yt.link_types()
    except ServiceError as e:
        return [Check(check, "warn", f"cannot read the link types ({e}), so it is not known whether {what} are read")
                for check, _, _, what, _ in LINK_CHECKS]
    return [_link_check(types, *link) for link in LINK_CHECKS]


def _link_check(types: dict[str, bool], check: str, name: str, way: str, what: str, lost: str) -> Check:
    if name not in types:
        return Check(check, "warn", f"no link type {name!r}, so {what} are not read and {lost}; YouTrack ships it "
                                    "under this name, so give a renamed one its name back. Link types: "
                                    f"{', '.join(sorted(types))}")
    if not types[name]:
        return Check(check, "warn", f"link type {name!r} is not directed, so it does not say {way} and {what} are "
                                    "not read")
    return Check(check, "ok", name)


def _build(cfg: YouTrackConfig, token: str, http: HttpConfig, transport=None) -> YouTrackTracker:
    return YouTrackTracker(cfg, youtrack_client(cfg, token, http, transport))


TRACKER = TrackerType(config=YouTrackConfig, build=_build)
