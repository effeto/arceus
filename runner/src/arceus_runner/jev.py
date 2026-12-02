"""TypeSafe's Jev as the relevance classifier (`relevance.provider: jev`): how likely a person's comment is meant for
the agent.

Jev answers typed questions about a state instead of writing text. The runner asks one `noul` question about each
comment, "is it for the agent", and gets a probability from 0 to 1 with the exact version of the model that gave it;
relevance.py makes the decision. Plain HTTP through http.ServiceClient (the `jev` service, with its own pause after
429, 5xx and timeouts, and ten minutes after a refused key: calls in a pause are no answer), no SDK.

- The state is structured: the task, the accounts the agent writes from (people call it by those names), the
  messages the comment follows with the agent's own marked, what the agent last said there, the line a note is on,
  and the comment with its author. Long texts are cut in the middle (`_cap`): who a comment is for is said at its
  start and what it asks often at its end, while a long middle is mostly pasted code, logs or quotes. The caps keep a
  huge comment from costing time and money or filling the model's context (32k tokens a question).
- What each question says is in QUESTIONS, one per place a comment is read, so it is tuned in one place, against the
  labelled comments in tests/test_relevance_live.py. Jev reads instructions literally: one condition each, and a
  high value means yes. Whom a comment is addressed to is in the criteria, worded alike in the three places: a
  comment to another person by name or @mention is not for the agent even when it is a question or asks to look,
  unless it also asks the agent.
- Every failure of a call is RelevanceUnavailable, worded by the runner alone: a status code and a fixed phrase. A
  refusal echoes the request (a 422's `input`), people's comments included, and what an error says goes to
  events.jsonl and health, which hold no one's words. Only a failure of the service as a whole is an outage (an
  overload, 5xx, a timeout, a refused key, the pause after one of them: OUTAGE); a request it refuses (4xx) or an
  answer that cannot be used is that one comment's.
- `arceus-runner check` asks one question as the runner does, about an invented comment (PROBE: no one's words),
  with the configured model. Nothing short of a question tells whether TypeSafe takes the model: its list of models
  names its aliases alone, never the versions it takes, and a question with a model it does not know is refused
  (HTTP 400, "Unknown model").
- Every text is sent as UTF-8 can carry it (workspace_run.encodable): half of an emoji, which a tracker's JSON may
  escape on its own and Python keeps as a lone surrogate, becomes U+FFFD. Left in, it would keep the request from
  being encoded at all.
- This is no new way to reach the agent. A classifier fooled by what people wrote can only send a comment to the
  agent, where it still passes the security screen (Gate.clear) like any other text, or keep a comment from it,
  which its author gets through by mentioning the bot: a mention reaches the agent without asking the classifier.
- TypeSafe (hosted in the US) sees what `state` holds: each comment it is asked about with its author, the ticket's
  summary, the messages before it, what the agent last said there, the line a note is on and the bot's accounts
  (docs/security.md). With `relevance.provider: off` nothing is sent.
"""

from __future__ import annotations

import re

import httpx

from arceus_runner.checks import Check
from arceus_runner.config import MODEL_NAME, Config, HttpConfig, RelevanceConfig, Secrets
from arceus_runner.http import AuthError, NotFound, ServiceClient, ServiceError, ServicePaused, TransientError
from arceus_runner.relevance import Answer, Item, RelevanceUnavailable, Surface
from arceus_runner.workspace_run import encodable

API = "https://api.typesafe.ai"
QUESTION = "for_agent"  # the name the answer comes back under; the model never sees it

EARLIER = 10          # of the messages before the comment, the latest this many
COMMENT_CHARS = 4000
SAID_CHARS = 2000     # what the agent last said: its question, its note in the thread
EARLIER_CHARS = 1000  # each earlier message
SUMMARY_CHARS = 300

_MODEL = re.compile(MODEL_NAME)
OUTAGES = {429: "too many requests", 529: "overloaded"}  # what these statuses mean at TypeSafe
OUTAGE = (TransientError, ServicePaused, AuthError)    # no answer for any comment: RelevanceUnavailable.outage

# What every question tells the model about the state.
_STATE = (
    "An AI coding agent works on the ticket in `task` and writes from the accounts in `agent_accounts`; people may "
    "call it by one of those names, or the bot or the agent (бот, агент). `earlier` holds the messages before the "
    "comment, oldest first, with `agent: true` on the agent's own; `agent_said` is what the agent last said there; "
    "`comment` is the comment to judge, `from` its author. Texts may be in English, Russian or Ukrainian.")

# Who a comment is addressed to, worded alike in every place: a comment to someone else is theirs even when it is a
# question or asks to look, and one that also asks the agent is the agent's. Jev takes a question for one to the agent
# unless told otherwise, so the MR and ticket instructions ask only whether the agent is asked to do something: "or
# answer a question" there would match a question to anyone. Tried on tests/test_relevance_live.py and worse: asking
# "for the agent, rather than for another person?" in the instructions, and saying that a name may be in the Ukrainian
# vocative, which made "Олено, …?" more likely for the agent, not less.
_TO_SOMEONE_ELSE = "Addressed to another person, by name or @mention, even if it is a question or asks to look; "
_ALSO_THE_AGENT = (" Unless it is addressed to another person; if it also asks the agent (the bot, the agent, бот, "
                   "агент), it is for the agent.")

# The question asked about a comment, by where it was written (relevance.Surface).
QUESTIONS: dict[Surface, dict] = {
    "mr_note": {
        "instructions": _STATE + " `comment` is a note a person wrote in a merge request the agent opened; `where` "
                                 "is the line of code it is on, if any. Does `comment` ask the agent to change, fix, "
                                 "check or explain something?",
        "criteria": {
            "true": "A request or a question about the code or the change that the merge request's author is to act "
                    "on, whether or not it names the agent: a review remark on a line, a reply to the agent that "
                    "asks for more." + _ALSO_THE_AGENT,
            "false": _TO_SOMEONE_ELSE + "people talking to each other; a note that something is deployed or ready "
                                        "to check; a status note, approval or thanks for people; an automated "
                                        "message from another bot or tool, such as a linter, CI, a coverage report "
                                        "or a security scanner.",
        },
    },
    "ticket_comment": {
        "instructions": _STATE + " The agent's merge requests for the ticket wait in review, and `comment` is a "
                                 "comment a person wrote on the ticket. Does `comment` ask the agent to do something "
                                 "about the task: change, fix, add, check or explain something?",
        "criteria": {
            "true": "A request or a question for the agent about its work, whether or not it names the agent: a "
                    "change to make, a bug found while testing, a question about how something works."
                    + _ALSO_THE_AGENT,
            "false": _TO_SOMEONE_ELSE + "people talking to each other, such as telling a colleague the merge "
                                        "request is ready or asking a person to review or test it; a status update, "
                                        "approval or thanks for people; an automated message from another bot or "
                                        "tool.",
        },
    },
    "answer": {
        "instructions": _STATE + " The agent asked the question in `agent_said` on the ticket and waits for its "
                                 "answer; `comment` is a comment a person wrote after it. Is `comment` the answer to "
                                 "the agent's question, or otherwise meant for the agent?",
        "criteria": {
            "true": "It answers the question, however briefly (yes, the second option, use PostgreSQL), or tells "
                    "the agent what to do or where to find what it asked for." + _ALSO_THE_AGENT,
            "false": _TO_SOMEONE_ELSE + "people talking to each other, such as asking a colleague to answer the "
                                        "agent's question or telling someone the merge request is ready; a status "
                                        "update or a note for people; an automated message from another bot or "
                                        "tool.",
        },
    },
}


def _cap(text: str, limit: int) -> str:
    """`text`, its middle left out when it is longer than `limit`: three quarters from the start, one from the end."""
    if len(text) <= limit:
        return text
    head = limit * 3 // 4
    return text[:head] + "\n[…]\n" + text[len(text) - (limit - head):]


def state(item: Item, agents: tuple[str, ...]) -> dict:
    """The comment and what it follows, as the model reads it: what is empty is left out (Jev is better for less)."""
    out: dict = {"task": _cap(item.summary, SUMMARY_CHARS), "agent_accounts": list(agents)}
    if item.where:
        out["where"] = item.where
    if item.earlier:
        out["earlier"] = [{"from": m.author, "text": _cap(m.text, EARLIER_CHARS), "agent": m.own}
                          for m in item.earlier[-EARLIER:]]
    if item.agent_said:
        out["agent_said"] = _cap(item.agent_said, SAID_CHARS)
    out["comment"] = {"from": item.author, "text": _cap(item.text, COMMENT_CHARS)}
    return encodable(out)


class Jev:
    """relevance.Classify over TypeSafe's API: one call a comment."""

    def __init__(self, settings: RelevanceConfig, agents: tuple[str, ...], client: ServiceClient):
        self.settings = settings
        self.agents = agents     # the bot's accounts: the tracker's and the code host's
        self.client = client
        self.failed = ""         # why the last call got no answer, for the pause that follows it

    def close(self) -> None:
        self.client.close()

    def request(self, item: Item) -> dict:
        """What is sent about `item`."""
        return {"model": self.settings.model, "state": state(item, self.agents),
                "questions": {QUESTION: {"type": "noul", **QUESTIONS[item.surface]}}}

    def __call__(self, item: Item) -> Answer:
        try:
            return self.ask(item)
        except ServiceError as e:
            why = self._why(e)
            if not isinstance(e, ServicePaused):
                self.failed = why
            raise RelevanceUnavailable(why, outage=isinstance(e, OUTAGE)) from None

    def ask(self, item: Item) -> Answer:
        """TypeSafe's answer about `item`. ServiceError, as ServiceClient types it, when TypeSafe gave none: a call
        words it, and `check` tells a refused key, an outage and a refused question apart by its type.
        RelevanceUnavailable when nothing could be sent or what came cannot be used."""
        try:
            resp = self.client.request("POST", "/v1/systemone", json=self.request(item))
        except UnicodeEncodeError:  # nothing was sent
            raise RelevanceUnavailable("the request could not be encoded", outage=False) from None
        except httpx.HTTPError:
            raise RelevanceUnavailable("the answer could not be read", outage=False) from None
        try:
            data = resp.json()
        except ValueError:
            raise RelevanceUnavailable("the answer is not JSON", outage=False) from None
        self.failed = ""
        answers = data.get("answers") if isinstance(data, dict) else None
        found = answers.get(QUESTION) if isinstance(answers, dict) else None
        p = found.get("noul") if isinstance(found, dict) else None
        if p is None:
            raise RelevanceUnavailable("the answer has no probability", outage=False)
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise RelevanceUnavailable("the probability is not a number", outage=False)
        model = data.get("model")
        return Answer(float(p), model if isinstance(model, str) and len(model) <= 100 and _MODEL.match(model) else "")

    def _why(self, e: ServiceError) -> str:
        """Why a call got no answer, from its status and the runner's own words: never from what the service sent."""
        if isinstance(e, ServicePaused):
            after = f" after {self.failed}" if self.failed else ""
            return f"paused for {self.client.seconds_left():.0f}s more{after}"
        if isinstance(e, AuthError):
            return f"HTTP {e.status}: the API key was refused"
        if isinstance(e, TransientError):
            if e.status is None:  # ServiceClient words a timeout `<request>: timeout`, anything else by its error
                timeout = self.settings.timeout.total_seconds()
                return f"no answer in {timeout:.0f}s" if str(e).endswith(": timeout") else "the connection failed"
            return f"HTTP {e.status}: " + OUTAGES.get(e.status, "the service failed")
        if isinstance(e, NotFound):
            return "HTTP 404: not found"
        return f"HTTP {e.status}: the request was refused" if e.status else "the request was refused"


def jev_client(settings: RelevanceConfig, token: str, http: HttpConfig, transport=None) -> ServiceClient:
    """The `jev` service: no wait longer than `relevance.timeout`, connecting included, since the runner waits for
    the answer in its tick; the pauses after a failure are the other services' (`http.backoff`)."""
    own = http.model_copy(update={"read_timeout": settings.timeout,
                                  "connect_timeout": min(http.connect_timeout, settings.timeout)})
    return ServiceClient("jev", API, {"Authorization": f"Bearer {token}", "Accept": "application/json"}, own,
                         transport=transport)


def build_jev(cfg: Config, secrets: Secrets, transport=None) -> Jev:
    assert secrets.relevance, "load_secrets requires relevance.token_env with relevance.provider: jev in live mode"
    agents = tuple(dict.fromkeys((cfg.tracker.bot_user, cfg.code_host.bot_user)))
    return Jev(cfg.relevance, agents, jev_client(cfg.relevance, secrets.relevance, cfg.http, transport))


# What `check` asks about: a comment nobody wrote, so that no one's words go to TypeSafe for it.
PROBE = Item("ticket_comment", "CHECK-1", "Add a health check endpoint", "a.person", "LGTM")


def check_jev(cfg: Config, jev: Jev) -> list[Check]:
    """The key and the model are taken: one question about PROBE with `relevance.model`, sent as the runner sends one
    about a comment (`arceus-runner check` only: run_online_checks). A refused question is shown by its status alone:
    what TypeSafe says of it repeats the request."""
    r = cfg.relevance
    try:
        answer = jev.ask(PROBE)
    except AuthError as e:
        return [Check("relevance.auth", "fail", f"TypeSafe refused the key in {r.token_env} (HTTP {e.status}): "
                                                "no comment can be classified")]
    except (TransientError, ServicePaused) as e:
        return [Check("relevance.reachable", "fail", f"{e}; the runner does not wait for it: until it answers, "
                                                     "comments are read as with the classifier off")]
    except ServiceError as e:  # a model TypeSafe does not know is a 400
        return [Check("relevance.model", "fail", f"TypeSafe refused a question with model {r.model} (HTTP {e.status}): "
                                                 "no comment can be classified; check relevance.model, a version "
                                                 "such as jev-1.14.0")]
    except RelevanceUnavailable as e:
        return [_unusable(str(e))]
    if not 0 <= answer.probability <= 1:  # NaN included
        return [_unusable(f"not a probability: {answer.probability!r}")]
    said = f" as {answer.model}" if answer.model and answer.model != r.model else ""
    return [Check("relevance.auth", "ok", f"{r.token_env} accepted"),
            Check("relevance.model", "ok", f"{r.model} answers{said}")]


def _unusable(why: str) -> Check:
    return Check("relevance.request", "fail", f"TypeSafe's answer cannot be used ({why}): no comment can be "
                                              "classified")
