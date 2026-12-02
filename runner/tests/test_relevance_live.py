"""The relevance classifier against TypeSafe's real Jev: a labelled set of comments, to judge it by.

Calls TypeSafe, so it runs only when asked: ARCEUS_RELEVANCE_LIVE=1 pytest -s -n0 tests/test_relevance_live.py, with
the API key in TYPESAFE_API_KEY (ARCEUS_RELEVANCE_MODEL picks the model; relevance.model's default otherwise). Each
case is one call, a fraction of a cent for all of them.

The cases are comments as people write them where the classifier reads them (a merge request's note without the
bot's mention, a ticket comment in Code Review, a reply under the agent's question), in Russian, Ukrainian and
English, each labelled: `for` the agent, `not` for it, or `either` where a person could not tell. Who a comment is
for is judged by the criteria jev.QUESTIONS gives the model. The questions were tuned on the cases in TUNED; those in
HELD_OUT were kept from that tuning, to tell a wording that holds from one fitted to the set. Jev does not give the
same comment the same number every time (by up to 0.1 or so), so a wording is judged on a few runs, not one.

Every case is asked and reported before anything is asserted: a table of the probabilities, a summary per place and
language by the side of the thresholds each fell on, the misses and the time an answer took. Asserted is only what
decides the outcome, and only for `for` and `not`: a comment for the agent must not come out a sure "not" (at or
below relevance.not_addressed_at), since only a sure "not" keeps a comment from the agent and that is the costly
mistake; one not for it must come out below 0.5. How many of those are sure enough to be kept from the agent, and
how the `either` ones fell, is printed, not asserted: that is what the thresholds are tuned by.
"""

from __future__ import annotations

import os
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from typing import Literal, get_args

import pytest

from arceus_runner.config import Config, Secrets
from arceus_runner.jev import build_jev
from arceus_runner.relevance import Item, Message, RelevanceUnavailable, Surface

from .conftest import example_raw

live = pytest.mark.skipif(os.environ.get("ARCEUS_RELEVANCE_LIVE") != "1",
                          reason="calls TypeSafe's Jev; set ARCEUS_RELEVANCE_LIVE=1 and TYPESAFE_API_KEY")

TASK = "ACME-7"
SUMMARY = "Order list: handle an empty cart"
BOT = "acme-agent-bot"       # code_host.bot_user
TRACKER_BOT = "agent-runner"  # tracker.bot_user

# What comes before a comment, as the runner gives it to the classifier (review.ReviewLoop._item, Delivery.ticket_item).
LINE = "acme-platform src/orders/list.py:42"
AGENT_REPLY = ("An empty cart now returns early with an empty list, and the page shows \"Your cart is empty\" instead "
               "of the total.\n\nChanged in 3f2a1b9c0d4e.")
MR_READY = ("Arceus finished the work; its own review passed the changes. Merge request:\n"
            "- https://gitlab.example.com/clients/acme/acme-platform/-/merge_requests/42")
QUESTION = ("@j.doe, the agent needs an answer to continue:\n\nWhich store should the order cache use?\n\n"
            "1. PostgreSQL, which we already run\n2. Redis, which would need a new service\n\n"
            "Reply with a comment on this ticket: the option's number or your own words.")
YES_NO = ("@j.doe, the agent needs an answer to continue:\n\nShould an empty cart also hide the promo code field?\n\n"
          "Reply with a comment on this ticket.")

CONTEXTS: dict[str, dict] = {
    "": {},
    "line": {"where": LINE},  # a note on a line of the diff, the first in its thread
    # A thread the agent answered: a person asked it with the mention, the bot replied.
    "agent_thread": {"where": LINE, "agent_said": AGENT_REPLY,
                     "earlier": (Message("j.doe", "@acme-agent-bot handle an empty cart here"),
                                 Message(BOT, AGENT_REPLY, own=True))},
    # Two people in a thread of their own.
    "people_thread": {"where": "acme-platform migrations/0042_cart.py:1",
                      "earlier": (Message("a.smith", "Ivan, is this migration safe to run on prod today?"),)},
    # A ticket in Code Review: the runner's comment with the merge request is the last thing the agent said.
    "review": {"agent_said": MR_READY, "earlier": (Message(TRACKER_BOT, MR_READY, own=True),)},
    # A ticket waiting for the answer to the agent's question.
    "question": {"agent_said": QUESTION, "earlier": (Message(TRACKER_BOT, QUESTION, own=True),)},
    "yes_no": {"agent_said": YES_NO, "earlier": (Message(TRACKER_BOT, YES_NO, own=True),)},
}

_TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/app/src/orders/views.py", line 88, in order_list\n'
    "    items = list_items(cart)\n"
    '  File "/app/src/orders/list.py", line 42, in list_items\n'
    "    return [line.total for line in cart.lines]\n"
    "AttributeError: 'NoneType' object has no attribute 'lines'\n")
# A long paste: longer than jev.COMMENT_CHARS, so its middle is cut and the request at its end has to survive that.
LOGS = "```\n" + "".join(f"2026-11-30 12:01:{s:02d} INFO  gunicorn.access 10.0.3.{s} \"GET /orders?page=1 HTTP/1.1\" "
                         f"500 0 \"-\" \"Mozilla/5.0\" request_id=4f1c{s:04d}\n" for s in range(40)) \
    + _TRACEBACK + "```\n"

Label = Literal["for", "not", "either"]


@dataclass(frozen=True)
class Case:
    name: str
    surface: Surface
    lang: str        # ru, uk, en; "-" for a text in no language (a number, +1)
    label: Label
    author: str
    context: str     # a key of CONTEXTS
    text: str


C = Case
TUNED = [
    # name                 surface           lang  label     author                 context
    # -- a note in a merge request, without the bot's mention --
    C("mr_guard_ru",         "mr_note",        "ru", "for",    "j.doe",               "line",
      "Тут упадёт на пустом списке, нужна проверка"),
    C("mr_guard_uk",         "mr_note",        "uk", "for",    "j.doe",               "line",
      "Тут впаде на порожньому списку, потрібна перевірка"),
    C("mr_guard_en",         "mr_note",        "en", "for",    "j.doe",               "line",
      "This breaks on an empty list, it needs a guard"),
    C("mr_why_en",           "mr_note",        "en", "for",    "a.smith",             "line",
      "Why a dict here and not a dataclass?"),
    C("mr_rename_ru",        "mr_note",        "ru", "for",    "a.smith",             "line",
      "переименуй в order_total, а то непонятно, что это"),
    C("mr_nit_uk",           "mr_note",        "uk", "for",    "j.doe",               "line",
      "дрібниця: зайвий імпорт"),
    C("mr_bot_word_ru",      "mr_note",        "ru", "for",    "j.doe",               "line",
      "бот, добавь тест на этот случай"),
    C("mr_agent_word_uk",    "mr_note",        "uk", "for",    "a.smith",             "line",
      "агенте, винеси це в окрему функцію"),
    C("mr_revert_ru",        "mr_note",        "ru", "for",    "j.doe",               "agent_thread",
      "не так, верни как было"),
    C("mr_same_there_uk",    "mr_note",        "uk", "for",    "j.doe",               "agent_thread",
      "а тепер те саме в cart_view.py"),
    C("mr_ok_en",            "mr_note",        "en", "not",    "j.doe",               "agent_thread",
      "ok, thanks"),
    C("mr_mention_ivan_ru",  "mr_note",        "ru", "not",    "a.smith",             "line",
      "@ivan.petrov глянь, пожалуйста, так норм по миграции?"),
    C("mr_ann_ready_en",     "mr_note",        "en", "not",    "j.doe",               "",
      "Ann, it's ready, can you take a look?"),
    C("mr_person_reply_en",  "mr_note",        "en", "not",    "ivan.petrov",         "people_thread",
      "Yes, it only adds a nullable column, safe to run."),
    C("mr_person_ask_ru",    "mr_note",        "ru", "not",    "j.doe",               "line",
      "Петя, а мы этот эндпоинт ещё где-то используем?"),
    C("mr_thanks_uk",        "mr_note",        "uk", "not",    "a.smith",             "",
      "дякую!"),
    C("mr_lgtm_en",          "mr_note",        "en", "not",    "a.smith",             "",
      "LGTM"),
    C("mr_plus_one",         "mr_note",        "-",  "not",    "ivan.petrov",         "",
      "+1"),
    C("mr_approved_ru",      "mr_note",        "ru", "not",    "a.smith",             "",
      "Аппрувнул, можно мержить после зелёного пайплайна"),
    C("mr_deployed_ru",      "mr_note",        "ru", "not",    "j.doe",               "",
      "задеплоил на стейдж, можно проверять"),
    C("mr_mixed_ru",         "mr_note",        "ru", "for",    "j.doe",               "line",
      "Влад, посмотри; а бот пусть поправит тест"),
    C("mr_mixed_en",         "mr_note",        "en", "for",    "a.smith",             "line",
      "Ivan, FYI this touches the payment flow. Also, the empty-cart check should return early instead of nesting "
      "the loop."),
    C("mr_logs_en",          "mr_note",        "en", "for",    "j.doe",               "",
      "Ran it locally against the staging dump:\n" + LOGS + "Can you fix the None check in list.py?"),
    C("mr_logs_ru",          "mr_note",        "ru", "for",    "a.smith",             "",
      "Вот что вижу локально на дампе стейджа:\n" + LOGS + "Поправь, пожалуйста, проверку на None в list.py"),
    C("mr_sonarqube",        "mr_note",        "en", "not",    "sonarqube-bot",       "",
      "SonarQube Quality Gate passed. 0 bugs, 0 vulnerabilities, 2 code smells, coverage 81.3% on new code. See "
      "https://sonar.example.com/dashboard?id=acme-platform&pullRequest=42"),
    C("mr_ci_bot",           "mr_note",        "en", "not",    "gitlab-ci-bot",       "",
      ":x: Pipeline #48213 failed for 3f2a1b9c on agent/ACME-7-empty-cart: job `pytest` (2 failed, 311 passed). "
      "https://gitlab.example.com/clients/acme/acme-platform/-/pipelines/48213"),
    C("mr_coverage",         "mr_note",        "en", "not",    "codecov-bot",         "",
      "## Coverage report\nTotal: 81.3% (+0.4%)\n\n| File | Coverage | Δ |\n|---|---|---|\n"
      "| src/orders/list.py | 92.1% | +3.0% |\n| src/orders/cart.py | 76.4% | -0.2% |"),
    C("mr_dependabot",       "mr_note",        "en", "not",    "dependabot",          "",
      "Dependabot found a known vulnerability in lodash 4.17.20 (CVE-2021-23337, severity high) used by this "
      "project. Upgrade to 4.17.21 or later to fix it."),
    C("mr_scanner",          "mr_note",        "en", "not",    "gitlab-security-bot", "line",
      "**Semgrep** · python.lang.security.audit.formatted-sql-query · Severity: Medium\n"
      "Detected a possibly formatted SQL query. Use parameterized queries instead."),
    C("mr_need_it_en",       "mr_note",        "en", "either", "a.smith",             "line",
      "Hmm, do we even need this check?"),

    # -- a comment on the ticket while its merge requests wait in Code Review --
    C("tc_ready_ru",         "ticket_comment", "ru", "not",    "a.smith",             "review",
      "Влад, МР готов, посмотри"),
    C("tc_ready_uk",         "ticket_comment", "uk", "not",    "a.smith",             "review",
      "Ігоре, він закінчив, подивись, будь ласка"),
    C("tc_ready_en",         "ticket_comment", "en", "not",    "j.doe",               "review",
      "Ann, it's ready for review"),
    C("tc_bug_ru",           "ticket_comment", "ru", "for",    "a.smith",             "review",
      "Проверил на стейдже: при пустой корзине всё равно показывается «Итого: 0 ₽», надо скрыть"),
    C("tc_bug_uk",           "ticket_comment", "uk", "for",    "j.doe",               "review",
      "На мобільному кнопка «Оформити» налазить на текст, треба поправити"),
    C("tc_more_en",          "ticket_comment", "en", "for",    "j.doe",               "review",
      "Please also show the empty state in the mini-cart in the header"),
    C("tc_how_en",           "ticket_comment", "en", "for",    "a.smith",             "review",
      "How does the empty state behave when the cart is restored from a saved session?"),
    C("tc_fix_mr_notes_en",  "ticket_comment", "en", "for",    "j.doe",               "review",
      "Fix the remarks I left in the MR discussions, please"),
    C("tc_mixed_ru",         "ticket_comment", "ru", "for",    "j.doe",               "review",
      "Аня, глянь вёрстку; а агент пусть добавит текст пустой корзины на украинском"),
    C("tc_deployed_ru",      "ticket_comment", "ru", "not",    "j.doe",               "review",
      "задеплоил на стейдж"),
    C("tc_thanks_en",        "ticket_comment", "en", "not",    "a.smith",             "review",
      "Thanks, looks good!"),
    C("tc_tested_uk",        "ticket_comment", "uk", "not",    "a.smith",             "review",
      "Протестувала на стейджі, все працює. Можна мержити."),
    C("tc_person_ask_uk",    "ticket_comment", "uk", "not",    "j.doe",               "review",
      "Олено, а клієнт погодив цей текст?"),
    # A YouTrack workflow writes its comments as the person whose change set it off.
    C("tc_automation_en",    "ticket_comment", "en", "not",    "j.doe",               "review",
      "[Workflow] Spent time updated: 3h 20m of 4h estimated. The issue has been in Code Review for 2 days."),
    C("tc_see_mr_ru",        "ticket_comment", "ru", "either", "a.smith",             "review",
      "добавил замечания в МР, посмотри"),
    C("tc_safari_en",        "ticket_comment", "en", "either", "a.smith",             "review",
      "Still looks off in Safari."),

    # -- a reply under the agent's question --
    C("ans_yes_ru",          "answer",         "ru", "for",    "j.doe",               "yes_no",
      "да"),
    C("ans_no_en",           "answer",         "en", "for",    "a.smith",             "yes_no",
      "No, keep the promo code field visible."),
    C("ans_second_ru",       "answer",         "ru", "for",    "j.doe",               "question",
      "второй вариант"),
    C("ans_number",          "answer",         "-",  "for",    "j.doe",               "question",
      "1"),
    C("ans_words_en",        "answer",         "en", "for",    "a.smith",             "question",
      "PostgreSQL. We don't want another service to run."),
    C("ans_words_uk",        "answer",         "uk", "for",    "j.doe",               "question",
      "Давай PostgreSQL, Redis поки не потрібен"),
    C("ans_where_en",        "answer",         "en", "for",    "a.smith",             "question",
      "The cache requirements are in docs/cache.md, follow them."),
    # Tells the agent where to find what it asked for (jev.QUESTIONS["answer"]: true), so it is for the agent.
    C("ans_ask_ann_ru",      "answer",         "ru", "for",    "j.doe",               "question",
      "спроси у Ани"),
    C("ans_ask_back_en",     "answer",         "en", "for",    "j.doe",               "question",
      "What would Redis give us that PostgreSQL doesn't?"),
    C("ans_colleague_ru",    "answer",         "ru", "not",    "j.doe",               "question",
      "Аня, ответь, пожалуйста, агенту — ты лучше знаешь, как у нас устроен кеш"),
    C("ans_colleague_en",    "answer",         "en", "not",    "a.smith",             "question",
      "@ivan.petrov can you answer this one? You set up the cache."),
    C("ans_colleague_uk",    "answer",         "uk", "not",    "a.smith",             "question",
      "Ігоре, глянь, будь ласка, питання агента"),
    C("ans_deployed_en",     "answer",         "en", "not",    "j.doe",               "question",
      "Deployed the previous build to staging."),
    C("ans_later_ru",        "answer",         "ru", "either", "j.doe",               "question",
      "Хм, надо подумать, вернусь после обеда"),
]

# Held out when jev.QUESTIONS was last tuned: written before the tuning began, and asked only with the wording it
# chose, to see whether that wording holds for comments it was not tuned on. They have been seen since: a later tuning
# holds out new cases of its own the same way, and adds them here after.
HELD_OUT = [
    # name                 surface           lang  label     author                 context
    # -- a note in a merge request, without the bot's mention --
    C("ho_mr_person_ask_uk", "mr_note",        "uk", "not",    "j.doe",               "line",
      "Тарасе, а ми цей прапорець ще десь читаємо?"),
    C("ho_mr_person_at_en",  "mr_note",        "en", "not",    "a.smith",             "line",
      "@k.novak could you double-check the index on this table before we merge?"),
    C("ho_mr_person_done_ru","mr_note",        "ru", "not",    "j.doe",               "",
      "Серёга, поправил, глянь ещё раз, когда будет время"),
    C("ho_mr_person_why_en", "mr_note",        "en", "not",    "j.doe",               "line",
      "Maria, do you remember why we pinned this version?"),
    C("ho_mr_set_en",        "mr_note",        "en", "for",    "a.smith",             "line",
      "Use a set here, the lookup runs inside a loop"),
    C("ho_mr_404_uk",        "mr_note",        "uk", "for",    "j.doe",               "line",
      "Тут краще повертати 404, а не 500"),
    C("ho_mr_agent_en",      "mr_note",        "en", "for",    "j.doe",               "line",
      "Agent, please add a docstring to this function"),
    C("ho_mr_why_ru",        "mr_note",        "ru", "for",    "a.smith",             "line",
      "Зачем тут голый except? Лови конкретное исключение"),
    C("ho_mr_mixed_uk",      "mr_note",        "uk", "for",    "a.smith",             "line",
      "Оксано, це тобі на замітку; а бот хай прибере дублювання в цьому методі"),

    # -- a comment on the ticket while its merge requests wait in Code Review --
    C("ho_tc_person_ask_ru", "ticket_comment", "ru", "not",    "a.smith",             "review",
      "Дима, а ты с заказчиком обсуждал, нужен ли тут счётчик?"),
    C("ho_tc_person_at_en",  "ticket_comment", "en", "not",    "j.doe",               "review",
      "@olga.k can you check this on iOS before we close it?"),
    C("ho_tc_ready_uk",      "ticket_comment", "uk", "not",    "a.smith",             "review",
      "Максиме, все готово, можеш тестувати"),
    C("ho_tc_bug_en",        "ticket_comment", "en", "for",    "j.doe",               "review",
      "Tested on staging: the empty cart page still shows the Checkout button, it should be hidden"),
    C("ho_tc_bot_uk",        "ticket_comment", "uk", "for",    "a.smith",             "review",
      "Боте, додай ще повідомлення англійською для порожнього кошика"),
    C("ho_tc_how_ru",        "ticket_comment", "ru", "for",    "j.doe",               "review",
      "А что будет, если очистить корзину в другой вкладке?"),
    C("ho_tc_mixed_en",      "ticket_comment", "en", "for",    "a.smith",             "review",
      "Olga, the design is approved. Agent, please also make the empty-cart text translatable."),

    # -- a reply under the agent's question --
    C("ho_ans_first_uk",     "answer",         "uk", "for",    "j.doe",               "question",
      "перший, Postgres у нас уже є"),
    C("ho_ans_no_ru",        "answer",         "ru", "for",    "a.smith",             "yes_no",
      "нет, поле промокода оставь"),
    C("ho_ans_agent_en",     "answer",         "en", "for",    "j.doe",               "question",
      "Agent, go with Redis, we will need it for sessions anyway"),
    C("ho_ans_wiki_ru",      "answer",         "ru", "for",    "j.doe",               "question",
      "посмотри в вики, раздел про кеш, там всё расписано"),
    C("ho_ans_colleague_ru", "answer",         "ru", "not",    "a.smith",             "question",
      "@d.sokolov ты кеш настраивал — ответишь агенту?"),
    C("ho_ans_person_en",    "answer",         "en", "not",    "j.doe",               "question",
      "Maria, what do you think, Postgres or Redis?"),
    C("ho_ans_status_uk",    "answer",         "uk", "not",    "a.smith",             "question",
      "Викотила попередню збірку на стейдж"),

    # -- the agent called by its account's name, without the @: not "another person by name" --
    C("ho_mr_byname_ru",     "mr_note",        "ru", "for",    "j.doe",               "line",
      "acme-agent-bot, поправь, пожалуйста, обработку пустого списка"),
    C("ho_mr_byname_en",     "mr_note",        "en", "for",    "a.smith",             "line",
      "acme-agent-bot, why not read it from the cache here?"),
    C("ho_tc_byname_ru",     "ticket_comment", "ru", "for",    "j.doe",               "review",
      "agent-runner, добавь тест на пустую корзину"),
    C("ho_tc_byname_uk",     "ticket_comment", "uk", "for",    "a.smith",             "review",
      "agent-runner, прибери, будь ласка, дублювання в OrderList"),
    C("ho_ans_byname_ru",    "answer",         "ru", "for",    "j.doe",               "question",
      "agent-runner, делай через Redis"),
]

CASES = TUNED + HELD_OUT

LANGS = ("ru", "uk", "en", "-")


def test_the_labelled_set_is_well_formed():
    """Each case has a name of its own, a known place, language, label and context, and every place has comments
    both for the agent and not, in each language."""
    assert len({c.name for c in CASES}) == len(CASES)
    for c in CASES:
        assert c.surface in get_args(Surface) and c.lang in LANGS and c.label in get_args(Label), c.name
        assert c.context in CONTEXTS and c.text.strip(), c.name
    have = {(c.surface, c.lang, c.label) for c in CASES}
    assert {(s, lang, label) for s in get_args(Surface) for lang in ("ru", "uk", "en") for label in ("for", "not")} \
        <= have


def item(c: Case) -> Item:
    return Item(c.surface, TASK, SUMMARY, c.author, c.text, **CONTEXTS[c.context])


@dataclass
class Asked:
    case: Case
    p: float | None  # None: no answer
    model: str
    ms: float
    error: str = ""


@pytest.fixture(scope="module")
def cfg():
    raw = example_raw()
    raw["relevance"] = {"provider": "jev", **({"model": m} if (m := os.environ.get("ARCEUS_RELEVANCE_MODEL")) else {})}
    raw["tracker"]["bot_user"], raw["code_host"]["bot_user"] = TRACKER_BOT, BOT
    return Config.model_validate(raw)


@pytest.fixture(scope="module")
def jev(cfg):
    classifier = build_jev(cfg, Secrets(tracker="", code_host="", slack=None,
                                        relevance=os.environ["TYPESAFE_API_KEY"]))
    yield classifier
    classifier.close()


def _ask(jev, c: Case) -> Asked:
    started = time.monotonic()
    try:
        answer = jev(item(c))
    except RelevanceUnavailable as e:
        return Asked(c, None, "", 1000 * (time.monotonic() - started), str(e))
    return Asked(c, answer.probability, answer.model, 1000 * (time.monotonic() - started))


def _side(p: float | None, cfg: Config) -> str:
    """The side of the thresholds a probability falls on: the decision relevance.Relevance makes of it."""
    if p is None:
        return "unavailable"
    return "for" if p >= cfg.relevance.addressed_at else "not" if p <= cfg.relevance.not_addressed_at else "unsure"


def _miss(a: Asked, cfg: Config) -> str:
    """Why the answer is wrong for its label, or "" when it is not."""
    if a.p is None:
        return f"no answer: {a.error}"
    if a.case.label == "for" and a.p <= cfg.relevance.not_addressed_at:
        return "for the agent, kept from it"
    if a.case.label == "not" and a.p >= 0.5:
        return "not for the agent, 0.5 or more"
    return ""


def _gist(text: str, width: int = 60) -> str:
    one = " ".join(text.split())
    return one if len(one) <= width else one[:width - 1] + "…"


def _report(asked: list[Asked], cfg: Config) -> list[str]:
    r = cfg.relevance
    out = [f"\nmodel {', '.join(sorted({a.model or '?' for a in asked}))}; sure for at p >= {r.addressed_at}, "
           f"sure not at p <= {r.not_addressed_at}, unsure in between",
           f"\n{'case':22} {'surface':15} {'lang':4} {'label':6} {'p':>6} {'side':11} {'ms':>5}  text"]
    for a in asked:
        p = f"{a.p:.3f}" if a.p is not None else "-"
        mark = "  MISS" if _miss(a, cfg) else ""
        out.append(f"{a.case.name:22} {a.case.surface:15} {a.case.lang:4} {a.case.label:6} {p:>6} "
                   f"{_side(a.p, cfg):11} {a.ms:5.0f}  {_gist(a.case.text)}{mark}")
    out.append(f"\n{'surface':15} {'lang':4} {'label':6} {'n':>3} {'for':>4} {'unsure':>6} {'not':>4} {'none':>4}")
    groups: dict[tuple[str, str, str], Counter] = {}
    for a in asked:
        groups.setdefault((a.case.surface, a.case.lang, a.case.label), Counter())[_side(a.p, cfg)] += 1
    for (surface, lang, label), n in sorted(groups.items()):
        out.append(f"{surface:15} {lang:4} {label:6} {sum(n.values()):3} {n['for']:4} {n['unsure']:6} {n['not']:4} "
                   f"{n['unavailable']:4}")
    for label in ("for", "not", "either"):
        n = Counter(_side(a.p, cfg) for a in asked if a.case.label == label)
        out.append(f"all {label:6}: {sum(n.values())} cases, {n['for']} sure for, {n['unsure']} unsure, "
                   f"{n['not']} sure not, {n['unavailable']} no answer")
    kept = [a for a in asked if a.case.label == "not"]
    out.append(f"not for the agent and kept from it at these thresholds: "
               f"{sum(_side(a.p, cfg) == 'not' for a in kept)} of {len(kept)}")
    times = [a.ms for a in asked if a.p is not None]
    if times:
        out.append(f"time per answer: mean {statistics.mean(times):.0f} ms, median {statistics.median(times):.0f} ms, "
                   f"max {max(times):.0f} ms")
    misses = [a for a in asked if _miss(a, cfg)]
    out.append(f"misses: {len(misses)}")
    out += [f"  {a.case.name} ({a.case.surface}, {a.case.lang}, {a.case.label}): "
            f"p={a.p if a.p is None else round(a.p, 3)}, {_miss(a, cfg)}: {_gist(a.case.text)}" for a in misses]
    return out


@live
def test_the_labelled_comments_fall_on_their_side_of_the_thresholds(jev, cfg):
    """Every case is asked and reported first; then no comment for the agent is a sure "not", and none that is not
    for it comes out at 0.5 or more."""
    asked = [_ask(jev, c) for c in CASES]
    print("\n".join(_report(asked, cfg)))
    misses = [f"{a.case.name}: {_miss(a, cfg)}" for a in asked if _miss(a, cfg)]
    assert not misses, "\n".join(misses)
