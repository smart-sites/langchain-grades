"""Tests for langchain-grades. Every HTTP call is mocked with responses: nothing reaches the network."""

import json
from typing import Any, Dict, List

import pytest
import requests
import responses
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool

from langchain_grades import (
    GradesAPIWrapper,
    GradesDraftReplyTool,
    GradesListBusinessesTool,
    GradesReviewSummaryTool,
    GradesSearchReviewsTool,
    GradesSendReviewRequestTool,
    GradesToolkit,
    __version__,
    utilities,
)

KEY = "test-key"
BIZ = "11111111-1111-4111-8111-111111111111"
REV = "22222222-2222-4222-8222-222222222222"
API = "https://app.grades.com/api/v1"


@pytest.fixture()
def mocked():
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        yield rsps


@pytest.fixture()
def wrapper() -> GradesAPIWrapper:
    return GradesAPIWrapper(api_key=KEY)


@pytest.fixture()
def tools(wrapper: GradesAPIWrapper) -> Dict[str, BaseTool]:
    return {t.name: t for t in GradesToolkit(api_wrapper=wrapper).get_tools()}


def body(call: Any) -> Any:
    return json.loads(call.request.body) if call.request.body else None


def query(call: Any) -> Dict[str, str]:
    return dict(call.request.params)


# --- setup, toolkit and descriptions -----------------------------------------


def test_toolkit_tools(tools: Dict[str, BaseTool]) -> None:
    assert list(tools) == [
        "list_businesses",
        "search_reviews",
        "review_summary",
        "draft_reply",
        "send_review_request",
    ]
    assert "nothing is saved or posted" in tools["draft_reply"].description
    send = tools["send_review_request"].description
    assert "sends a real email" in send
    assert "explicitly confirmed" in send
    assert "never offer anything in return" in send
    for tool in tools.values():
        assert "posts a reply" not in tool.description.lower()
        assert tool.args_schema is not None


def test_toolkit_read_only(wrapper: GradesAPIWrapper) -> None:
    names = [
        t.name for t in GradesToolkit(api_wrapper=wrapper, read_only=True).get_tools()
    ]
    assert names == ["list_businesses", "search_reviews", "review_summary"]


def test_toolkit_shares_one_client(wrapper: GradesAPIWrapper) -> None:
    for tool in GradesToolkit(api_wrapper=wrapper).get_tools():
        assert tool.api_wrapper is wrapper  # type: ignore[attr-defined]


def test_key_from_env(monkeypatch: pytest.MonkeyPatch, mocked: Any) -> None:
    monkeypatch.setenv("GRADES_API_KEY", "env-key")
    mocked.get(f"{API}/companies", json={"data": []})
    GradesToolkit().get_tools()[0].invoke({})
    assert mocked.calls[0].request.headers["Authorization"] == "Bearer env-key"
    assert (
        GradesListBusinessesTool().api_wrapper.api_key.get_secret_value() == "env-key"
    )


def test_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GRADES_API_KEY", raising=False)
    with pytest.raises(ValueError, match="https://my.grades.com/connect"):
        GradesAPIWrapper()
    with pytest.raises(ValueError, match="https://my.grades.com/connect"):
        GradesToolkit()
    with pytest.raises(ValueError):
        GradesAPIWrapper(api_key="  ")
    monkeypatch.setenv("GRADES_API_KEY", "")
    with pytest.raises(ValueError):
        GradesAPIWrapper()


def test_key_never_in_repr_or_dump() -> None:
    wrapper = GradesAPIWrapper(api_key="gk_live_secretvalue")
    tool = GradesSearchReviewsTool(api_wrapper=wrapper)
    for text in (repr(wrapper), str(wrapper), repr(tool), str(wrapper.model_dump())):
        assert "gk_live_secretvalue" not in text


@pytest.mark.parametrize("bad", ["has space", "kéy", "line\nbreak"])
def test_bad_key_is_refused_without_a_call(mocked: Any, bad: str) -> None:
    out = GradesAPIWrapper(api_key=bad).list_businesses()
    assert out == {"error": utilities.KEY_MESSAGE}
    assert len(mocked.calls) == 0


# --- list_businesses ----------------------------------------------------------


def test_list_businesses(tools: Dict[str, BaseTool], mocked: Any) -> None:
    mocked.get(
        f"{API}/companies",
        json={
            "data": [
                {
                    "uuid": BIZ,
                    "name": "Demo Dental",
                    "location_nickname": "Midtown",
                    "address": {"city": "New York"},
                    "website": "https://example.com",
                },
                {"uuid": REV, "name": "Second"},
            ]
        },
    )
    out = tools["list_businesses"].invoke({})
    assert out["count"] == 2
    assert out["businesses"][0] == {
        "id": BIZ,
        "name": "Demo Dental",
        "location": "Midtown",
        "city": "New York",
        "website": "https://example.com",
    }
    assert out["businesses"][1]["city"] is None
    request = mocked.calls[0].request
    assert request.method == "GET"
    assert request.url == f"{API}/companies"
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert request.headers["Accept"] == "application/json"
    assert request.headers["User-Agent"] == f"langchain-grades/{__version__}"
    assert request.req_kwargs["timeout"] == 60


# --- search_reviews -----------------------------------------------------------


def test_search_reviews(tools: Dict[str, BaseTool], mocked: Any) -> None:
    mocked.get(
        f"{API}/companies/{BIZ}/reviews",
        json={
            "data": [
                {
                    "uuid": REV,
                    "source_name": "Google",
                    "rating": 5,
                    "author": "Ann",
                    "text": "Great",
                    "text_notice": None,
                    "published_at": "2026-12-01T10:00:00Z",
                    "external_url": "https://example.com/r",
                    "response_text": None,
                    "needs_reply": True,
                }
            ],
            "meta": {"next_cursor": "abc"},
        },
    )
    out = tools["search_reviews"].invoke(
        {
            "company": BIZ,
            "query": "  friendly staff ",
            "needs_reply": True,
            "min_rating": 4,
            "max_rating": 5,
            "published_from": "2026-11-01",
            "published_to": "2026-12-01",
            "limit": 10,
            "cursor": " c1 ",
        }
    )
    assert out["count"] == 1
    assert out["next_cursor"] == "abc"
    review = out["reviews"][0]
    assert review["id"] == REV
    assert review["site"] == "Google"
    assert review["reply"] is None
    assert review["needs_reply"] is True
    assert query(mocked.calls[0]) == {
        "s": "friendly staff",
        "min_rating": "4",
        "max_rating": "5",
        "published_from": "2026-11-01",
        "published_to": "2026-12-01",
        "limit": "10",
        "cursor": "c1",
        "needs_reply": "true",
    }


def test_search_reviews_defaults(wrapper: GradesAPIWrapper, mocked: Any) -> None:
    mocked.get(f"{API}/companies/{BIZ}/reviews", json={"data": []})
    out = wrapper.search_reviews(company=BIZ.upper())
    assert out == {"reviews": [], "count": 0, "next_cursor": ""}
    assert query(mocked.calls[0]) == {"limit": "25"}


def test_search_query_is_capped(wrapper: GradesAPIWrapper, mocked: Any) -> None:
    mocked.get(f"{API}/companies/{BIZ}/reviews", json={"data": []})
    wrapper.search_reviews(company=BIZ, query="x" * 300)
    assert len(query(mocked.calls[0])["s"]) == 100


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"company": "nope"}, "Business ID must be an ID such as"),
        ({"company": "../admin"}, "Business ID must be an ID such as"),
        (
            {"company": BIZ, "min_rating": 0},
            "Lowest rating must be a whole number from 1 to 5.",
        ),
        (
            {"company": BIZ, "max_rating": 4.5},
            "Highest rating must be a whole number from 1 to 5.",
        ),
        (
            {"company": BIZ, "max_rating": "five"},
            "Highest rating must be a number from 1 to 5.",
        ),
        (
            {"company": BIZ, "limit": 101},
            "How many must be a whole number from 1 to 100.",
        ),
        (
            {"company": BIZ, "published_from": "12/01/2026"},
            "From date must be a date such as 2026-12-01.",
        ),
        (
            {"company": BIZ, "published_to": "yesterday"},
            "To date must be a date such as 2026-12-01.",
        ),
    ],
)
def test_search_reviews_validation(
    wrapper: GradesAPIWrapper, mocked: Any, kwargs: Dict[str, Any], message: str
) -> None:
    out = wrapper.search_reviews(**kwargs)
    assert message in out["error"]
    assert len(mocked.calls) == 0


def test_tool_validation_error_goes_back_as_text(
    tools: Dict[str, BaseTool], mocked: Any
) -> None:
    out = tools["search_reviews"].invoke({"company": BIZ, "limit": "many"})
    assert isinstance(out, str) and out
    assert len(mocked.calls) == 0


# --- review_summary -----------------------------------------------------------


def test_review_summary(tools: Dict[str, BaseTool], mocked: Any) -> None:
    data = {
        "total": 12,
        "average_rating": 4.6,
        "unanswered": 2,
        "by_rating": {"5": 9, "4": 3},
        "by_platform": [{"name": "Google", "count": 12}],
    }
    mocked.get(f"{API}/companies/{BIZ}/stats/period", json={"data": data})
    out = tools["review_summary"].invoke(
        {"company": BIZ, "from_date": "2026-11-01", "to_date": "2026-11-30"}
    )
    assert out == data
    assert query(mocked.calls[0]) == {"from": "2026-11-01", "to": "2026-11-30"}


@pytest.mark.parametrize(
    ("first", "last", "message"),
    [
        ("", "2026-11-30", "Enter the first and the last day, such as 2026-12-01."),
        ("2026-11-01", "", "Enter the first and the last day, such as 2026-12-01."),
        ("2026-12-01", "2026-11-01", "The first day must be before the last day."),
        ("2026-13-01", "2026-12-01", "First day must be a date such as 2026-12-01."),
        ("2026-11-01", "soon", "Last day must be a date such as 2026-12-01."),
    ],
)
def test_review_summary_validation(
    wrapper: GradesAPIWrapper, mocked: Any, first: str, last: str, message: str
) -> None:
    out = wrapper.review_summary(company=BIZ, from_date=first, to_date=last)
    assert out == {"error": message}
    assert len(mocked.calls) == 0


# --- draft_reply --------------------------------------------------------------


def test_draft_reply(tools: Dict[str, BaseTool], mocked: Any) -> None:
    mocked.post(
        f"{API}/companies/{BIZ}/reviews/{REV}/reply-draft",
        json={
            "data": {
                "draft": "Thank you, Ann!",
                "needs_review": 0,
                "remaining_this_month": 41,
            }
        },
    )
    out = tools["draft_reply"].invoke(
        {"company": BIZ, "review": REV, "instructions": " Mention parking "}
    )
    assert out == {
        "draft": "Thank you, Ann!",
        "needs_review": False,
        "remaining_this_month": 41,
    }
    assert mocked.calls[0].request.method == "POST"
    assert body(mocked.calls[0]) == {"instructions": "Mention parking"}


def test_draft_reply_without_instructions(
    wrapper: GradesAPIWrapper, mocked: Any
) -> None:
    mocked.post(
        f"{API}/companies/{BIZ}/reviews/{REV}/reply-draft",
        json={"data": {"draft": "Thanks", "needs_review": True}},
    )
    out = wrapper.draft_reply(company=BIZ, review=REV)
    assert out["needs_review"] is True
    assert body(mocked.calls[0]) == {}


def test_draft_not_ready(wrapper: GradesAPIWrapper, mocked: Any) -> None:
    mocked.post(
        f"{API}/companies/{BIZ}/reviews/{REV}/reply-draft", json={"data": {"draft": ""}}
    )
    out = wrapper.draft_reply(company=BIZ, review=REV)
    assert out == {"error": "The draft is not ready yet. Please try again in a minute."}


def test_draft_reply_validation(wrapper: GradesAPIWrapper, mocked: Any) -> None:
    assert (
        "Review ID must be an ID"
        in wrapper.draft_reply(company=BIZ, review="x")["error"]
    )
    out = wrapper.draft_reply(company=BIZ, review=REV, instructions="x" * 1001)
    assert out == {"error": "Instructions can have at most 1,000 characters."}
    assert len(mocked.calls) == 0


# --- send_review_request ------------------------------------------------------


def test_send_review_request(tools: Dict[str, BaseTool], mocked: Any) -> None:
    mocked.post(
        f"{API}/companies/{BIZ}/review-requests",
        status=201,
        json={
            "data": {"id": "rr_1", "status": "scheduled", "held_message": None},
            "meta": {"existing": False},
        },
    )
    out = tools["send_review_request"].invoke(
        {
            "company": BIZ,
            "email": " ann@example.com ",
            "name": " Ann ",
            "external_ref": "JOB-42",
            "delay_minutes": 60,
        }
    )
    assert out == {
        "request_id": "rr_1",
        "status": "scheduled",
        "existing": False,
        "note": None,
    }
    assert body(mocked.calls[0]) == {
        "contact": {"email": "ann@example.com", "name": "Ann"},
        "channels": ["email"],
        "external_ref": "JOB-42",
        "delay_minutes": 60,
    }


def test_send_review_request_minimal_and_existing(
    wrapper: GradesAPIWrapper, mocked: Any
) -> None:
    mocked.post(
        f"{API}/companies/{BIZ}/review-requests",
        json={"data": {"id": "rr_1", "status": "sent"}, "meta": {"existing": True}},
    )
    out = wrapper.send_review_request(
        company=BIZ, email="ann@example.com", delay_minutes=0
    )
    assert out["existing"] is True
    assert body(mocked.calls[0]) == {
        "contact": {"email": "ann@example.com"},
        "channels": ["email"],
    }


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"email": "not-an-email"}, "Enter the customer's email address."),
        ({"email": "a@b@c.com"}, "Enter the customer's email address."),
        ({"email": "ann @example.com"}, "Enter the customer's email address."),
        ({"email": "a@" + "x" * 260}, "Enter the customer's email address."),
        (
            {"email": "ann@example.com", "external_ref": "r" * 101},
            "Reference can have at most 100 characters.",
        ),
        (
            {"email": "ann@example.com", "delay_minutes": 43201},
            "Wait (minutes) must be a whole number from 0 to 43200.",
        ),
        (
            {"email": "ann@example.com", "delay_minutes": -1},
            "Wait (minutes) must be a whole number from 0 to 43200.",
        ),
    ],
)
def test_send_review_request_validation(
    wrapper: GradesAPIWrapper, mocked: Any, kwargs: Dict[str, Any], message: str
) -> None:
    out = wrapper.send_review_request(company=BIZ, **kwargs)
    assert out == {"error": message}
    assert len(mocked.calls) == 0


# --- HTTP errors --------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "data", "expected"),
    [
        (
            401,
            {"title": "Unauthenticated."},
            "Unauthenticated. (Grades.com, error 401)",
        ),
        (
            403,
            {"title": "Forbidden", "detail": "This key needs the reviews:write scope."},
            "This key needs the reviews:write scope. (Grades.com, error 403)",
        ),
        (
            404,
            {"detail": "Business not found."},
            "Business not found. (Grades.com, error 404)",
        ),
        (500, None, "The request did not work. (Grades.com, error 500)"),
        (502, {}, "The request did not work. (Grades.com, error 502)"),
        (503, {"detail": "d" * 600}, "d" * 500 + " (Grades.com, error 503)"),
    ],
)
def test_http_errors(
    wrapper: GradesAPIWrapper, mocked: Any, status: int, data: Any, expected: str
) -> None:
    url = f"{API}/companies/{BIZ}/reviews"
    if data is None:
        mocked.get(url, status=status, body="<html>oops</html>")
    else:
        mocked.get(url, status=status, json=data)
    assert wrapper.search_reviews(company=BIZ) == {"error": expected}


def test_429_with_retry_after(wrapper: GradesAPIWrapper, mocked: Any) -> None:
    mocked.get(f"{API}/companies", status=429, body="", headers={"Retry-After": "30"})
    assert wrapper.list_businesses() == {
        "error": "Too many requests. Try again in 30 seconds. (Grades.com, error 429)"
    }


def test_429_with_detail_and_date_retry_after(
    wrapper: GradesAPIWrapper, mocked: Any
) -> None:
    mocked.post(
        f"{API}/companies/{BIZ}/reviews/{REV}/reply-draft",
        status=429,
        json={"detail": "Monthly AI draft limit reached."},
        headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"},
    )
    assert wrapper.draft_reply(company=BIZ, review=REV) == {
        "error": "Monthly AI draft limit reached. (Grades.com, error 429)"
    }


def test_redirect_is_not_followed(wrapper: GradesAPIWrapper, mocked: Any) -> None:
    mocked.get(
        f"{API}/companies",
        status=302,
        body="",
        headers={"Location": "https://elsewhere.example"},
    )
    mocked.get("https://elsewhere.example", json={"data": []})
    assert wrapper.list_businesses() == {
        "error": "The request did not work. (Grades.com, error 302)"
    }
    assert len(mocked.calls) == 1


def test_unreadable_success(wrapper: GradesAPIWrapper, mocked: Any) -> None:
    mocked.get(f"{API}/companies", json=["not", "a", "dict"])
    assert wrapper.list_businesses() == {
        "error": "Grades.com sent an answer this tool could not read. Please try again."
    }
    mocked.replace(responses.GET, f"{API}/companies", body="not json")
    assert "could not read" in wrapper.list_businesses()["error"]


def test_timeout(wrapper: GradesAPIWrapper, mocked: Any) -> None:
    mocked.get(f"{API}/companies/{BIZ}/stats/period", body=requests.Timeout("slow"))
    assert wrapper.review_summary(
        company=BIZ, from_date="2026-11-01", to_date="2026-11-30"
    ) == {"error": "Grades.com took too long to answer. Please try again."}


def test_connection_error(wrapper: GradesAPIWrapper, mocked: Any) -> None:
    mocked.post(
        f"{API}/companies/{BIZ}/review-requests", body=requests.ConnectionError("down")
    )
    assert wrapper.send_review_request(company=BIZ, email="ann@example.com") == {
        "error": "Could not reach Grades.com. Please try again."
    }


def test_error_never_contains_key(mocked: Any) -> None:
    secret = "gk_live_secretvalue"
    mocked.get(f"{API}/companies", status=401, json={"title": "Unauthenticated."})
    out = GradesAPIWrapper(api_key=secret).list_businesses()
    assert secret not in out["error"]


# --- LangChain tool calls -----------------------------------------------------


def test_model_tool_call_returns_tool_message(
    tools: Dict[str, BaseTool], mocked: Any
) -> None:
    mocked.get(f"{API}/companies", json={"data": [{"uuid": BIZ, "name": "Demo"}]})
    message = tools["list_businesses"].invoke(
        {"args": {}, "id": "call_1", "name": "list_businesses", "type": "tool_call"}
    )
    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "call_1"
    assert json.loads(message.content)["count"] == 1  # type: ignore[arg-type]


async def test_async_invoke(tools: Dict[str, BaseTool], mocked: Any) -> None:
    mocked.get(f"{API}/companies", json={"data": []})
    out = await tools["list_businesses"].ainvoke({})
    assert out == {"businesses": [], "count": 0}


def test_tool_schemas_have_descriptions(tools: Dict[str, BaseTool]) -> None:
    required: Dict[str, List[str]] = {
        "list_businesses": [],
        "search_reviews": ["company"],
        "review_summary": ["company", "from_date", "to_date"],
        "draft_reply": ["company", "review"],
        "send_review_request": ["company", "email"],
    }
    for name, tool in tools.items():
        schema = tool.tool_call_schema.model_json_schema()  # type: ignore[union-attr]
        assert sorted(schema.get("required", [])) == sorted(required[name])
        for field in schema.get("properties", {}).values():
            assert field.get("description"), name


def test_direct_classes_default_to_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRADES_API_KEY", "env-key")
    for cls in (
        GradesListBusinessesTool,
        GradesSearchReviewsTool,
        GradesReviewSummaryTool,
        GradesDraftReplyTool,
        GradesSendReviewRequestTool,
    ):
        assert cls().api_wrapper.api_key.get_secret_value() == "env-key"
