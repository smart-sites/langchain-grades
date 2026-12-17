"""LangChain standard unit tests (langchain-tests ToolsUnitTests) for every Grades.com tool."""

from typing import Any, Dict, Tuple, Type

import pytest

pytest.importorskip("langchain_tests")

from langchain_core.tools import BaseTool  # noqa: E402
from langchain_tests.unit_tests import ToolsUnitTests  # noqa: E402

from langchain_grades import (  # noqa: E402
    GradesAPIWrapper,
    GradesDraftReplyTool,
    GradesListBusinessesTool,
    GradesReviewSummaryTool,
    GradesSearchReviewsTool,
    GradesSendReviewRequestTool,
)

BIZ = "11111111-1111-4111-8111-111111111111"
REV = "22222222-2222-4222-8222-222222222222"
ENV = ({"GRADES_API_KEY": "env-key"}, {}, {})


class _Base(ToolsUnitTests):
    @property
    def tool_constructor_params(self) -> Dict[str, Any]:
        return {"api_wrapper": GradesAPIWrapper(api_key="test-key")}

    @property
    def init_from_env_params(
        self,
    ) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, Any]]:
        return ENV


class TestListBusinessesStandard(_Base):
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return GradesListBusinessesTool

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {}


class TestSearchReviewsStandard(_Base):
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return GradesSearchReviewsTool

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"company": BIZ, "needs_reply": True, "max_rating": 3, "limit": 10}


class TestReviewSummaryStandard(_Base):
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return GradesReviewSummaryTool

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"company": BIZ, "from_date": "2026-11-01", "to_date": "2026-11-30"}


class TestDraftReplyStandard(_Base):
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return GradesDraftReplyTool

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"company": BIZ, "review": REV, "instructions": "Mention parking"}


class TestSendReviewRequestStandard(_Base):
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return GradesSendReviewRequestTool

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"company": BIZ, "email": "ann@example.com", "external_ref": "JOB-42"}
