"""Grades.com toolkit for LangChain agents."""

from __future__ import annotations

from typing import List

from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import ConfigDict, Field

from langchain_grades.tools import (
    GradesDraftReplyTool,
    GradesListBusinessesTool,
    GradesReviewSummaryTool,
    GradesSearchReviewsTool,
    GradesSendReviewRequestTool,
)
from langchain_grades.utilities import GradesAPIWrapper


class GradesToolkit(BaseToolkit):
    """All five Grades.com tools, sharing one API client.

    Setup:
        ``pip install langchain-grades`` and set ``GRADES_API_KEY``
        (create a key at https://my.grades.com/connect).

    Tools:
        list_businesses, search_reviews, review_summary, draft_reply,
        send_review_request.

    Example:
        .. code-block:: python

            from langchain_grades import GradesToolkit

            tools = GradesToolkit().get_tools()

            # Read-only (no AI drafts, no emails):
            tools = GradesToolkit(read_only=True).get_tools()
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_wrapper: GradesAPIWrapper = Field(default_factory=GradesAPIWrapper)
    """Grades.com API client. Defaults to one that reads ``GRADES_API_KEY``."""

    read_only: bool = False
    """True to leave out draft_reply and send_review_request."""

    def get_tools(self) -> List[BaseTool]:
        """Return the Grades.com tools."""
        tools: List[BaseTool] = [
            GradesListBusinessesTool(api_wrapper=self.api_wrapper),
            GradesSearchReviewsTool(api_wrapper=self.api_wrapper),
            GradesReviewSummaryTool(api_wrapper=self.api_wrapper),
        ]
        if not self.read_only:
            tools += [
                GradesDraftReplyTool(api_wrapper=self.api_wrapper),
                GradesSendReviewRequestTool(api_wrapper=self.api_wrapper),
            ]
        return tools
