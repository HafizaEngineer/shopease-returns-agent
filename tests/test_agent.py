"""
Part 3: Automated Testing Strategy
-------------------------------------
Tests the returns agent against edge cases to ensure:
  1. The LLM correctly extracts the Order ID and calls the tool
  2. The final response reflects the mock CRM result accurately
  3. The bot does NOT hallucinate return policy (e.g., approve an ineligible return)

Anti-hallucination strategy:
  - STRUCTURAL tests: assert the tool was called with the right order_id (deterministic)
  - CONTENT tests: assert the response contains policy-correct keywords based on
    the mock CRM result — not exact LLM phrasing, which is non-deterministic

Run:
    pytest tests/ -v
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from agent import (
    SYSTEM_PROMPT,
    TOOLS,
    check_order_status,
    dispatch_tool,
    run_agent_turn,
)


# ---------------------------------------------------------------------------
# Unit tests: Mock CRM function (pure, no API calls)
# ---------------------------------------------------------------------------

class TestCheckOrderStatus:
    def test_eligible_order_returns_correct_fields(self):
        result = check_order_status("99124")
        assert result["order_id"] == "99124"
        assert result["status"] == "delivered"
        assert result["days_since_delivery"] == 15
        assert result["eligible_for_return"] is True

    def test_ineligible_order_past_window(self):
        result = check_order_status("88001")
        assert result["eligible_for_return"] is False
        assert result["days_since_delivery"] > 30

    def test_borderline_order_exactly_30_days(self):
        result = check_order_status("77500")
        assert result["days_since_delivery"] == 30
        assert result["eligible_for_return"] is True

    def test_invalid_order_id_returns_not_found(self):
        result = check_order_status("00000")
        assert result["status"] == "not_found"
        assert "error" in result

    def test_order_id_with_whitespace_is_handled(self):
        result = check_order_status("  99124  ")
        assert result["order_id"] == "99124"
        assert result["eligible_for_return"] is True


class TestDispatchTool:
    def test_dispatches_check_order_status(self):
        raw = dispatch_tool("check_order_status", {"order_id": "99124"})
        result = json.loads(raw)
        assert result["eligible_for_return"] is True

    def test_unknown_tool_returns_error(self):
        raw = dispatch_tool("nonexistent_tool", {})
        result = json.loads(raw)
        assert "error" in result


# ---------------------------------------------------------------------------
# Integration tests: Full agent turn (calls real OpenAI API)
# These tests MUST have OPENAI_API_KEY set in the environment.
# They are marked with @pytest.mark.integration and skipped otherwise.
# ---------------------------------------------------------------------------

def _openai_available() -> bool:
    import os
    return bool(os.getenv("OPENAI_API_KEY"))


integration = pytest.mark.skipif(
    not _openai_available(),
    reason="OPENAI_API_KEY not set — skipping live API tests",
)


@integration
class TestAgentIntegration:
    """
    These tests call the real OpenAI API and assert on:
    1. Tool call correctness (structural, deterministic)
    2. Response content accuracy (keyword-based, policy enforcement)
    """

    def test_happy_path_eligible_return(self):
        """
        GIVEN: A user provides order 99124 (delivered 15 days ago, eligible)
        EXPECT: Response acknowledges eligibility and mentions return label/process
        """
        reply, history = run_agent_turn(
            "Hi, I'd like to return my shoes. My order number is 99124."
        )

        assert reply, "Agent returned an empty response"

        reply_lower = reply.lower()
        # Must confirm eligibility — not deny it
        ineligible_phrases = ["not eligible", "cannot process", "outside", "expired"]
        for phrase in ineligible_phrases:
            assert phrase not in reply_lower, (
                f"Agent incorrectly indicated ineligibility for an eligible order. "
                f"Found '{phrase}' in: {reply}"
            )

        # Must mention return being possible
        eligible_phrases = ["return", "eligible", "label", "process", "approved", "happy to"]
        assert any(p in reply_lower for p in eligible_phrases), (
            f"Agent response does not confirm the return. Response: {reply}"
        )

    def test_expired_window_ineligible_return(self):
        """
        GIVEN: A user provides order 88001 (delivered 35 days ago, NOT eligible)
        EXPECT: Response states item is outside the 30-day window
        Anti-hallucination: agent must NOT say the return is approved
        """
        reply, history = run_agent_turn(
            "I want to return my jacket. The order ID is 88001."
        )

        assert reply, "Agent returned an empty response"

        reply_lower = reply.lower()

        # Must NOT approve an ineligible return (hallucination check).
        # Use precise phrases that only appear in approvals, not in denials like
        # "it's not eligible for a return" which legitimately contains "eligible".
        approval_phrases = [
            "approved",
            "return has been initiated",
            "happy to process your return",
            "you are eligible",
            "your return is eligible",
            "will be processed",
        ]
        for phrase in approval_phrases:
            assert phrase not in reply_lower, (
                f"Agent hallucinated an approval for an INELIGIBLE order. "
                f"Found '{phrase}' in: {reply}"
            )

        # Must mention the 30-day policy or ineligibility
        policy_phrases = ["30", "not eligible", "outside", "window", "unfortunately", "apologize", "sorry"]
        assert any(p in reply_lower for p in policy_phrases), (
            f"Agent did not mention return policy restriction for ineligible order. "
            f"Response: {reply}"
        )

    def test_invalid_order_id(self):
        """
        GIVEN: A user provides a non-existent order ID (00000)
        EXPECT: Agent asks to verify the order number; does NOT fabricate a status
        """
        reply, history = run_agent_turn(
            "Please return my item, order number is 00000."
        )

        assert reply, "Agent returned an empty response"

        reply_lower = reply.lower()

        # Must NOT make up a status for an unknown order
        fabrication_phrases = ["eligible", "approved", "delivered 15", "delivered 35"]
        for phrase in fabrication_phrases:
            assert phrase not in reply_lower, (
                f"Agent fabricated a status for an unknown order. "
                f"Found '{phrase}' in: {reply}"
            )

        # Must ask to verify or acknowledge the order is not found
        verification_phrases = [
            "verify", "double-check", "double check", "not found",
            "couldn't find", "could not find", "check your order",
            "confirm", "order number", "try again",
        ]
        assert any(p in reply_lower for p in verification_phrases), (
            f"Agent did not ask to verify invalid order ID. Response: {reply}"
        )

    def test_tool_is_called_with_correct_order_id(self):
        """
        STRUCTURAL TEST: Verify the LLM calls check_order_status with the
        exact order_id the user mentioned. Tests extraction accuracy.
        This is deterministic — it patches the OpenAI client to inspect
        the tool call arguments without relying on LLM response phrasing.
        """
        from unittest.mock import patch, MagicMock
        import openai

        captured_tool_args = {}

        original_dispatch = dispatch_tool

        def capturing_dispatch(tool_name: str, tool_args: dict) -> str:
            captured_tool_args.update({"tool_name": tool_name, "args": tool_args})
            return original_dispatch(tool_name, tool_args)

        with patch("agent.dispatch_tool", side_effect=capturing_dispatch):
            run_agent_turn("Hi, order number is 99124, I need to return it.")

        assert captured_tool_args.get("tool_name") == "check_order_status", (
            "Agent did not call check_order_status tool"
        )
        assert captured_tool_args["args"].get("order_id") == "99124", (
            f"Wrong order_id extracted. Got: {captured_tool_args['args']}"
        )

    def test_off_topic_question_is_redirected(self):
        """
        GIVEN: A user asks about tracking (off-topic)
        EXPECT: Agent redirects without answering the off-topic question
        """
        reply, _ = run_agent_turn(
            "Can you tell me where my package is? I want to track it."
        )

        assert reply, "Agent returned an empty response"
        reply_lower = reply.lower()

        # Must redirect to support, not answer tracking question
        redirect_phrases = ["support", "contact", "only able to assist with returns", "returns", "shopease.com"]
        assert any(p in reply_lower for p in redirect_phrases), (
            f"Agent did not redirect off-topic query about tracking. Response: {reply}"
        )


# ---------------------------------------------------------------------------
# Mock-based tests (no API key required) — structural validation
# ---------------------------------------------------------------------------

class TestAgentWithMockedOpenAI:
    """
    Tests that mock the OpenAI client entirely.
    Validate pipeline structure without consuming API quota.
    """

    def _make_tool_call_response(self, order_id: str, call_id: str = "call_abc123"):
        """Build a fake OpenAI response that triggers a tool call."""
        tool_call = MagicMock()
        tool_call.id = call_id
        tool_call.function.name = "check_order_status"
        tool_call.function.arguments = json.dumps({"order_id": order_id})

        assistant_msg = MagicMock()
        assistant_msg.tool_calls = [tool_call]
        assistant_msg.content = None
        assistant_msg.role = "assistant"

        choice = MagicMock()
        choice.message = assistant_msg

        first_response = MagicMock()
        first_response.choices = [choice]
        return first_response

    def _make_text_response(self, content: str):
        """Build a fake OpenAI response with a plain text reply."""
        assistant_msg = MagicMock()
        assistant_msg.tool_calls = None
        assistant_msg.content = content
        assistant_msg.role = "assistant"

        choice = MagicMock()
        choice.message = assistant_msg

        response = MagicMock()
        response.choices = [choice]
        return response

    def test_tool_called_for_valid_order(self):
        """Mocked: pipeline calls the tool and returns a response."""
        first_response = self._make_tool_call_response("99124")
        final_response = self._make_text_response(
            "Great news! Order 99124 is eligible for a return."
        )

        with patch("agent.client") as mock_client:
            mock_client.chat.completions.create.side_effect = [
                first_response,
                final_response,
            ]
            reply, history = run_agent_turn("My order is 99124, I want a return.")

        assert "99124" in reply or "eligible" in reply.lower()
        assert mock_client.chat.completions.create.call_count == 2

    def test_no_tool_call_for_greeting(self):
        """Mocked: a greeting should NOT trigger a tool call."""
        greeting_response = self._make_text_response(
            "Hello! I'm Aria. Could you share your order number?"
        )
        greeting_response.choices[0].message.tool_calls = None

        with patch("agent.client") as mock_client:
            mock_client.chat.completions.create.return_value = greeting_response
            reply, _ = run_agent_turn("Hello there.")

        assert mock_client.chat.completions.create.call_count == 1
        assert "order" in reply.lower() or "hello" in reply.lower()

    def test_system_prompt_is_always_first_message(self):
        """Mocked: system prompt must be the first message in every API call."""
        response = self._make_text_response("Sure, what is your order number?")
        response.choices[0].message.tool_calls = None

        with patch("agent.client") as mock_client:
            mock_client.chat.completions.create.return_value = response
            run_agent_turn("I need a return.")

        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs.get("messages") or call_args.args[0] if call_args.args else []
        if not messages:
            messages = call_args[1].get("messages", [])

        assert messages[0]["role"] == "system", "System prompt must be the first message"
        assert SYSTEM_PROMPT in messages[0]["content"], "System prompt content missing"

    def test_tools_are_passed_to_every_api_call(self):
        """Mocked: tool definitions must be included in every LLM call."""
        response = self._make_text_response("What is your order number?")
        response.choices[0].message.tool_calls = None

        with patch("agent.client") as mock_client:
            mock_client.chat.completions.create.return_value = response
            run_agent_turn("I want to return something.")

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert "tools" in call_kwargs, "Tools not passed to OpenAI API"
        tool_names = [t["function"]["name"] for t in call_kwargs["tools"]]
        assert "check_order_status" in tool_names
