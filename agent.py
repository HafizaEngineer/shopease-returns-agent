"""
Part 2: Core Returns Agent Logic
---------------------------------
Implements the system prompt, check_order_status mock tool,
and OpenAI GPT-4o tool calling loop.

Run interactively:
    python agent.py
"""

import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ---------------------------------------------------------------------------
# System Prompt — loaded from prompts/system_prompt.txt
# ---------------------------------------------------------------------------

_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "prompts", "system_prompt.txt")
with open(_PROMPT_PATH, encoding="utf-8") as _f:
    SYSTEM_PROMPT = _f.read().strip()

# ---------------------------------------------------------------------------
# Tool Definition
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_order_status",
            "description": (
                "Check the status of a customer's order in the CRM system. "
                "Returns delivery status, days since delivery, and return eligibility. "
                "Must be called before making any return eligibility decision."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The customer's order ID, e.g. '99124'",
                    }
                },
                "required": ["order_id"],
            },
        },
    }
]

# ---------------------------------------------------------------------------
# Mock CRM
# ---------------------------------------------------------------------------

_MOCK_ORDERS: dict[str, dict[str, Any]] = {
    "99124": {
        "order_id": "99124",
        "status": "delivered",
        "days_since_delivery": 15,
        "eligible_for_return": True,
        "item_description": "Running Shoes (Size 10)",
    },
    "88001": {
        "order_id": "88001",
        "status": "delivered",
        "days_since_delivery": 35,
        "eligible_for_return": False,
        "item_description": "Leather Jacket (M)",
    },
    "77500": {
        "order_id": "77500",
        "status": "delivered",
        "days_since_delivery": 30,
        "eligible_for_return": True,
        "item_description": "Wireless Headphones",
    },
}


def check_order_status(order_id: str) -> dict[str, Any]:
    """
    Mock CRM lookup. Returns order details or an error for unknown IDs.
    In production this would be an authenticated HTTP call to the CRM API.
    """
    order = _MOCK_ORDERS.get(order_id.strip())
    if order is None:
        return {
            "order_id": order_id,
            "status": "not_found",
            "error": f"No order found with ID {order_id}. Please verify the order number.",
        }
    return order


# ---------------------------------------------------------------------------
# Tool Dispatcher
# ---------------------------------------------------------------------------

def dispatch_tool(tool_name: str, tool_args: dict[str, Any]) -> str:
    """Execute a tool call and return the result as a JSON string."""
    if tool_name == "check_order_status":
        result = check_order_status(tool_args["order_id"])
        return json.dumps(result)
    return json.dumps({"error": f"Unknown tool: {tool_name}"})


# ---------------------------------------------------------------------------
# Agent Loop
# ---------------------------------------------------------------------------

def run_agent_turn(
    user_message: str,
    conversation_history: list[dict[str, Any]] | None = None,
    model: str = "gpt-4o",
) -> tuple[str, list[dict[str, Any]]]:
    """
    Run a single conversational turn through the returns agent.

    Args:
        user_message: The transcript of what the customer said.
        conversation_history: Accumulated messages for multi-turn context.
        model: OpenAI model to use.

    Returns:
        (assistant_reply, updated_conversation_history)
    """
    if conversation_history is None:
        conversation_history = []

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *conversation_history,
        {"role": "user", "content": user_message},
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
    )

    assistant_message = response.choices[0].message

    # If the LLM requested a tool call, execute it and get the final response
    if assistant_message.tool_calls:
        messages.append(assistant_message)

        for tool_call in assistant_message.tool_calls:
            tool_name = tool_call.function.name
            tool_args = json.loads(tool_call.function.arguments)
            tool_result = dispatch_tool(tool_name, tool_args)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                }
            )

        # Second call: generate the final user-facing response
        follow_up = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="none",
        )
        final_reply = follow_up.choices[0].message.content
    else:
        final_reply = assistant_message.content

    # Build clean history: only user/assistant text turns.
    # Tool call messages and tool results are internal to a single turn and
    # must not leak into subsequent turns — doing so causes OpenAI to reject
    # the request with "tool message must follow a tool_calls message".
    updated_history = list(conversation_history) + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": final_reply},
    ]

    return final_reply, updated_history


# ---------------------------------------------------------------------------
# Interactive CLI (for manual testing and demonstration)
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  ShopEase Returns Agent (text mode)")
    print("  Type 'quit' or 'exit' to end the session")
    print("=" * 60)
    print()

    history: list[dict[str, Any]] = []

    # Opening greeting
    opening, history = run_agent_turn(
        "Hello, I'm calling about a return.", conversation_history=history
    )
    print(f"Aria: {opening}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCall ended.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("Aria: Thank you for calling ShopEase. Have a great day!")
            break

        reply, history = run_agent_turn(user_input, conversation_history=history)
        print(f"\nAria: {reply}\n")


if __name__ == "__main__":
    main()
