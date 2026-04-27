"""
Part 2 Demo — Tool Calling in Action
--------------------------------------
Runs the exact scenario from the assessment brief without any user interaction.
Shows the full pipeline: user input → LLM detects Order ID → tool call →
mock CRM response → final conversational reply.

Run:
    python demo.py
"""

import io
import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from agent import SYSTEM_PROMPT, TOOLS, check_order_status, dispatch_tool

# Ensure UTF-8 output on Windows terminals
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DIVIDER = "-" * 60


def run_demo(label: str, user_message: str) -> None:
    print(f"\n{DIVIDER}")
    print(f"  SCENARIO: {label}")
    print(DIVIDER)
    print(f"  User  : {user_message}")
    print()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    # First LLM call — may trigger a tool call
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
    )

    assistant_message = response.choices[0].message

    if assistant_message.tool_calls:
        for tool_call in assistant_message.tool_calls:
            tool_name = tool_call.function.name
            tool_args = json.loads(tool_call.function.arguments)

            print(f"  [Tool called] : {tool_name}({tool_args})")

            tool_result = dispatch_tool(tool_name, tool_args)
            result_dict = json.loads(tool_result)

            print(f"  [CRM response]: {json.dumps(result_dict, indent=4)}")
            print()

            messages.append(assistant_message)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result,
            })

        # Second LLM call — generate final user-facing reply
        follow_up = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=TOOLS,
            tool_choice="none",
        )
        final_reply = follow_up.choices[0].message.content
    else:
        final_reply = assistant_message.content

    print(f"  Aria  : {final_reply}")
    print()


def main() -> None:
    print("\n" + "=" * 60)
    print("  ShopEase Returns Agent — Demo (Part 2)")
    print("  Assessment scenario + edge cases")
    print("=" * 60)

    # Scenario from the assessment brief
    run_demo(
        label="Assessment example - eligible return",
        user_message="Hi, I need to return the shoes I bought, my order number is 99124.",
    )

    # Edge case 1: past 30-day window
    run_demo(
        label="Edge case - past 30-day return window",
        user_message="I want to return my leather jacket, order ID 88001.",
    )

    # Edge case 2: invalid order ID
    run_demo(
        label="Edge case - invalid / unknown order ID",
        user_message="Please help me return my item, order number is 00000.",
    )

    # Edge case 3: off-topic question
    run_demo(
        label="Edge case - off-topic question (package tracking)",
        user_message="Can you tell me where my package is right now?",
    )


if __name__ == "__main__":
    main()
