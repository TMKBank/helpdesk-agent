"""Exercise the helpdesk loop without calling the OpenAI API."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, call, patch

from openai.types.responses import ResponseFunctionToolCall

import agent
from schema import CustomerRequest


def order_call(order_id: str, call_id: str = "lookup") -> SimpleNamespace:
    return SimpleNamespace(
        status="completed",
        output=[
            ResponseFunctionToolCall(
                type="function_call",
                name="track_order",
                call_id=call_id,
                arguments=json.dumps({"order_id": order_id}),
            )
        ],
        output_text="",
    )


class AgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = MagicMock()
        connection = (self.client, "test-model")
        self.enterContext(patch("llm.connect", return_value=connection))
        self.enterContext(patch("agent.connect", return_value=connection))
        self.track_order = self.enterContext(
            patch("agent.tools.track_order", return_value={"status": "đang giao"})
        )
        self.client.responses.parse.return_value = SimpleNamespace(
            status="completed",
            output_parsed=CustomerRequest(intent="track_order", order_id="BN1024"),
        )

    def test_invalid_classification_stops_before_tool_use(self) -> None:
        def parse_invalid_response(*, text_format, **kwargs):
            return text_format.model_validate_json('{"intent": "invalid"}')

        self.client.responses.parse.side_effect = parse_invalid_response

        with self.assertRaisesRegex(RuntimeError, "phân loại không hợp lệ"):
            agent.run("Tra đơn BN1024")

        self.track_order.assert_not_called()
        self.client.responses.create.assert_not_called()

    def test_budget_stops_before_the_model_can_summarize(self) -> None:
        self.client.responses.create.return_value = order_call("BN1024")

        answer = agent.run("Tra đơn BN1024", budget=1)

        self.assertIn("hết ngân sách bước", answer)
        self.track_order.assert_called_once_with("BN1024")
        self.client.responses.create.assert_called_once()

    def test_repeated_timeout_blocks_the_third_tool_call(self) -> None:
        self.track_order.side_effect = TimeoutError
        self.client.responses.create.side_effect = [
            order_call("BN1024", "lookup-1"),
            order_call("bn1024", "lookup-2"),
            order_call(" BN1024 ", "lookup-3"),
        ]

        answer = agent.run("Tra đơn BN1024")

        self.assertIn("bị gọi lặp", answer)
        self.assertEqual(self.track_order.call_args_list, [call("BN1024")] * 2)
        self.assertEqual(self.client.responses.create.call_count, 3)

    def test_tool_call_counts_reset_for_each_turn(self) -> None:
        order_ids = ("BN1024", "BN1025", "BN1024")
        for order_id in order_ids:
            with self.subTest(order_id=order_id):
                self.client.responses.parse.return_value.output_parsed = CustomerRequest(
                    intent="track_order", order_id=order_id
                )
                expected_answer = f"Đơn {order_id} đang giao."
                self.client.responses.create.side_effect = [
                    order_call(order_id),
                    SimpleNamespace(status="completed", output=[], output_text=expected_answer),
                ]

                self.assertEqual(
                    agent.run(f"Tra đơn {order_id}", max_repeats=1), expected_answer
                )

        self.assertEqual(self.track_order.call_args_list, [call(code) for code in order_ids])


if __name__ == "__main__":
    unittest.main()
