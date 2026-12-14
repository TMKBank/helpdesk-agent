"""Core helpdesk turn with a bounded model loop."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

from openai import APIError
from openai.types.responses import ResponseInputParam, ToolParam

import tools
from llm import classify, connect

SUPPORT = "Bạn có thể liên hệ hotro@maystore.example để được hỗ trợ."


def _read_policy() -> str:
    path = Path(__file__).with_name("README.md")
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise RuntimeError("Không đọc được chính sách cửa hàng.") from None
    _, heading, policy = content.partition("## Chính sách cửa hàng\n")
    if not heading or not policy.strip():
        raise RuntimeError("README.md thiếu mục Chính sách cửa hàng.")
    return policy.partition("\n## ")[0].strip()


def _read_tool_arguments(arguments: str) -> dict[str, object]:
    try:
        parsed = json.loads(arguments)
    except ValueError:
        raise RuntimeError("Công cụ nhận tham số JSON không hợp lệ.") from None
    if not isinstance(parsed, dict):
        raise RuntimeError("Tham số công cụ phải là một đối tượng JSON.")
    return parsed


def run(
    question: str,
    budget: int = 5,
    max_repeats: int = 2,
    trace: bool = False,
) -> str:
    if budget < 1:
        raise ValueError("Ngân sách bước phải lớn hơn 0.")
    if max_repeats < 1:
        raise ValueError("Số lần gọi lặp cho phép phải lớn hơn 0.")

    try:
        request = classify(question)
    except RuntimeError:
        if trace:
            print("[trace] dừng: phân loại thất bại", file=sys.stderr)
        raise

    def log(message: str) -> None:
        if trace:
            for secret in (request.phone, os.getenv("OPENAI_API_KEY", "").strip()):
                if secret:
                    message = message.replace(secret, "[ẩn]")
            message = re.sub(r"(?<!\d)(?:\+84|0)(?:[ .-]?\d){9}(?!\d)", "[ẩn]", message)
            print(f"[trace] {message}", file=sys.stderr)

    log(f"intent={request.intent}; schema hợp lệ")

    lookup = {
        "track_order": ("order_id", request.order_id, tools.track_order, "mã đơn hàng"),
        "check_stock": ("product_id", request.product_id, tools.check_stock, "mã sản phẩm"),
    }.get(request.intent)

    available_tools: list[ToolParam] = []
    expected_code = None
    if lookup:
        field, code, lookup_function, label = lookup
        code = (code or "").strip()
        if not code or not re.search(
            rf"(?<![\w-]){re.escape(code)}(?![\w-])", question, re.IGNORECASE
        ):
            log("dừng: cần khách cung cấp mã")
            return f"Bạn cho mình xin {label} để tra cứu nhé."
        expected_code = code.upper()
        available_tools.append({
            "type": "function",
            "name": request.intent,
            "description": f"Tra cứu dữ liệu cửa hàng theo {label}.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {field: {"type": "string"}},
                "required": [field],
                "additionalProperties": False,
            },
        })

    instructions = (
        "Trả lời khách bằng tiếng Việt. Dựa vào chính sách bên dưới và kết quả công cụ. "
        "Nếu công cụ báo timeout, có thể thử lại cùng mã. Không tự đặt dữ liệu tra cứu.\n"
        f"Chính sách cửa hàng:\n{_read_policy()}"
    )
    context = request.model_dump(exclude={"phone"})
    history: ResponseInputParam = [{
        "role": "user",
        "content": json.dumps({"question": question, "classification": context}, ensure_ascii=False),
    }]
    call_counts: Counter[tuple[str, str]] = Counter()
    lookup_succeeded = False
    client, model = connect()

    try:
        with client:
            for step in range(1, budget + 1):
                log(f"bước {step}/{budget}")
                response = client.responses.create(
                    model=model,
                    instructions=instructions,
                    input=history,
                    tools=available_tools,
                    tool_choice="required" if available_tools and not lookup_succeeded else "auto",
                    parallel_tool_calls=False,
                    store=False,
                )
                if response.status != "completed":
                    raise RuntimeError("OpenAI không hoàn tất câu trả lời.")
                calls = [item for item in response.output if item.type == "function_call"]
                if not calls:
                    answer = response.output_text.strip()
                    if answer and (not available_tools or lookup_succeeded):
                        log("dừng: đã trả lời")
                        return answer
                    continue

                if len(calls) != 1 or not lookup or calls[0].name != request.intent:
                    raise RuntimeError("OpenAI đề xuất công cụ ngoài phạm vi của lượt hỏi.")

                call = calls[0]
                args = _read_tool_arguments(call.arguments)
                value = args.get(field)
                if (
                    set(args) != {field}
                    or not isinstance(value, str)
                    or value.strip().upper() != expected_code
                    or expected_code is None
                ):
                    raise RuntimeError("Mã tra cứu do OpenAI đề xuất không khớp với yêu cầu.")

                key = (call.name, expected_code)
                if call_counts[key] >= max_repeats:
                    log(f"dừng: gọi lặp {call.name}({expected_code})")
                    return f"Lượt hỏi đã dừng vì công cụ tra cứu bị gọi lặp. {SUPPORT}"

                call_counts[key] += 1
                try:
                    result = lookup_function(expected_code)
                except TimeoutError:
                    result = {"error": "timeout"}
                except (OSError, ValueError):
                    raise RuntimeError("Không đọc được dữ liệu tra cứu.") from None
                output = json.dumps(result, ensure_ascii=False)
                log(f"{call.name}({expected_code}) → {output}")
                if result.get("error") == "not_found":
                    log("dừng: không tìm thấy mã")
                    return f"Mình không tìm thấy {label} {expected_code}."

                lookup_succeeded = "error" not in result
                history.extend(response.output)
                history.append({
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": output,
                })
    except APIError as exc:
        log(f"dừng: lỗi OpenAI ({type(exc).__name__})")
        raise RuntimeError(f"Lỗi gọi OpenAI để trả lời ({type(exc).__name__}).") from None
    except RuntimeError:
        log("dừng: lỗi xử lý")
        raise

    log("dừng: hết ngân sách bước")
    return f"Lượt hỏi đã hết ngân sách bước. {SUPPORT}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Mây Store Helpdesk")
    parser.add_argument("question", nargs="?", help="Câu hỏi để chạy một lượt")
    parser.add_argument("--budget", type=int, default=5, help="Số bước tối đa mỗi lượt")
    parser.add_argument("--trace", action="store_true", help="Hiện các bước xử lý")
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget phải lớn hơn 0")

    if args.question is not None:
        try:
            print(run(args.question, budget=args.budget, trace=args.trace))
        except RuntimeError as exc:
            print(f"Lỗi: {exc}", file=sys.stderr)
            return 1
        return 0

    print("── MÂY STORE · HỖ TRỢ KHÁCH HÀNG ──")
    print("Tra cứu đơn hàng, kiểm tra tồn kho hoặc hỏi về chính sách cửa hàng.")
    print("Nhập exit để kết thúc phiên hỗ trợ.\n")

    while True:
        try:
            question = input("Câu hỏi của bạn > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.casefold() == "exit":
            return 0
        if question:
            try:
                print(f"Mây Store: {run(question, budget=args.budget, trace=args.trace)}")
            except RuntimeError as exc:
                print(f"Lỗi: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
