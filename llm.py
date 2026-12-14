"""OpenAI client configuration and customer request classification."""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, OpenAI
from pydantic import ValidationError

from schema import CustomerRequest


CLASSIFICATION_PROMPT = (
    "Phân loại câu hỏi của khách Mây Store theo đúng schema được cung cấp. "
    "Các nhóm gồm tra đơn (track_order), tra tồn kho (check_stock), "
    "đổi trả (return_policy), phí giao hàng (shipping_fee), "
    "gặp nhân viên (human_support) và chưa rõ (unknown). "
    "Chỉ trích mã đơn, mã sản phẩm và số điện thoại xuất hiện trong câu hỏi. "
    "Giữ số điện thoại dưới dạng chuỗi. Dùng null cho thông tin khách chưa cung cấp."
)


def connect() -> tuple[OpenAI, str]:
    load_dotenv(Path(__file__).with_name(".env"), override=False)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("HELPDESK_MODEL", "").strip()
    if not api_key or not model:
        raise RuntimeError(
            "Điền OPENAI_API_KEY và HELPDESK_MODEL trong file .env cạnh llm.py."
        )
    return OpenAI(api_key=api_key, max_retries=0), model


def classify(question: str) -> CustomerRequest:
    client, model = connect()
    try:
        with client:
            response = client.responses.parse(
                model=model,
                instructions=CLASSIFICATION_PROMPT,
                input=question,
                text_format=CustomerRequest,
                store=False,
            )
    except APIError as exc:
        raise RuntimeError(f"Lỗi gọi OpenAI để phân loại ({type(exc).__name__}).") from None
    except ValidationError:
        raise RuntimeError("Kết quả phân loại không hợp lệ theo schema.") from None

    if response.status != "completed" or response.output_parsed is None:
        raise RuntimeError("OpenAI không trả về kết quả phân loại hợp lệ.")
    return response.output_parsed
