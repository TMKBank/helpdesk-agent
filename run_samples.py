"""Run the three sample helpdesk questions and save results to runs/buoi1.txt."""

from pathlib import Path

from agent import run

SAMPLES = [
    "Đơn BN1024 đang ở đâu?",
    "Áo AO-01 còn hàng không?",
    "Đơn BN9999 đang ở đâu?",
]


def main() -> None:
    blocks = []
    for index, question in enumerate(SAMPLES, start=1):
        answer = run(question)
        blocks.append(f"Câu {index}: {question}\nTrả lời: {answer}")

    output_path = Path(__file__).with_name("runs") / "buoi1.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
