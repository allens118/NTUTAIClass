import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    # Control input markdown and PNG pagination settings.
    # 設定輸入 Markdown 與輸出 PNG 的分頁參數。
    parser = argparse.ArgumentParser(description="Render Markdown report to PNG pages")
    parser.add_argument("--input", default="report_template.md")
    parser.add_argument("--output-dir", default="outputs/report_images")
    parser.add_argument("--lines-per-page", type=int, default=42)
    parser.add_argument("--chars-per-line", type=int, default=95)
    return parser.parse_args()


def wrap_lines(lines: list[str], chars_per_line: int) -> list[str]:
    # Wrap each markdown line into fixed-width chunks to avoid text clipping.
    # 將每行文字依固定寬度換行，避免渲染時被截斷。
    wrapped = []
    for line in lines:
        if not line.strip():
            wrapped.append("")
            continue
        line = line.replace("\t", "    ")
        chunks = textwrap.wrap(line, width=chars_per_line, replace_whitespace=False, drop_whitespace=False)
        wrapped.extend(chunks if chunks else [""])
    return wrapped


def chunk_lines(lines: list[str], lines_per_page: int) -> list[list[str]]:
    # Split all wrapped lines into page-sized chunks.
    # 將已換行內容切成每頁固定行數。
    return [lines[i:i + lines_per_page] for i in range(0, len(lines), lines_per_page)]


def render_page(page_lines: list[str], page_no: int, total_pages: int, out_path: Path) -> None:
    # Draw one page as an image with title and monospaced body text.
    # 將單頁內容渲染成圖片：上方標題、下方等寬本文。
    fig = plt.figure(figsize=(12, 8), dpi=160)
    ax = fig.add_subplot(111)
    ax.axis("off")

    title = f"HW1A Report (Page {page_no}/{total_pages})"
    text = "\n".join(page_lines)

    ax.text(0.01, 0.98, title, fontsize=14, va="top", ha="left", fontweight="bold")
    ax.text(0.01, 0.93, text, fontsize=10, va="top", ha="left", family="monospace")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pipeline:
    # 1) read markdown
    # 2) wrap long lines
    # 3) paginate
    # 4) render page by page
    # 流程：
    # 1) 讀取 markdown
    # 2) 長行換行
    # 3) 分頁
    # 4) 逐頁輸出圖片
    content = input_path.read_text(encoding="utf-8")
    lines = content.splitlines()
    wrapped = wrap_lines(lines, args.chars_per_line)
    pages = chunk_lines(wrapped, args.lines_per_page)

    for idx, page in enumerate(pages, start=1):
        out_path = output_dir / f"report_page_{idx:02d}.png"
        render_page(page, idx, len(pages), out_path)
        print(f"generated: {out_path}")


if __name__ == "__main__":
    main()
