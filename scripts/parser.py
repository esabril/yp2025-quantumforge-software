import argparse
import re
import time
from pathlib import Path
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup, Tag

try:
    import cloudscraper
except ImportError:
    cloudscraper = None


BASE_URL = "https://subnautica.fandom.com/ru/wiki/"
TARGET_DIR = Path("data/parsed_data")
REQUEST_TIMEOUT_SECONDS = 20
REQUEST_DELAY_SECONDS = 2

PAGES = [
    "Транспорт",
    "Инструменты",
    "Морской_глайдер",
    "Мотылёк",
    "Костюм_КРАБ",
    "Циклоп",
    "Фонарик",
    "Сканер",
    "Нож",
    "Ласты-зарядка",
    "Батарея",
    "Изготовитель",
    "Строитель",
    "Зарядное_устройство_батарей",
    "Биомы",
    "Безопасные_отмели",
    "Горы",
    "Дюны",
    "Кратер",
    "Лес_грибов",
    "Титан",
    "Свинец",
    "Золото",
    "Алмаз",
    "Кварц",
    "Литий",
    "Выступ_песчаника",
    "Выступ_сланца",
    "Песчаная_акула",
    "Левиафан-жнец",
    "Костяная_акула",
]

DROP_CLASSES = {
    "toc",
    "infobox",
    "portable-infobox",
    "navbox",
    "gallery",
    "mw-editsection",
    "mw-references-wrap",
    "printfooter",
    "catlinks",
    "hatnote",
    "license-description",
}

TEXT_TAGS = {"p", "h2", "h3", "h4", "ul", "ol", "table", "div"}
STOP_SECTION_TITLES = {
    "Изготовление",
    "Использование",
    "Использование в",
    "См. также",
    "Галерея",
    "Игровая база данных",
}
HEADER_SKIP_VALUES = {"изображение", "иконка"}
CONTENT_SKIP_VALUES = {"содержимое"}


def make_session():
    if cloudscraper is not None:
        return cloudscraper.create_scraper(
            browser={
                "browser": "chrome",
                "platform": "windows",
            }
        )

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        }
    )
    return session


def sanitize_filename(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", name).strip()


def normalize_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\[(?:нужна цитата|citation needed)\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    return text.strip()


def normalize_heading(text: str) -> str:
    return normalize_text(text).replace("[ ]", "").strip()


def cleanup_content(content: Tag) -> None:
    for tag in content.find_all(["img", "figure", "svg", "noscript", "aside", "nav"]):
        tag.decompose()

    for tag in content.find_all(True):
        classes = set((tag.attrs or {}).get("class", []))
        if classes & DROP_CLASSES:
            tag.decompose()

    for tag in content.find_all("span", class_="mw-editsection"):
        tag.decompose()

    for anchor in content.find_all("a"):
        anchor.unwrap()


def extract_table_text(table: Tag) -> str:
    lines: list[str] = []

    caption = table.find("caption")
    if caption:
        caption_text = normalize_text(caption.get_text(" ", strip=True))
        if caption_text:
            lines.append(caption_text)

    headers: list[str] = []
    for row in table.find_all("tr"):
        cells = row.find_all(["th", "td"])
        cell_texts = []
        for cell in cells:
            text = normalize_text(cell.get_text(" ", strip=True))
            if text:
                cell_texts.append(text)

        if not cell_texts:
            continue

        if not headers and len(cell_texts) >= 2:
            joined = " ".join(cell_texts).lower()
            if any(
                token in joined
                for token in ["название", "описание", "назначение", "тип", "получение", "рецепт"]
            ):
                headers = cell_texts
                continue

        if headers and len(headers) == len(cell_texts):
            filtered_pairs = []
            for header, value in zip(headers, cell_texts):
                if header.lower() in HEADER_SKIP_VALUES:
                    continue
                filtered_pairs.append(f"{header}: {value}")
            if filtered_pairs:
                lines.append("- " + " | ".join(filtered_pairs))
        else:
            filtered = [value for value in cell_texts if value.lower() not in HEADER_SKIP_VALUES]
            if filtered:
                lines.append("- " + " | ".join(filtered))

    return "\n".join(lines).strip()


def extract_list_text(list_tag: Tag) -> str:
    lines = []
    for item in list_tag.find_all("li", recursive=False):
        text = normalize_text(item.get_text(" ", strip=True))
        if text:
            lines.append(f"- {text}")
    return "\n".join(lines).strip()


def extract_resources_tabber_text(tabber: Tag) -> str:
    for tab_content in tabber.find_all("div", class_="wds-tab__content"):
        label = tab_content.get("data-name") or tab_content.get("aria-labelledby") or ""
        label = normalize_text(str(label)).lower()
        if "ресурс" not in label and "resource" not in label:
            continue

        items = []
        for item in tab_content.find_all("li"):
            text = normalize_text(item.get_text(" ", strip=True))
            if text:
                items.append(f"- {text}")

        if items:
            return "Ресурсы\n\n" + "\n".join(items)

    tabs_wrapper = tabber.find("div", class_="wds-tabs__wrapper")
    if tabs_wrapper is None:
        return ""

    tab_names = [
        normalize_text(link.get_text(" ", strip=True)).lower()
        for link in tabs_wrapper.find_all(["a", "li", "div"])
    ]
    if not any("ресурс" in name for name in tab_names):
        return ""

    resources_content = tabber.find("div", class_="wds-tab__content")
    if resources_content is None:
        return ""

    items = []
    for line in resources_content.get_text("\n", strip=True).splitlines():
        text = normalize_text(line)
        if text:
            items.append(f"- {text}")

    if not items:
        return ""

    return "Ресурсы\n\n" + "\n".join(items)


def extract_main_text(soup: BeautifulSoup) -> str:
    content = soup.find("div", class_="mw-parser-output")
    if content is None:
        return ""

    cleanup_content(content)

    blocks = []
    skip_section = False
    for child in content.children:
        if not isinstance(child, Tag):
            continue

        if child.name not in TEXT_TAGS:
            continue

        if child.name in {"h2", "h3", "h4"}:
            heading_text = normalize_heading(child.get_text(" ", strip=True))
            skip_section = any(
                heading_text == stop_title or heading_text.startswith(stop_title + " ")
                for stop_title in STOP_SECTION_TITLES
            )
            if skip_section:
                continue

        if skip_section:
            continue

        if child.name == "div":
            classes = set((child.attrs or {}).get("class", []))
            if "wds-tabber" in classes:
                resources_text = extract_resources_tabber_text(child)
                if resources_text:
                    blocks.append(resources_text)
            continue

        if child.name == "table":
            table_text = extract_table_text(child)
            if table_text:
                blocks.append(table_text)
            continue

        if child.name in {"ul", "ol"}:
            list_text = extract_list_text(child)
            if list_text:
                blocks.append(list_text)
            continue

        text = normalize_text(child.get_text(" ", strip=True))
        if text and text.lower() not in CONTENT_SKIP_VALUES:
            blocks.append(text)

    return "\n\n".join(blocks).strip()


def build_url(page_title: str) -> str:
    return BASE_URL + quote(page_title.replace(" ", "_"))


def save_page(title: str, url: str, text: str) -> Path:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    output_path = TARGET_DIR / f"{sanitize_filename(title)}.txt"
    output_path.write_text(
        f"# Source: {url}\n# Title: {title}\n\n{text}",
        encoding="utf-8",
    )
    return output_path


def parse_page(session, page_title: str) -> Path:
    url = build_url(page_title)
    response = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    title_tag = soup.find("h1")
    title = normalize_text(title_tag.get_text(" ", strip=True)) if title_tag else page_title
    main_text = extract_main_text(soup)
    if not main_text:
        raise ValueError(f"No main text extracted from {url}")

    return save_page(title=title, url=url, text=main_text)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parse Subnautica Fandom pages into text files.")
    parser.add_argument(
        "pages",
        nargs="*",
        help="Page titles to parse. If omitted, titles from PAGES are used.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=REQUEST_DELAY_SECONDS,
        help="Delay between requests in seconds.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    session = make_session()
    pages = args.pages or PAGES

    for index, page_title in enumerate(pages):
        print(f"Parsing: {page_title}")
        try:
            output_path = parse_page(session=session, page_title=page_title)
            print(f"Saved: {output_path}")
        except Exception as exc:
            print(f"Failed: {page_title} -> {exc}")

        if index < len(pages) - 1 and args.delay > 0:
            time.sleep(args.delay)


if __name__ == "__main__":
    main()
