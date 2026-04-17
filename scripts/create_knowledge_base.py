import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARSED_DATA_DIR = PROJECT_ROOT / "data" / "parsed_data"
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "knowledge_base"
TERMS_MAP_PATH = PROJECT_ROOT / "data" / "terms_map.json"


def maybe_fix_mojibake(text: str) -> str:
    if not text:
        return text

    suspicious_markers = ("Р", "С", "Ð", "Ñ")
    if not any(marker in text for marker in suspicious_markers):
        return text

    for source_encoding in ("latin1", "cp1251"):
        try:
            repaired = text.encode(source_encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if repaired != text:
            return repaired

    return text


def load_terms_map(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_mapping = data.get("term", data)
    mapping: dict[str, str] = {}

    for source, target in raw_mapping.items():
        fixed_source = maybe_fix_mojibake(str(source)).strip()
        fixed_target = maybe_fix_mojibake(str(target)).strip()
        if fixed_source and fixed_target:
            mapping[fixed_source] = fixed_target

    return mapping


def apply_case_pattern(source_text: str, replacement_text: str) -> str:
    if not source_text:
        return replacement_text

    if source_text.isupper():
        return replacement_text.upper()
    if source_text.islower():
        return replacement_text.lower()
    if source_text[:1].isupper() and source_text[1:].islower():
        return replacement_text[:1].upper() + replacement_text[1:].lower()
    if " " in source_text or "-" in source_text:
        return replacement_text[:1].upper() + replacement_text[1:].lower()

    result_chars: list[str] = []
    for index, char in enumerate(replacement_text):
        source_index = min(index, len(source_text) - 1)
        source_char = source_text[source_index]
        if source_char.isalpha():
            result_chars.append(char.upper() if source_char.isupper() else char.lower())
        else:
            result_chars.append(char)
    return "".join(result_chars)


def replace_terms(text: str, terms_map: dict[str, str]) -> str:
    if not terms_map:
        return text

    sorted_terms = sorted(terms_map.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(term) for term in sorted_terms), flags=re.IGNORECASE)

    lowercase_map = {term.lower(): replacement for term, replacement in terms_map.items()}

    def replacer(match: re.Match[str]) -> str:
        matched_text = match.group(0)
        replacement = lowercase_map.get(matched_text.lower())
        if replacement is None:
            return matched_text
        return apply_case_pattern(matched_text, replacement)

    return pattern.sub(replacer, text)


def build_output_filename(source_path: Path, terms_map: dict[str, str]) -> str:
    source_name = source_path.stem
    target_name = terms_map.get(source_name, source_name)
    return f"{target_name}.txt"


def create_knowledge_base() -> list[Path]:
    terms_map = load_terms_map(TERMS_MAP_PATH)
    KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)

    created_files: list[Path] = []
    for source_path in sorted(PARSED_DATA_DIR.glob("*.txt")):
        original_text = source_path.read_text(encoding="utf-8")
        transformed_text = replace_terms(original_text, terms_map)

        output_name = build_output_filename(source_path, terms_map)
        output_path = KNOWLEDGE_BASE_DIR / output_name
        output_path.write_text(transformed_text, encoding="utf-8")
        created_files.append(output_path)

    return created_files


def main() -> None:
    created_files = create_knowledge_base()
    print(f"Created {len(created_files)} knowledge base files in {KNOWLEDGE_BASE_DIR}")
    for path in created_files:
        print(path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
