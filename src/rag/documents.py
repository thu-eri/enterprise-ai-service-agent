import re
from pathlib import Path

from pydantic import BaseModel

from src.models import MachineModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANUALS_DIR = PROJECT_ROOT / "data" / "manuals"

SECTION_PATTERN = re.compile(
    r"^## (E\d+) - (.+)$",
    re.MULTILINE,
)


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    machine_model: MachineModel
    error_code: str
    revision: str
    title: str
    source: str
    text: str

    def metadata(self) -> dict[str, str]:
        return self.model_dump(
            exclude={"chunk_id", "text"}
        )


def extract_header(content: str, field: str) -> str:
    match = re.search(
        rf"^{re.escape(field)}:\s*(.+)$",
        content,
        re.MULTILINE,
    )

    if match is None:
        raise ValueError(f"Missing document field: {field}")

    return match.group(1).strip()


def parse_manual(path: Path) -> list[DocumentChunk]:
    content = path.read_text(encoding="utf-8")
    sections = list(SECTION_PATTERN.finditer(content))

    if not sections:
        raise ValueError(f"No error sections found in {path.name}")

    header = content[:sections[0].start()]

    document_id = extract_header(header, "Document ID")
    machine_model = extract_header(header, "Model")
    revision = extract_header(header, "Revision")

    chunks = []

    for index, section in enumerate(sections):
        error_code, title = section.groups()

        end = (
            sections[index + 1].start()
            if index + 1 < len(sections)
            else len(content)
        )

        body = content[section.end():end].strip()

        if not body:
            raise ValueError(
                f"Empty section: {document_id}:{error_code}"
            )

        text = (
            f"Machine model: {machine_model}\n"
            f"Error {error_code}: {title}\n\n"
            f"{body}"
        )

        chunks.append(
            DocumentChunk(
                chunk_id=f"{document_id}:{error_code}",
                document_id=document_id,
                machine_model=machine_model,
                error_code=error_code,
                revision=revision,
                title=title,
                source=path.name,
                text=text,
            )
        )

    return chunks


def load_chunks(
    manuals_dir: Path = MANUALS_DIR,
) -> list[DocumentChunk]:
    chunks = []

    for path in sorted(manuals_dir.glob("*.md")):
        chunks.extend(parse_manual(path))

    if not chunks:
        raise ValueError(f"No document chunks found in {manuals_dir}")

    chunk_ids = {chunk.chunk_id for chunk in chunks}

    if len(chunk_ids) != len(chunks):
        raise ValueError("Duplicate document chunk IDs")

    return chunks


if __name__ == "__main__":
    chunks = load_chunks()

    for chunk in chunks:
        print(f"{chunk.chunk_id} | {chunk.title}")

    print(f"\nTotal chunks: {len(chunks)}")