"""Load documents and split them into overlapping chunks."""
from dataclasses import dataclass
from pathlib import Path

from common import config


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.source}#{self.index}"


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Pack whole words into chunks of at most `size` characters.

    Each new chunk repeats the last words (up to `overlap` characters) of the previous
    one, so a fact that sits on a boundary is not lost. A single word longer than
    `size` is kept whole.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be between 0 and size - 1")
    chunks: list[str] = []
    current: list[str] = []
    for word in text.split():
        if current and len(" ".join(current + [word])) > size:
            chunks.append(" ".join(current))
            tail: list[str] = []
            for previous in reversed(current):
                if len(" ".join([previous] + tail)) > overlap:
                    break
                tail.insert(0, previous)
            current = tail if len(" ".join(tail + [word])) <= size else []
        current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_chunks(docs_dir: Path | None = None) -> list[Chunk]:
    """Split each document by '## ' section first, so topics are not mixed together."""
    docs_dir = Path(docs_dir or config.DOCS_DIR)
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.txt")):
        title, *sections = path.read_text(encoding="utf-8").split("\n## ")
        title = title.lstrip("# ").strip().splitlines()[0]
        number = 0
        for section in sections:
            heading, _, body = section.partition("\n")
            for piece in split_text(body, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                number += 1
                # The title and heading give every chunk its own context.
                chunks.append(Chunk(path.name, number, f"{title} - {heading.strip()}: {piece}"))
    if not chunks:
        raise ValueError(f"No '## ' sections found in any .txt file in {docs_dir}")
    return chunks
