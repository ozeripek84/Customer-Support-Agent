"""The help centre: one chunk per section, each with a stable ID that an answer can cite."""

import re
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from support_agent import config

SECTION = re.compile(r"^## (?P<title>.+?) \{#(?P<id>[\w-]+)\}\n+(?P<text>.+?)(?=^## |\Z)", re.M | re.S)


def load() -> list[Document]:
    """A section is 30 to 60 words and holds one rule, so it is never cut in the middle."""
    docs = []
    for path in sorted((config.DATA / "policies").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        page = text.splitlines()[0].lstrip("# ")
        for m in SECTION.finditer(text):
            title = f"{page}: {m['title']}"
            docs.append(
                Document(
                    id=f"{path.stem}#{m['id']}",
                    page_content=f"{title}. {m['text'].strip()}",
                    metadata={"id": f"{path.stem}#{m['id']}", "title": title},
                )
            )
    return docs


class LocalEmbeddings(Embeddings):
    """bge-small through ONNX: no GPU, no key, about 70 MB."""

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        self.model = TextEmbedding(config.EMBEDDING_MODEL, cache_dir=str(config.MODELS))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


@lru_cache(maxsize=1)
def store() -> InMemoryVectorStore:
    store = InMemoryVectorStore(LocalEmbeddings())
    store.add_documents(load())
    return store


def search(question: str, k: int = config.TOP_K) -> list[Document]:
    return store().similarity_search(question, k=k)
