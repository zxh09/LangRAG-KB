from dataclasses import dataclass
from typing import Tuple, List

from langchain_core.documents import Document

from rag.loader import DocumentLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter


@dataclass
class MarkdownTextSplitter:
    """Markdown文本切割器"""
    path: str
    chunk_size: int = 500
    chunk_overlap: int = 200
    headers_to_split_on: List[Tuple[str, str]] = None

    def split_text(self) -> list[Document]:

        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on, strip_headers=False
        )

        all_chunks = []
        for doc_idx, doc_content in enumerate(DocumentLoader(path=self.path).load()):
            chunks = markdown_splitter.split_text(doc_content.page_content)
            for chunk in chunks:
                # 添加文档级别的元数据
                chunk.metadata["document_index"] = doc_idx
                chunk.metadata["document_source"] = f"doc_{doc_idx}"
            all_chunks.extend(chunks)

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )

        return text_splitter.split_documents(all_chunks)
