from dataclasses import dataclass
from typing import List

from langchain_community.document_loaders import FileSystemBlobLoader
from langchain_community.document_loaders.generic import GenericLoader
from langchain_core.documents import Document
from langchain_pymupdf4llm import PyMuPDF4LLMParser

@dataclass
class DocumentLoader:
    """文档加载器"""
    path: str
    pattern: str = "*.pdf"

    def load(self) -> List[Document]:
        loader = GenericLoader(
            blob_loader=FileSystemBlobLoader(
                path=self.path,
                glob=self.pattern,
            ),
            blob_parser=PyMuPDF4LLMParser(),
        )
        return loader.load()


