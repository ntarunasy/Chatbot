from typing import Any, List,Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from rag.data_loader import load_all_documents

class EmbeddingPipeline:
    def __init__(self, model_name:str="all-MiniLM-L6-v2", chunk_size:int=1000, chunk_overlap: int=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(model_name)
        print(f"[Info] Loaded embedding model: {model_name}")
    
    def chunk_documents(self,documents:List[Any])->List[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size = self.chunk_size,
            chunk_overlap = self.chunk_overlap,
            length_function = len,
            separators=["\n\n","\n"," ",""]
        )
        chunks = splitter.split_documents(documents)
        print(f"[Info] Split {len(documents)} documents into {len(chunks)} chunks.")
        return chunks
    def embed_chunks(self,chunks:List[str])->np.ndarray:
        texts = [chunk.page_content for chunk in chunks]
        print(f"[Info] Embedding {len(texts)} chunks...")
        embeddings = self.model.encode(texts,show_progress_bar=True)
        print(f"[Info] Generated embeddings with shape:{embeddings.shape}")
        return embeddings
    
if __name__ == "__main__":
    docs = load_all_documents("data")
    emb_pipe = EmbeddingPipeline()
    chunks = emb_pipe.chunk_documents(docs)
    embeddings = emb_pipe.embed_chunks(chunks)
    print(f"[Info] Example embedding: ",embeddings[0] if len(embeddings)>0 else None)