import os 
import faiss
import numpy as np
import pickle
from typing import List,Any
from sentence_transformers import SentenceTransformer
from rag.embedding import EmbeddingPipeline

class VectorStore:
    def __init__(self,persist_dir:str="faiss_store",embedding_model:str="all-MiniLM-L6-v2",chunk_size:int=1000, chunk_overlap: int=200):
        self.persist_dir = "vectorstore"
        os.makedirs(self.persist_dir,exist_ok=True)
        self.index = None
        self.metadata = []
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(embedding_model)
        print(f"[Info] loaded embedding model: {embedding_model}")
    
    def build_from_documents(self,documents:List[Any]):
        print(f"[Info] Building vector store with {len(documents)} documents...")
        emb_pipe = EmbeddingPipeline(model_name=self.embedding_model,chunk_size=self.chunk_size,chunk_overlap=self.chunk_overlap)
        chunks = emb_pipe.chunk_documents(documents)
        embeddings = emb_pipe.embed_chunks(chunks)
        metadatas = [{"text":chunk.page_content} for chunk in chunks]
        self.add_embeddings(np.array(embeddings),metadatas)
        self.save()
        print(f"[Info] Vector store built and saved to {self.persist_dir}")
    
    def add_embeddings(self,embeddings:np.ndarray,metadatas:List[dict]):
        dim = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        if metadatas:
            self.metadata.extend(metadatas)
        print(f"[Info] added {embeddings.shape[0]} vectors to FAISS index")
    
    def save(self):
        faiss_path = os.path.join(self.persist_dir,"faiss.index")
        meta_path = os.path.join(self.persist_dir,"metadata.pkl")
        faiss.write_index(self.index,faiss_path)
        with open(meta_path,"wb") as f:
            pickle.dump(self.metadata,f)
        print(f"[Info] saved FAISS index and and metadata to {self.persist_dir}")
    
    def load(self):
        faiss_path = os.path.join(self.persist_dir,"faiss.index")
        meta_path = os.path.join(self.persist_dir,"metadata.pkl")
        self.index = faiss.read_index(faiss_path)
        with open(meta_path,"rb") as f:
            self.metadata = pickle.load(f)
        print(f"[info] loaded FAISS index and metadata from {self.persist_dir}")

    def search(self,query_embedding:np.ndarray,top_k:int=5):
        D, I = self.index.search(query_embedding,top_k)
        results = []
        for idx, dist in zip(I[0],D[0]):
            meta = self.metadata[idx] if idx<len(self.metadata) else None
            results.append({"index":idx,"distance":dist,"metadata":meta})
        return results
    
    def query(self,query_text: str,top_k:int=5):
        print(f"[Info] Querying vector store for '{query_text}'")
        query_emb = self.model.encode([query_text]).astype('float32')
        return self.search(query_emb,top_k=top_k)
    
if __name__ == "__main__":
    from rag.data_loader import load_all_documents
    docs = load_all_documents("data")
    store = VectorStore("faiss_store")
    store.build_from_documents(docs)
    store.load()
    print(store.query("Explain Rag?", top_k=3))
