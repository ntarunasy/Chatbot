from rag.data_loader import load_all_documents
from rag.vectorstore import VectorStore
from rag.search import RAGSearch
from rag.embedding import EmbeddingPipeline
if __name__ == "__main__":
    # docs = load_all_documents("data")

    # chunks = EmbeddingPipeline().chunk_documents(docs)
    store = VectorStore("faiss_store")
    # store.build_from_documents(docs)
    store.load()
    # print(store.query("What is basic function of rag?",top_k=3))
    
    rag_search = RAGSearch()
    query = "What are the primary conclusions stated in the introduction of this document?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:",summary)