from pathlib import Path
from typing import Any, List, Optional
from langchain_community.document_loaders import PyPDFLoader

def load_all_documents(data_dir:str)->List[Any]:
    data_path = Path(data_dir).resolve()
    print(f"[Debug] Data Path:{data_path}")
    documents=[]
    pdf_files = list(data_path.glob('**/*.pdf'))
    print(f"[Debug] found {len(pdf_files)} PDF files: {[str(f) for f in pdf_files]}")
    for pdf_file in pdf_files:
        print(f"[Debug] loading file:{pdf_file}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            loaded = loader.load()
            print(f"[Debug] loaded {len(loaded)} PDF docs from {pdf_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[Error] failed to load {pdf_file}:{e}")

    print(f"[Debug] total loaded documents:{len(documents)}")
    return documents

if __name__ == "__main__":
    docs = load_all_documents("data")
    print(f"loaded {len(docs)} documents.")
    print("Example document content:", docs[0] if docs else None)