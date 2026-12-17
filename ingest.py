"""Build the search indexes from notebooks/*.ipynb.
Creates: docs.json (for BM25) and chroma_db/ (for semantic search).
Run again any time a notebook changes."""
import glob, json, os, shutil
from chunker import chunk_notebook

def main():
    chunks = []
    for path in sorted(glob.glob("notebooks/*.ipynb")):
        c = chunk_notebook(path, os.path.basename(path))
        print(f"{os.path.basename(path):28s} {len(c):3d} chunks")
        chunks += c
    json.dump(chunks, open("docs.json", "w", encoding="utf-8"))

    from langchain_core.documents import Document
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma

    docs = [Document(page_content=c["text"],
                     metadata={"file": c["file"], "cell": c["cell"], "part": c["part"]})
            for c in chunks]
    shutil.rmtree("chroma_db", ignore_errors=True)
    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    Chroma.from_documents(docs, emb, persist_directory="chroma_db")
    print("Indexed", len(docs), "chunks total")

if __name__ == "__main__":
    main()
