import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


DOCUMENTS_DIR = "data/documents"
VECTOR_STORE_DIR = "data/vector_store"


def load_documents():
    """
    Loads all PDF documents from data/documents/.
    """
    loader = PyPDFDirectoryLoader(DOCUMENTS_DIR)
    documents = loader.load()
    return documents


def split_documents(documents):
    """
    Splits documents into smaller chunks for retrieval.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


def get_embedding_model():
    """
    Uses a HuggingFace embedding model.
    This avoids using paid embeddings.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings


def build_vector_store():
    """
    Builds and persists the Chroma vector store.
    Run this once after adding documents.
    """
    documents = load_documents()
    chunks = split_documents(documents)
    embeddings = get_embedding_model()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_STORE_DIR
    )

    print(f"Loaded {len(documents)} documents.")
    print(f"Created {len(chunks)} chunks.")
    print(f"Vector store saved to {VECTOR_STORE_DIR}.")

    return vector_store


def load_vector_store():
    """
    Loads existing Chroma vector store from disk.
    """
    embeddings = get_embedding_model()

    vector_store = Chroma(
        persist_directory=VECTOR_STORE_DIR,
        embedding_function=embeddings
    )

    return vector_store


def retrieve_context(query, k=3):
    """
    Retrieves the top-k most relevant chunks for a user query.
    Returns them as one string to be passed to the LLM.
    """
    vector_store = load_vector_store()

    results = vector_store.similarity_search(query, k=k)

    context = "\n\n".join([doc.page_content for doc in results])

    return context


if __name__ == "__main__":
    build_vector_store()

    test_query = "What is bounce rate in e-commerce?"
    context = retrieve_context(test_query)

    print("\n--- Retrieved Context ---")
    print(context)