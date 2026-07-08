import os
from dotenv import load_dotenv
import qdrant_client
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings,
)
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

# Load configuration from .env file
load_dotenv()

def get_settings():
    """Initialize LlamaIndex Settings using free models."""
    # Initialize local embedding model
    embed_model_name = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5")
    Settings.embed_model = HuggingFaceEmbedding(model_name=embed_model_name)
    
    # Initialize LLM (Ollama)
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    # Change 'phi3' or 'llama3' depending on the model you have pulled in Ollama
    Settings.llm = Ollama(model="phi3", base_url=ollama_url, request_timeout=120.0)
    
    return Settings

def build_index(data_dir: str = "data/raw", collection_name: str = "ntai_raptor_baseline"):
    """Read data and push to Qdrant."""
    print(f"Loading documents from {data_dir}...")
    documents = SimpleDirectoryReader(data_dir, required_exts=[".txt", ".pdf"], recursive=True).load_data()
    print(f"Loaded {len(documents)} documents.")

    if len(documents) == 0:
        print("No documents found in data/raw. Please add .txt or .pdf files there.")
        return None

    # Initialize Settings
    get_settings()

    # Connect to Qdrant
    qdrant_host = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port = int(os.getenv("QDRANT_PORT", "6333"))
    
    print(f"Connecting to Qdrant at {qdrant_host}:{qdrant_port}...")
    client = qdrant_client.QdrantClient(host=qdrant_host, port=qdrant_port)
    vector_store = QdrantVectorStore(client=client, collection_name=collection_name)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    print("Creating Vector Index (Chunking & Embedding)...")
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True
    )
    print("Finished creating Index.")
    return index

if __name__ == "__main__":
    build_index()
