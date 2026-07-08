import os
from dotenv import load_dotenv
import qdrant_client
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from src.ingestion.pipeline import get_settings

load_dotenv()

def get_query_engine(collection_name: str = "ntai_raptor_baseline"):
    """Initialize Query Engine from Qdrant."""
    
    get_settings()
    
    qdrant_host = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port = int(os.getenv("QDRANT_PORT", "6333"))
    
    client = qdrant_client.QdrantClient(host=qdrant_host, port=qdrant_port)
    vector_store = QdrantVectorStore(client=client, collection_name=collection_name)
    
    # Create Index from vector store (no need to chunk again)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    
    # Return query engine
    return index.as_query_engine(similarity_top_k=10)

if __name__ == "__main__":
    engine = get_query_engine()
    print("Ready to receive questions!")
    while True:
        try:
            query = input("Ask: ")
            if query.lower() in ['exit', 'quit']:
                break
            response = engine.query(query)
            print(f"Answer: {response}\n")
        except KeyboardInterrupt:
            break
