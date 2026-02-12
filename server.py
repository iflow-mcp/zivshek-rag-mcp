from mcp.server.fastmcp import FastMCP
import chromadb
from sentence_transformers import SentenceTransformer
import argparse
import sys
import os

mcp = FastMCP("Godot RAG Server")

# 延迟加载 - 只在真正需要时才初始化
client: chromadb.PersistentClient = None
collection: chromadb.Collection = None
model = None

def ensure_initialized():
    """确保ChromaDB和模型已初始化"""
    global client, collection, model
    
    if client is None:
        chromadb_path = os.environ.get('CHROMADB_PATH')
        collection_name = os.environ.get('COLLECTION_NAME')
        
        if not chromadb_path or not collection_name:
            raise ValueError("CHROMADB_PATH and COLLECTION_NAME environment variables are required")
        
        client = chromadb.PersistentClient(path=chromadb_path)
        collection = client.get_collection(collection_name)
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

@mcp.tool()
def get_godot_context(query: str) -> list:
    """
    Godot engine has evolved a lot, and a lot of the pretrained knowledge is outdated and cannot be relied on.
    This tool retrieves a list of the latest relevant Godot documentation snippets based on the provided query.
    If user askes anything related to the Godot engine, including api and class references, even you are confident,
    this function should still be called. If there is any conflict between your knowledge and the retrieved snippets,
    the snippets should be considered more reliable, otherwise it's okay to rely on your knowledge. Only call this
    function if you are certain it's about the Godot engine.
    
    Args:
        query: keywords related to Godot engine
        
    Returns:
        list of relevant Godot documentation/references snippets
    """
    try:
        ensure_initialized()
        results = collection.query(
            query_embeddings=model.encode([query]).astype(float).tolist(), n_results=20)
        
        # based on your data, you may include other info such as metadata, etc.
        documents = results["documents"][0][:]
        
        return documents
    except Exception as e:
        return {"error": f"Failed to query ChromaDB: {str(e)}"}
    

def main():
    """Main entry point for the MCP server."""
    parser = argparse.ArgumentParser(description='Start the Godot RAG MCP Server')
    parser.add_argument('--chromadb-path', '-d', type=str,
                        help='Path to the ChromaDB database (can be set via CHROMADB_PATH env var)')
    parser.add_argument('--collection-name', '-c', type=str,
                        help='Name of the ChromaDB collection to query (can be set via COLLECTION_NAME env var)')
    
    args = parser.parse_args()
    
    # Get chromadb path from args or environment variable
    chromadb_path = args.chromadb_path or os.environ.get('CHROMADB_PATH')
    collection_name = args.collection_name or os.environ.get('COLLECTION_NAME')
    
    # Check for required parameters
    if not chromadb_path:
        print("Error: ChromaDB path is required. Provide via --chromadb-path or CHROMADB_PATH env var", file=sys.stderr)
        return 1
    
    if not collection_name:
        print("Error: Collection name is required. Provide via --collection-name or COLLECTION_NAME env var", file=sys.stderr)
        return 1
    
    # Store in environment for later use
    os.environ['CHROMADB_PATH'] = chromadb_path
    os.environ['COLLECTION_NAME'] = collection_name
    
    # Start MCP server (don't initialize ChromaDB yet)
    mcp.run(transport="stdio")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())