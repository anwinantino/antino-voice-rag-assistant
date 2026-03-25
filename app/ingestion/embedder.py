import os
from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from pinecone import Pinecone, ServerlessSpec

class PipelineEmbedder:
    def __init__(self, index_name="antino-rag"):
        self.api_key = os.environ.get("PINECONE_API_KEY", "pcsk_3MW3z7_H25Wx2wocSJHUeqe9PzuaHmf6GW8MxczqbeBCUJrjjgqrAiyiDMEeSCZMH1Uusp")
        
        # Initialize Pinecone
        self.pc = Pinecone(api_key=self.api_key)
        
        self.index_name = index_name
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Create index if not exists
        if self.index_name not in self.pc.list_indexes().names():
            self.pc.create_index(
                name=self.index_name,
                dimension=384,
                metric='cosine',
                spec=ServerlessSpec(cloud='aws', region='us-east-1')
            )
            
        self.vector_store = PineconeVectorStore(
            index_name=self.index_name, 
            embedding=self.embeddings, 
            pinecone_api_key=self.api_key
        )

    def ingest_documents(self, documents: list[Document]):
        """
        Embed and store documents with metadata.
        Documents should include metadata: {"type": "text/image/table", "source": "url", "content": "..."}
        """
        if documents:
            self.vector_store.add_documents(documents)
