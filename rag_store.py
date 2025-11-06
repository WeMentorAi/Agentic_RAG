import os
from dotenv import load_dotenv
from langchain_community.document_loaders.notiondb import DATABASE_URL
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector


load_dotenv()
DB_URL = os.environ["DATABASE_URL"]

embeddings = OpenAIEmbeddings(model = "text-embedding-3-small")
vector_store = PGVector(
    connection=DB_URL,
    collection_name="",
    embeddings=embeddings,
    embedding_length=1536,
    create_extension=True,    #Auto Create Extension if not exists
    use_jsonb = True         #JSONB for metadata
)
