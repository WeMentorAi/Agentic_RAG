from dotenv import load_dotenv             
import os                                  
import psycopg                             # Psycopg 3: PostgreSQL driver for Python
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Utility to split long text into overlapping chunks
from rag_store import vector_store         # Your pre-configured LangChain PGVector store 

load_dotenv()                              
DB_URL = os.environ["DATABASE_URL"]        # Fetches the PostgreSQL connection string from environment

#fetch rows from DB(id, title, text)
with psycopg.connect(DB_URL, connect_timeout = 5) as conn:  # Opens a DB connection 
    with conn.cursor() as cur:                               
        cur.execute(                                         
            """
            SELECT problem_id, title, text                   
            FROM problem_vectorized                         
            WHERE text IS NOT NULL AND length(btrim(text)) > 0  
            ORDER BY problem_id                              -- Stable ordering to make run behavior deterministic
            """
        )
        rows = cur.fetchall()                                # Pulls all result rows into a Python list of tuples

#chunk text
splitter = RecursiveCharacterTextSplitter(                   # Constructs a recursive splitter that respects boundaries
    chunk_size= 1200,                                        
    chunk_overlap = 150                                      
)
docs, ids =[], []                                            # Accumulators: chunk Documents and their stable IDs

for problem_id, title, body in rows:                         # Iterate each DB row (id, title, text body)
    if not body:                                             
        continue
    chunks = splitter.create_documents([body])               # Split the body into LangChain Document chunks
    for idx, doc in enumerate(chunks):             # Walk each chunk with its position index
        doc.metadata.update({                                # Enrich each chunk with useful metadata
            "problem_id" : problem_id,                       
            "title" : title,                                
            "source": "problem_vectorized",                 
            "chunk_index": idx,                             
        })
        docs.append(doc)                                     
        ids.append(f"{problem_id}:{idx}")                    

if docs:                                                     # Only write if there’s something to store
    vector_store.add_documents(docs, ids=ids)                