from urllib.parse import quote_plus
import psycopg

# Build the DSN safely (handles special chars like #)
user = "postgres"
password = "Wementor2025"
host = "localhost"          # If your code runs in Docker, use host.docker.internal
port = 2345
db = "wementor_local"

dsn = f"postgresql://{user}:{quote_plus(password)}@{host}:{port}/{db}"

try:
    with psycopg.connect(dsn, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1;")
            print("Success:", cur.fetchone()[0])
            print(dsn)
except Exception as e:
    print("Connection failed:", e)