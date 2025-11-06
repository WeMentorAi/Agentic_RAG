from dotenv import load_dotenv
import re, unicodedata
import psycopg
from openai import OpenAI, BadRequestError

load_dotenv()

DSN = "postgresql://postgres:Wementor2025@localhost:2345/wementor_local"
MODEL = "text-embedding-3-small"
BATCH = 100
CTRL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")  # exclude \t \n \r

client = OpenAI()

def sanitize(x):
    if x is None:
        return None
    s = x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)
    s = s.replace("\r\n", "\n").replace("\r", "\n")   # normalize newlines
    s = CTRL.sub(" ", s)                              # remove control chars
    s = unicodedata.normalize("NFC", s).strip()
    return s if s else None

def embed_many(texts, ids=None, field="text"):
    clean = [sanitize(t) for t in texts]
    idx_map = [i for i, s in enumerate(clean) if s]   # only non-empty
    payload = [clean[i] for i in idx_map]

    if not payload:
        return [None for _ in texts]

    try:
        resp = client.embeddings.create(model=MODEL, input=payload)
        out = [None for _ in texts]
        for k, d in enumerate(resp.data):
            out[idx_map[k]] = d.embedding
        return out
    except BadRequestError:
        # probe individually to find bad inputs
        bad = []
        for k in idx_map:
            s = clean[k]
            try:
                client.embeddings.create(model=MODEL, input=s)
            except Exception as e1:
                bad.append((k, ids[k] if ids else None, field, len(s), repr(s[:120]), str(e1)))
        if bad:
            print("Intrări problematice:")
            for i, _id, f, L, prev, err in bad[:10]:
                print(f"- idx={i} id={_id} field={f} len={L} err={err}\n  preview={prev}")
        raise

with psycopg.connect(DSN) as conn, conn.cursor() as cur:
    while True:
        # 1) Only pick rows that need work AND have non-empty source text
        cur.execute(
            """
            SELECT problem_id, title, text
            FROM problem_vectorized
            WHERE
                (emb_title IS NULL AND title IS NOT NULL AND length(btrim(title)) > 0)
                OR
                (emb_text  IS NULL AND text  IS NOT NULL AND length(btrim(text))  > 0)
            ORDER BY problem_id
            LIMIT %s
            """,
            (BATCH,),
        )
        rows = cur.fetchall()
        if not rows:
            break

        ids    = [r[0] for r in rows]
        titles = [r[1] for r in rows]
        texts  = [r[2] for r in rows]

        e_titles = embed_many(titles, ids=ids, field="title")
        e_texts  = embed_many(texts,  ids=ids, field="text")

        total_updates = 0
        for _id, e_ti, e_tx in zip(ids, e_titles, e_texts):
            # 2) Idempotent updates: never overwrite existing vectors
            # 3) Don’t write NULLs; keep previous value if embedding is None
            cur.execute(
                """
                UPDATE problem_vectorized
                SET
                    emb_title = COALESCE(emb_title, %s::vector),
                    emb_text  = COALESCE(emb_text,  %s::vector)
                WHERE problem_id = %s
                  AND (emb_title IS NULL OR emb_text IS NULL)
                """,
                (e_ti, e_tx, _id),
            )
            total_updates += cur.rowcount

        conn.commit()

        # 4) Safety guard: if nothing changed in this batch, stop to avoid spinning
        if total_updates == 0:
            print("No progress in this batch; stopping to avoid an infinite loop.")
            break

print("Embeddings facut")
