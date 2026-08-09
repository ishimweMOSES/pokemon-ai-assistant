"""
streamlit_app.py

Web version of the Pokemon AI Assistant, built for deployment on
Streamlit Community Cloud. Same core logic as ai_assistant.py
(question -> SQL -> run -> plain-English answer), adapted to:
  - Read credentials from st.secrets instead of a local .env file
  - Present a chat-style interface instead of a terminal loop
  - Cache the DB connection and Groq client across reruns

To run locally for testing:
    streamlit run streamlit_app.py
"""
import psycopg2
import streamlit as st
from groq import Groq

st.set_page_config(page_title="Pokémon Data Assistant", page_icon="🔮", layout="centered")

MODEL_NAME = "llama-3.1-8b-instant"

SCHEMA_DESCRIPTION = """
Table: my_analytics_view
Columns:
  id                BIGINT   - unique Pokemon id
  name              TEXT     - Pokemon name
  generation        INT      - generation number, 1-9
  primary_type      TEXT     - main type, e.g. 'fire', 'water', 'dragon'
  secondary_type    TEXT     - second type if the Pokemon has one, can be NULL
  height_m          NUMERIC  - height in meters
  weight_kg         NUMERIC  - weight in kilograms
  base_experience   NUMERIC  - base experience points awarded for defeating it
  hp                NUMERIC  - base HP stat
  attack            NUMERIC  - base Attack stat
  defense           NUMERIC  - base Defense stat
  special_attack    NUMERIC  - base Special Attack stat
  special_defense   NUMERIC  - base Special Defense stat
  speed             NUMERIC  - base Speed stat
  total_base_stats  NUMERIC  - sum of hp+attack+defense+special_attack+special_defense+speed
  is_legendary      BOOLEAN  - true if Legendary or Mythical
"""


class UnansweredQuestionError(Exception):
    """Raised when the question can't reasonably be turned into SQL."""


@st.cache_resource
def get_groq_client() -> Groq:
    return Groq(api_key=st.secrets["GROQ_API_KEY"])


def get_connection():
    """
    Open a fresh PostgreSQL connection using Streamlit secrets.
    Not cached as a resource since a single long-lived connection can
    go stale on a hosted app; a new short-lived connection per query
    is more reliable for this use case.
    """
    return psycopg2.connect(
        host=st.secrets["PG_HOST"],
        port=st.secrets["PG_PORT"],
        dbname=st.secrets["PG_DATABASE"],
        user=st.secrets["PG_USER"],
        password=st.secrets["PG_PASSWORD"],
        sslmode=st.secrets.get("PG_SSLMODE", "require"),
    )


def question_to_sql(question: str) -> str:
    prompt = f"""You write PostgreSQL queries. Only use this table and columns:
{SCHEMA_DESCRIPTION}

Rules:
- Only output the raw SQL query, nothing else. No explanation, no markdown fences.
- Only use SELECT statements. Never write INSERT, UPDATE, DELETE, or DROP.
- Only query the my_analytics_view table.
- If the question cannot be answered using these columns, respond with exactly: NOT_ANSWERABLE

Question: {question}
SQL query:"""

    response = get_groq_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=300,
    )
    sql = response.choices[0].message.content.strip()
    sql = sql.replace("```sql", "").replace("```", "").strip()

    if sql == "NOT_ANSWERABLE" or not sql.lower().startswith("select"):
        raise UnansweredQuestionError(
            "I couldn't turn that question into a query I'm confident about. "
            "Could you rephrase it, or ask about type, generation, base stats "
            "(HP, Attack, Defense, Speed, etc.), height, weight, or legendary status?"
        )
    return sql


def run_sql(sql: str):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SET statement_timeout = 5000;")
            cur.execute("SET TRANSACTION READ ONLY;")
            cur.execute(sql)
            columns = [desc[0] for desc in cur.description]
            rows = cur.fetchall()
        return columns, rows
    finally:
        conn.close()


def result_to_sentence(question: str, columns, rows) -> str:
    prompt = f"""A user asked: "{question}"

The database returned these results (columns: {columns}):
{rows[:10]}

Write one short, clear, plain-English sentence answering the question using
this data. The number of rows returned reflects the query's design (for
example, a query asking for the "top" or "most" result is expected to
return exactly one row) — do not interpret a single row as meaning the
dataset itself only contains one record. If the result is genuinely empty,
say so honestly instead of making something up. Do not mention SQL,
databases, rows, or queries in your answer."""

    response = get_groq_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=150,
    )
    return response.choices[0].message.content.strip()


def ask(question: str) -> str:
    try:
        sql = question_to_sql(question)
    except UnansweredQuestionError as e:
        return str(e)

    try:
        columns, rows = run_sql(sql)
    except psycopg2.Error:
        return (
            "I tried to look that up but ran into a database error. "
            "Could you try rephrasing your question?"
        )

    if not rows:
        return "I couldn't find any data matching that question."

    try:
        return result_to_sentence(question, columns, rows)
    except Exception:
        return f"Here's the raw result I found: {rows[:5]}"


# ===== UI =====
st.title("🔮 Pokémon Data Assistant")
st.caption(
    "Ask a plain-English question about 1,025 Pokémon — base stats, types, "
    "generations, and Legendary status. Built for the Introduction to Big Data "
    "final project (PokéAPI dataset)."
)

with st.expander("Example questions"):
    st.markdown(
        "- Which type has the most legendary Pokémon?\n"
        "- What is the average attack stat for fire type pokemon?\n"
        "- Which generation has the highest average total base stats?\n"
        "- How many water type pokemon are there?"
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask about the Pokémon data..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ask(question)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
