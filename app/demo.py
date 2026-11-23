from __future__ import annotations

import os
import re
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from t2sql.evaluate import execute_read_only
from t2sql.extract import extract_sql
from t2sql.models import local_model_from_env
from t2sql.prompts import build_messages
from t2sql.schema import schema_from_database, select_relevant_schema

st.set_page_config(page_title="Ask a SQLite database", page_icon="🗃️", layout="wide")
st.title("Ask a SQLite database")
st.caption("A local, quantized text-to-SQL model. Generated queries are executed read-only.")
st.sidebar.header("Model")
st.sidebar.code(os.getenv("T2SQL_API_MODEL", "t2sql-q4"))
st.sidebar.caption("Greedy decoding · read-only SQLite · 5 s SQL timeout")
st.sidebar.header("Example")
st.sidebar.write("For `college_2`: How many students are in each department?")


def available_spider_databases(root: Path) -> dict[str, Path]:
    if not root.exists():
        return {}
    return {path.stem: path for path in sorted(root.glob("*/*.sqlite"))}


def referenced_tables(database: Path, sql: str) -> list[str]:
    uri = database.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        known = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
    candidates = re.findall(
        r"\b(?:FROM|JOIN)\s+[`\"\[]?([A-Za-z_][\w$]*)", sql, re.IGNORECASE
    )
    lookup = {name.lower(): name for name in known}
    return sorted({lookup[name.lower()] for name in candidates if name.lower() in lookup})


def uploaded_database(upload) -> Path:
    payload = upload.getvalue()
    fingerprint = hash(payload)
    if st.session_state.get("upload_fingerprint") != fingerprint:
        previous = st.session_state.pop("upload_tempdir", None)
        if previous is not None:
            previous.cleanup()
        temporary = tempfile.TemporaryDirectory(prefix="t2sql-demo-")
        path = Path(temporary.name) / "upload.sqlite"
        path.write_bytes(payload)
        st.session_state.upload_tempdir = temporary
        st.session_state.upload_path = str(path)
        st.session_state.upload_fingerprint = fingerprint
    return Path(st.session_state.upload_path)


data_root = Path(os.getenv("T2SQL_SPIDER_DATABASES", "data/spider/database"))
options = available_spider_databases(data_root)
source = st.radio("Database source", ["Spider dev database", "Upload SQLite"], horizontal=True)
database_path: Path | None = None

if source == "Spider dev database":
    if options:
        selected = st.selectbox("Database", list(options))
        database_path = options[selected]
    else:
        st.info("Set T2SQL_SPIDER_DATABASES to the Spider database directory, or upload a file.")
else:
    upload = st.file_uploader("SQLite database", type=["sqlite", "sqlite3", "db"])
    if upload:
        database_path = uploaded_database(upload)
        if st.button("Remove uploaded database"):
            st.session_state.upload_tempdir.cleanup()
            for key in ("upload_tempdir", "upload_path", "upload_fingerprint"):
                st.session_state.pop(key, None)
            st.rerun()

if database_path:
    try:
        schema = schema_from_database(database_path, sample_rows=3)
        with st.expander("Schema and sample rows"):
            st.code(schema, language="sql")
        question = st.text_input("Question", placeholder="Which department has the most employees?")
        if st.button("Generate and run", type="primary", disabled=not question):
            try:
                with st.spinner("Generating SQL locally… This can take several minutes on CPU."):
                    prompt_schema = schema_from_database(database_path, sample_rows=0)
                    messages = build_messages(
                        select_relevant_schema(prompt_schema, question, 5000), question
                    )
                    generation = local_model_from_env().generate_messages(
                        messages,
                        max_new_tokens=64,
                    )
                    sql = extract_sql(generation.text)
            except requests.Timeout:
                st.error(
                    "The local model is still taking too long. Try again after the current request "
                    "finishes, or increase T2SQL_API_TIMEOUT_SECONDS."
                )
                st.stop()
            except requests.RequestException as exc:
                st.error(f"The local model API request failed: {exc}")
                st.stop()
            st.subheader("Generated SQL")
            st.code(sql, language="sql")
            used = referenced_tables(database_path, sql)
            st.caption("Tables used: " + (", ".join(used) if used else "none recognized"))
            result = execute_read_only(database_path, sql, timeout_seconds=5.0)
            left, right = st.columns(2)
            left.metric("Model latency", f"{generation.latency_seconds:.2f} s")
            right.metric("SQL latency", f"{result.latency_seconds:.3f} s")
            if result.ok:
                if result.query_plan:
                    with st.expander("SQLite query plan"):
                        st.code("\n".join(str(row) for row in result.query_plan))
                display_rows = result.rows[:500]
                st.dataframe(
                    pd.DataFrame(display_rows, columns=result.columns),
                    use_container_width=True,
                )
                if len(result.rows) > len(display_rows):
                    st.info(f"Showing 500 of {len(result.rows)} rows.")
            else:
                st.error(result.error)
    except sqlite3.DatabaseError as exc:
        st.error(f"That file is not a readable SQLite database: {exc}")
