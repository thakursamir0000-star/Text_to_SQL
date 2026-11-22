from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from t2sql.evaluate import execute_read_only
from t2sql.extract import extract_sql
from t2sql.models import local_model_from_env
from t2sql.prompts import make_prompt
from t2sql.schema import schema_from_database, select_relevant_schema

st.set_page_config(page_title="Ask a SQLite database", page_icon="🗃️", layout="wide")
st.title("Ask a SQLite database")
st.caption("A local, quantized text-to-SQL model. Generated queries are executed read-only.")


def available_spider_databases(root: Path) -> dict[str, Path]:
    if not root.exists():
        return {}
    return {path.stem: path for path in sorted(root.glob("*/*.sqlite"))}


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
        temp_dir = Path(tempfile.mkdtemp(prefix="t2sql-demo-"))
        database_path = temp_dir / "upload.sqlite"
        database_path.write_bytes(upload.getvalue())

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
                    generation = local_model_from_env().generate(
                        make_prompt(select_relevant_schema(prompt_schema, question, 5000), question),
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
            result = execute_read_only(database_path, sql, timeout_seconds=5.0)
            left, right = st.columns(2)
            left.metric("Model latency", f"{generation.latency_seconds:.2f} s")
            right.metric("SQL latency", f"{result.latency_seconds:.3f} s")
            if result.ok:
                st.dataframe(pd.DataFrame(result.rows), use_container_width=True)
            else:
                st.error(result.error)
    except sqlite3.DatabaseError as exc:
        st.error(f"That file is not a readable SQLite database: {exc}")
