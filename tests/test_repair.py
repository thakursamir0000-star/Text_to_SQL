"""Tests for execution-feedback repair (ROADMAP_V3.md). No GPU, server or model file needed."""

import inspect
import sqlite3
from dataclasses import dataclass

import pytest

from t2sql.models import Generation
from t2sql.prompts import build_messages
from t2sql.repair import (
    VARIANTS,
    DatabaseNames,
    closest_name,
    database_names,
    generate_with_repair,
    repair_messages,
    snap_unknown_name,
)

SCHEMA = "CREATE TABLE student (id INTEGER, student_name TEXT);"
QUESTION = "How many students are there?"


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "school.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE student (id INTEGER, student_name TEXT)")
    connection.execute("CREATE TABLE course (course_id INTEGER, title TEXT, student_id INTEGER)")
    connection.executemany("INSERT INTO student VALUES (?, ?)", [(1, "Ann"), (2, "Bo"), (3, "Cy")])
    connection.commit()
    connection.close()
    return path


@dataclass
class ScriptedModel:
    """Returns the scripted replies in order and records every conversation it was shown."""

    replies: list[str]

    def __post_init__(self):
        self.conversations = []

    def generate_messages(self, messages, max_new_tokens=256):
        self.conversations.append(list(messages))
        return Generation(text=self.replies[len(self.conversations) - 1], latency_seconds=0.1,
                          prompt_tokens=10, completion_tokens=5)


GOOD = "SELECT count(*) FROM student;"
BAD_COLUMN = "SELECT studnt_name FROM student;"
BAD_OTHER = "SELECT count(*) FROM nope;"


# ── the repair prompt ───────────────────────────────────────────────

def test_repair_prompt_keeps_the_original_prompt_then_shows_the_error():
    messages = repair_messages(SCHEMA, QUESTION, BAD_COLUMN, "no such column: studnt_name")
    assert messages[:2] == build_messages(SCHEMA, QUESTION)  # the trained format, unchanged
    assert messages[2] == {"role": "assistant", "content": BAD_COLUMN}
    assert messages[3]["role"] == "user" and "no such column: studnt_name" in messages[3]["content"]
    assert len(messages) == 4


def test_repair_has_no_access_to_the_reference():
    assert "reference" not in inspect.signature(generate_with_repair).parameters
    assert set(VARIANTS) == {"A", "B", "C"} and VARIANTS["A"][0] == 1 and VARIANTS["C"] == (2, True)


# ── deterministic name snapping ─────────────────────────────────────

def test_names_are_read_from_the_database(database):
    names = database_names(database)
    assert set(names.tables) == {"student", "course"}
    assert {"student_name", "course_id", "title", "student_id", "id"} <= set(names.columns)


NAMES = DatabaseNames(tables=("student", "course"), columns=("id", "student_name", "title", "course_id"))


def test_a_misspelled_column_snaps_to_the_clearly_closest_real_name():
    fixed = snap_unknown_name(BAD_COLUMN, "no such column: studnt_name", NAMES)
    assert fixed == "SELECT student_name FROM student;"
    # a table-qualified error names the column after the dot
    assert snap_unknown_name("SELECT T1.studnt_name FROM student AS T1", "no such column: T1.studnt_name", NAMES) \
        == "SELECT T1.student_name FROM student AS T1"


def test_a_misspelled_table_snaps_too():
    assert snap_unknown_name("SELECT * FROM studnt", "no such table: studnt", NAMES) == "SELECT * FROM student"


@pytest.mark.parametrize("sql, error", [
    ("SELECT name FROM student", "no such column: name"),               # nothing close enough
    ("SELECT title FROM student", "no such column: title"),             # exists, in another table
    ("SELECT x FROM student", "syntax error"),                          # not an unknown-name error
    ("SELECT 1", ""),
])
def test_nothing_changes_without_a_clear_winner(sql, error):
    assert snap_unknown_name(sql, error, NAMES) is None


def test_two_equally_close_names_are_not_guessed():
    assert closest_name("score", ("scores", "scorer")) is None
    assert closest_name("studnt", ("student", "course")) == "student"


# ── the variants ────────────────────────────────────────────────────

def test_a_query_that_runs_is_never_retried(database):
    model = ScriptedModel([GOOD])
    for variant in "ABC":
        model.conversations.clear()
        result = generate_with_repair(model, database, SCHEMA, QUESTION, variant)
        assert result.sql == GOOD and result.model_calls == 1 and not result.needed_repair
        assert len(model.conversations) == 1


def test_a_wrong_but_valid_query_is_not_retried(database):
    wrong = "SELECT count(*) FROM course;"  # runs fine, but answers a different question
    model = ScriptedModel([wrong, GOOD])
    result = generate_with_repair(model, database, SCHEMA, QUESTION, "B")
    assert result.sql == wrong and result.model_calls == 1


def test_variant_a_repairs_once_using_the_database_error(database):
    model = ScriptedModel([BAD_OTHER, GOOD])
    result = generate_with_repair(model, database, SCHEMA, QUESTION, "A")
    assert result.sql == GOOD and result.repaired and result.needed_repair and result.model_calls == 2
    second_conversation = model.conversations[1]
    assert second_conversation[2]["content"] == BAD_OTHER
    assert "no such table: nope" in second_conversation[3]["content"]  # SQLite's own words
    assert result.prompt_tokens == 20 and result.completion_tokens == 10  # every call counted


def test_variant_a_stops_after_one_retry_but_b_goes_on(database):
    replies = [BAD_OTHER, "SELECT count(*) FROM nope2;", GOOD]
    a = generate_with_repair(ScriptedModel(list(replies)), database, SCHEMA, QUESTION, "A")
    assert not a.repaired and a.model_calls == 2 and a.sql == "SELECT count(*) FROM nope2;"
    b_model = ScriptedModel(list(replies))
    b = generate_with_repair(b_model, database, SCHEMA, QUESTION, "B")
    assert b.repaired and b.model_calls == 3 and b.sql == GOOD
    # each retry shows the latest failed query and its error
    assert b_model.conversations[2][2]["content"] == "SELECT count(*) FROM nope2;"


def test_variant_c_fixes_a_misspelled_name_without_calling_the_model_again(database):
    model = ScriptedModel([BAD_COLUMN])
    result = generate_with_repair(model, database, SCHEMA, QUESTION, "C")
    assert result.repaired and result.model_calls == 1
    assert [a.kind for a in result.attempts] == ["model", "snap"]
    assert result.sql == "SELECT student_name FROM student;"


def test_variant_c_falls_back_to_model_repair_when_snapping_cannot_help(database):
    model = ScriptedModel([BAD_OTHER, GOOD])
    result = generate_with_repair(model, database, SCHEMA, QUESTION, "C")
    assert result.repaired and result.model_calls == 2 and result.attempts[-1].kind == "model"


def test_a_query_still_failing_after_all_retries_is_returned_as_is(database):
    model = ScriptedModel([BAD_OTHER, BAD_OTHER, BAD_OTHER])
    result = generate_with_repair(model, database, SCHEMA, QUESTION, "B")
    assert not result.repaired and result.needed_repair and result.attempts[-1].error
    assert result.latency_seconds >= 0 and result.model_calls == 3
