"""Data loading, SQLite ingestion, and SQL analytics runner."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_CSV = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn.db"
DEFAULT_SQL_PATH = PROJECT_ROOT / "sql" / "queries.sql"


def load_raw_data(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV dataset.

    Args:
        csv_path: Optional path to the raw CSV file. Defaults to
            ``data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv``.

    Returns:
        Raw DataFrame loaded from CSV.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
    """
    path = Path(csv_path) if csv_path is not None else DEFAULT_RAW_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Please place "
            "WA_Fn-UseC_-Telco-Customer-Churn.csv in data/raw/."
        )
    return pd.read_csv(path)


def load_to_sqlite(
    df: pd.DataFrame,
    db_path: Optional[Path] = None,
    table_name: str = "telco_churn",
) -> Path:
    """Persist a DataFrame into a SQLite database table.

    Args:
        df: DataFrame to write into SQLite.
        db_path: Optional path to the SQLite database file.
        table_name: Target SQLite table name.

    Returns:
        Path to the created/updated SQLite database.
    """
    target_db = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    target_db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(target_db) as conn:
        df.to_sql(table_name, conn, if_exists="replace", index=False)
    return target_db


def _parse_sql_file(sql_text: str) -> list[tuple[str, str]]:
    """Parse a SQL file containing titled queries separated by semicolons.

    Args:
        sql_text: Full contents of the SQL file.

    Returns:
        List of ``(title, sql_statement)`` tuples.
    """
    queries: list[tuple[str, str]] = []
    for block in sql_text.split(";"):
        lines = [line for line in block.strip().splitlines() if line.strip()]
        if not lines:
            continue
        title = f"Query {len(queries) + 1}"
        sql_lines: list[str] = []
        for line in lines:
            if line.strip().startswith("--") and not sql_lines:
                title = line.strip().lstrip("-").strip()
            else:
                sql_lines.append(line)
        statement = "\n".join(sql_lines).strip()
        if statement:
            queries.append((title, statement))
    return queries


def run_sql_queries(
    db_path: Optional[Path] = None,
    queries_path: Optional[Path] = None,
    print_results: bool = True,
) -> dict[str, pd.DataFrame]:
    """Execute all SQL queries in ``sql/queries.sql`` against SQLite.

    Args:
        db_path: Optional path to the SQLite database.
        queries_path: Optional path to the SQL queries file.
        print_results: Whether to print formatted query outputs to stdout.

    Returns:
        Dictionary mapping each query title to its resulting DataFrame.
    """
    target_db = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    sql_file = Path(queries_path) if queries_path is not None else DEFAULT_SQL_PATH

    if not target_db.exists():
        raise FileNotFoundError(f"SQLite database not found at {target_db}")
    if not sql_file.exists():
        raise FileNotFoundError(f"SQL file not found at {sql_file}")

    sql_text = sql_file.read_text(encoding="utf-8")
    parsed_queries = _parse_sql_file(sql_text)

    results: dict[str, pd.DataFrame] = {}
    with sqlite3.connect(target_db) as conn:
        for title, statement in parsed_queries:
            result_df = pd.read_sql_query(statement, conn)
            results[title] = result_df
            if print_results:
                print(f"\n=== {title} ===")
                print(result_df.to_string(index=False))
    return results


if __name__ == "__main__":
    raw_df = load_raw_data()
    db_file = load_to_sqlite(raw_df)
    print(f"Loaded {len(raw_df)} rows into SQLite database: {db_file}")
    run_sql_queries(db_path=db_file, print_results=True)
