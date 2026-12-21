"""A small SQLite database of FAKE employee/HR data for the sql_query tool.

Everything here is randomly generated (fixed seed, so it's the same every time).
None of it describes real GitLab employees.
"""

from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE departments (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE employees (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(id),
    manager_id INTEGER REFERENCES employees(id),   -- NULL for department heads
    country TEXT NOT NULL,
    start_date TEXT NOT NULL                        -- ISO date, e.g. 2023-04-17
);
CREATE TABLE pto (
    employee_id INTEGER NOT NULL REFERENCES employees(id),
    year INTEGER NOT NULL,
    days_taken REAL NOT NULL,
    days_planned REAL NOT NULL,                     -- booked but not yet taken
    PRIMARY KEY (employee_id, year)
);
"""

@dataclass(frozen=True)
class SQLDialect:
    """What the LLM needs to know to write SQL for one engine."""

    name: str
    like_hint: str


SQLITE = SQLDialect("SQLite", "name LIKE '%x%' is already case-insensitive")
DATABRICKS = SQLDialect("Databricks SQL", "use name ILIKE '%x%'; LIKE is case-sensitive here")


def schema_description(dialect: SQLDialect = SQLITE) -> str:
    """Plain-English description given to the LLM so it can write correct SQL."""
    return f"""Tables ({dialect.name}):
- departments(id, name)
- employees(id, name, email, title, department_id -> departments.id,
            manager_id -> employees.id (NULL for department heads), country,
            start_date 'YYYY-MM-DD')
- pto(employee_id -> employees.id, year, days_taken, days_planned)
Notes: GitLab has no fixed PTO allowance (flexible "take what you need" policy), so pto only
records days taken and planned. Names are unique. Current year is in pto.year."""


SCHEMA_DESCRIPTION = schema_description(SQLITE)
TABLES = ("departments", "employees", "pto")

DEPARTMENTS = ["Engineering", "Product", "Sales", "Marketing", "People", "Finance", "Security",
               "Support"]
FIRST = ["Aisha", "Ben", "Carlos", "Dana", "Elena", "Farid", "Grace", "Hiro", "Ines", "Jonas",
         "Kavya", "Liam", "Maya", "Noah", "Olga", "Priya", "Quinn", "Rahul", "Sofia", "Tomas",
         "Uma", "Victor", "Wen", "Ximena", "Yusuf", "Zara"]
LAST = ["Okafor", "Silva", "Novak", "Tanaka", "Muller", "Haddad", "Kim", "Ramos", "Patel",
        "Larsen", "Costa", "Ivanova", "Mensah", "Chen", "Duarte", "Rossi"]
COUNTRIES = ["United States", "India", "Netherlands", "Germany", "Brazil", "United Kingdom",
             "Japan", "Kenya", "Canada", "Australia"]
TITLES = {
    "Engineering": ["Backend Engineer", "Frontend Engineer", "Engineering Manager"],
    "Product": ["Product Manager", "Product Designer", "Director of Product"],
    "Sales": ["Account Executive", "Solutions Architect", "Sales Manager"],
    "Marketing": ["Content Marketer", "Marketing Manager", "Field Marketer"],
    "People": ["People Business Partner", "Recruiter", "People Operations Specialist"],
    "Finance": ["Accountant", "Financial Analyst", "Finance Manager"],
    "Security": ["Security Engineer", "Security Analyst", "Security Manager"],
    "Support": ["Support Engineer", "Support Manager", "Support Agent"],
}


def create_hr_db(path: Path, n_employees: int = 60, seed: int = 42, year: int = 2026) -> Path:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO departments VALUES (?, ?)", list(enumerate(DEPARTMENTS, 1)))

    names = rng.sample([f"{first} {last}" for first in FIRST for last in LAST], n_employees)
    heads: dict[int, int] = {}
    for emp_id, name in enumerate(names, 1):
        dept_id = (emp_id - 1) % len(DEPARTMENTS) + 1
        dept = DEPARTMENTS[dept_id - 1]
        is_head = dept_id not in heads
        title = f"Head of {dept}" if is_head else rng.choice(TITLES[dept])
        manager = None if is_head else heads[dept_id]
        heads.setdefault(dept_id, emp_id)
        start = date(2016, 1, 1) + timedelta(days=rng.randint(0, 365 * 10))
        email = name.lower().replace(" ", ".") + "@example.com"
        con.execute(
            "INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (emp_id, name, email, title, dept_id, manager, rng.choice(COUNTRIES),
             start.isoformat()),
        )
        for y in (year - 1, year):
            taken = round(rng.uniform(5, 30) * 2) / 2
            planned = round(rng.uniform(0, 10) * 2) / 2 if y == year else 0
            con.execute("INSERT INTO pto VALUES (?, ?, ?, ?)", (emp_id, y, taken, planned))
    con.commit()
    con.close()
    return path
