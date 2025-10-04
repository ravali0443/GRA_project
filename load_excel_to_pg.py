from pathlib import Path
import re
import pandas as pd
from sqlalchemy import create_engine, text

# ------------------------
# CONFIG
# ------------------------
EXCEL_PATH = Path(r"G:\GenAI\GRA_Project\Copy of Rachael's Updated list .xlsx")
SHEET_NAME = 0  
DATABASE_URL = "postgresql+psycopg2://app:app@localhost:5432/agentdb"

MAIN_TABLE = "admitted_students"
STAGING_TABLE = "admitted_students_staging"

# ------------------------
# 1) READ EXCEL
# ------------------------
print(f"Reading Excel: {EXCEL_PATH}")
df = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_NAME, engine="openpyxl")

# ------------------------
# 2) CLEAN COLUMN NAMES
# ------------------------
# snake_case, strip spaces/punctuation
df.columns = [
    re.sub(r"[^0-9a-zA-Z_]+", "", c.strip().lower().replace(" ", "_"))
    for c in df.columns
]

# ------------------------
# 3) FLEXIBLE COLUMN MAPPING
# ------------------------
# Your Excel may use slightly different headers; map them into the DB schema we want.
# Left side = "DB column", right side = "possible Excel column names (lowercased after cleaning)"
CANDIDATES = {
    "gsu_email": ["gsu_email", "banner_student_email", "student_email", "email"],
    "name": ["name", "student_name"],
    "program": ["program"],
    "concentration": ["concentration", "conc"],
    "term": ["term", "semester"],
    "citizenship": ["citizenship", "citizen_status"],
    "personal_email": ["personal_email"],
    "deposit_received_date": ["deposit_received_date", "payment__initialized_date", "deposit_date"],
    "assistantship_type": ["assistantship_type", "rcb_financial_support_type"],
    "decision_letter": ["decision_letter", "decision_1_letter"],
    # deposit_amount is derived from payment__most_recent_amount below
}

# Helper to pick the first present column for each DB field
def pick(series, options):
    for col in options:
        if col in series:
            return col
    return None

selected = {}
for db_col, options in CANDIDATES.items():
    col = pick(df.columns, options)
    if col:
        selected[db_col] = df[col]
    else:
        selected[db_col] = pd.Series([None] * len(df))

# Build normalized DataFrame
norm = pd.DataFrame(selected)

# ------------------------
# 4) PARSE DATES
# ------------------------
if "deposit_received_date" in norm.columns:
    norm["deposit_received_date"] = pd.to_datetime(
        norm["deposit_received_date"], errors="coerce"
    ).dt.date  # store as date (no time)

# ------------------------
# 5) MAP & CONVERT AMOUNT → deposit_amount (NUMERIC)
# ------------------------
# payment__most_recent_amount examples like "250.00 USD", "$250", etc.
# We normalize to float; Postgres column should be numeric(12,2).
if "payment__most_recent_amount" in df.columns:
    amt = (
        df["payment__most_recent_amount"]
        .astype(str)
        .str.replace(r"[^0-9.\-]", "", regex=True)  # keep only digits/.- (for negatives if any)
        .replace({"": None})
    )
    norm["deposit_amount"] = amt.astype(float)
else:
    # If Excel doesn't carry a separate amount column but has a legacy deposit_amount, try to use it
    if "deposit_amount" in df.columns:
        # attempt numeric conversion
        amt = (
            df["deposit_amount"]
            .astype(str)
            .str.replace(r"[^0-9.\-]", "", regex=True)
            .replace({"": None})
        )
        norm["deposit_amount"] = amt.astype(float)
    else:
        norm["deposit_amount"] = None

# ------------------------
# 6) BASIC CLEANUPS
# ------------------------
# Normalize emails, drop rows missing gsu_email (our unique key)
if "gsu_email" in norm.columns:
    norm["gsu_email"] = norm["gsu_email"].astype(str).str.strip().str.lower()
    before = len(norm)
    norm = norm[norm["gsu_email"].notna() & (norm["gsu_email"] != "")]
    print(f"Filtered out {before - len(norm)} row(s) with empty gsu_email.")
else:
    raise RuntimeError("No gsu_email column could be derived from Excel headers.")

# Fill NaNs with None for SQL
norm = norm.where(pd.notnull(norm), None)

print(f"Rows prepared from Excel: {len(norm)}")

# ------------------------
# 7) WRITE TO STAGING & UPSERT
# ------------------------
engine = create_engine(DATABASE_URL, future=True)

DDL_UNIQUE_EMAIL = f"""
DO $$
BEGIN
  IF NOT EXISTS (
     SELECT 1 FROM pg_indexes
     WHERE schemaname = 'public'
       AND indexname = '{MAIN_TABLE}_gsu_email_udx'
  ) THEN
     EXECUTE 'CREATE UNIQUE INDEX {MAIN_TABLE}_gsu_email_udx ON public.{MAIN_TABLE}(gsu_email)';
  END IF;
END$$;
"""

with engine.begin() as conn:
    # Ensure main table has a unique index on gsu_email (won't error if already exists)
    conn.execute(text(DDL_UNIQUE_EMAIL))
    print("Ensured unique index on admitted_students(gsu_email).")

    # Rebuild staging
    conn.execute(text(f"DROP TABLE IF EXISTS {STAGING_TABLE};"))
    conn.execute(
        text(
            f"""
        CREATE TEMP TABLE {STAGING_TABLE} (
          gsu_email              TEXT PRIMARY KEY,
          name                   TEXT,
          program                TEXT,
          concentration          TEXT,
          term                   TEXT,
          citizenship            TEXT,
          personal_email         TEXT,
          deposit_received_date  DATE,
          deposit_amount         NUMERIC(12,2),
          assistantship_type     TEXT,
          decision_letter        TEXT
        ) ON COMMIT DROP;
        """
        )
    )
    print("Created temp staging table.")

    # Load to staging (fast path)
    norm.to_sql(
        STAGING_TABLE,
        con=conn,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=1000,
    )
    count_stage = conn.execute(text(f"SELECT COUNT(*) FROM {STAGING_TABLE};")).scalar()
    print(f"Loaded {count_stage} row(s) into staging.")

    # Upsert to main
    upsert_sql = f"""
    INSERT INTO {MAIN_TABLE} (
      gsu_email, name, program, concentration, term, citizenship,
      personal_email, deposit_received_date, deposit_amount,
      assistantship_type, decision_letter, created_at
    )
    SELECT
      s.gsu_email, s.name, s.program, s.concentration, s.term, s.citizenship,
      s.personal_email, s.deposit_received_date, s.deposit_amount,
      s.assistantship_type, s.decision_letter, now()
    FROM {STAGING_TABLE} s
    ON CONFLICT (gsu_email) DO UPDATE SET
      name                  = EXCLUDED.name,
      program               = EXCLUDED.program,
      concentration         = EXCLUDED.concentration,
      term                  = EXCLUDED.term,
      citizenship           = EXCLUDED.citizenship,
      personal_email        = EXCLUDED.personal_email,
      deposit_received_date = EXCLUDED.deposit_received_date,
      deposit_amount        = EXCLUDED.deposit_amount,
      assistantship_type    = EXCLUDED.assistantship_type,
      decision_letter       = EXCLUDED.decision_letter;
    """
    conn.execute(text(upsert_sql))

    total_main = conn.execute(text(f"SELECT COUNT(*) FROM {MAIN_TABLE};")).scalar()

print("Upsert complete ✅")
print(f"Total rows now in {MAIN_TABLE}: {total_main}")
