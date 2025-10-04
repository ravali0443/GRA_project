from __future__ import annotations

import os
import smtplib
import argparse
from typing import TypedDict, List, Dict, Any, Optional

from email.message import EmailMessage
from jinja2 import Template
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# LangGraph
from langgraph.graph import StateGraph, START, END

# Optional (if you later want LLM personalization)
try:
    from langchain_openai import ChatOpenAI
except Exception:
    ChatOpenAI = None  # optional


# ----------------------------
# CLI args & env
# ----------------------------
parser = argparse.ArgumentParser(description="Send merit GA onboarding emails.")
parser.add_argument("--resend", action="store_true",
                    help="Include students already notified (ignore notified_at).")
parser.add_argument("--limit", type=int, default=500,
                    help="Max number of candidates to process in one run.")
args = parser.parse_args()

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
SMTP_HOST    = os.getenv("SMTP_HOST")
SMTP_PORT    = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER    = os.getenv("SMTP_USER")
SMTP_PASS    = os.getenv("SMTP_PASS")
FROM_EMAIL   = os.getenv("FROM_EMAIL", SMTP_USER or "")
FROM_NAME    = os.getenv("FROM_NAME", "Program Office")
DRY_RUN      = os.getenv("DRY_RUN", "true").lower() == "true"

# env override for resend
RESEND_ENV = os.getenv("RESEND", "false").lower() == "true"
RESEND = args.resend or RESEND_ENV

engine = create_engine(DATABASE_URL, future=True)


# ----------------------------
# Email template (Jinja2)
# ----------------------------
SUBJECT_TMPL = Template("Your RCB Merit Graduate Assistantship — Next Steps")

HTML_TMPL = Template("""
<p>Hi {{ first_name or "there" }},</p>

<p>Congratulations and welcome to Georgia State University!</p>

<p>We show that your admissions deposit has been received and your financial support type is
<strong>RCB Merit Graduate Assistantship</strong>. To move forward, please complete the onboarding steps below:</p>

<ol>
  <li>Check your GSU email for any pending forms or agreements.</li>
  <li>Update your availability and skills in the GRA interest survey (if applicable).</li>
  <li>Watch for a follow-up from faculty or program staff about placement.</li>
</ol>

<p>If anything looks incorrect (program: {{ program or "N/A" }}, term: {{ term or "N/A" }}),
reply to this email and we’ll help.</p>

<p>— {{ from_name }}</p>
""".strip())


# ----------------------------
# Build query (RESEND-aware)
# ----------------------------
BASE_WHERE = """
  (
    COALESCE(deposit_amount, 0) >= 250
    OR deposit_received_date IS NOT NULL
  )
  AND assistantship_type ILIKE '%RCB Merit Graduate Assistantship%'
"""

WHERE_CLAUSE = BASE_WHERE if RESEND else BASE_WHERE + " AND notified_at IS NULL"

MERIT_QUERY = text(f"""
SELECT
  name,
  gsu_email,
  personal_email,
  program,
  concentration,
  term,
  deposit_amount,
  deposit_received_date,
  assistantship_type,
  notified_at
FROM admitted_students
WHERE {WHERE_CLAUSE}
ORDER BY gsu_email
""")

# ----------------------------
# DB helpers
# ----------------------------
def fetch_candidates(limit: int = 500) -> List[Dict[str, Any]]:
    with engine.begin() as conn:
        rows = conn.execute(MERIT_QUERY.execution_options(stream_results=False)).fetchmany(limit)
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r._mapping)
        personal = (d.get("personal_email") or "").strip().lower()
        gsu      = (d.get("gsu_email") or "").strip().lower()
        if not personal or not gsu:
            continue  # must have both
        d["send_to"] = personal   # always send to personal_email
        d["key"]     = gsu        # mark notified by gsu_email
        out.append(d)
    return out

def mark_notified(gs_emails: List[str]) -> None:
    if not gs_emails:
        return
    gs_emails = [e.strip().lower() for e in gs_emails if e]
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE admitted_students ADD COLUMN IF NOT EXISTS notified_at TIMESTAMPTZ;"))
        conn.execute(text("SET TIME ZONE 'UTC';"))
        conn.execute(
            text("UPDATE admitted_students SET notified_at = now() WHERE LOWER(gsu_email) = :email"),
            [{"email": e} for e in gs_emails]
        )


# ----------------------------
# Mail helper
# ----------------------------
def send_email_smtp(to_email: str, subject: str, html: str, from_email: str, from_name: str) -> Optional[str]:
    """Returns None on success, or an error string."""
    if DRY_RUN:
        print("\n[DRY_RUN] Would send:")
        print("To     :", to_email)
        print("Subj   :", subject)
        print("Body   :", html[:300], "...")
        return None

    try:
        msg = EmailMessage()
        msg["From"] = f"{from_name} <{from_email}>"
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.set_content("This message requires an HTML-capable email client.")
        msg.add_alternative(html, subtype="html")

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as s:
            s.ehlo()
            s.starttls()
            s.login(SMTP_USER, SMTP_PASS)
            s.send_message(msg)
        return None
    except Exception as e:
        return str(e)


# ----------------------------
# (Optional) LLM helper
# ----------------------------
def maybe_polish_with_llm(text_in: str) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or ChatOpenAI is None:
        return text_in
    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2, api_key=api_key)
        prompt = (
            "Rewrite the email body below in a warm, professional tone, keep it concise, keep any lists, "
            "and do not add new steps or links. Return HTML only.\n\n" + text_in
        )
        return llm.invoke(prompt).content
    except Exception:
        return text_in


# ----------------------------
# LangGraph state & nodes
# ----------------------------
class State(TypedDict, total=False):
    candidates: List[Dict[str, Any]]
    sent: List[str]      # list of gsu_email keys
    errors: List[str]

def node_fetch(state: State) -> State:
    cands = fetch_candidates(limit=args.limit)
    print(f"Found {len(cands)} candidate(s) to email. RESEND={RESEND}")
    return {"candidates": cands, "sent": [], "errors": []}

def node_send(state: State) -> State:
    sent: List[str] = state.get("sent", [])
    errors: List[str] = state.get("errors", [])
    for row in state.get("candidates", []):
        to_email = row["send_to"]       # personal email
        gsu_key  = row["key"]           # gsu email for marking
        name     = row.get("name") or ""

        if "," in name:
            tail = name.split(",", 1)[1].strip()
            first_name = (tail.split()[0] if tail else "").strip()
        else:
            first_name = (name.strip().split()[0] if name.strip() else "")

        subject = SUBJECT_TMPL.render()
        html    = HTML_TMPL.render(
            first_name=first_name or None,
            program=row.get("program"),
            term=row.get("term"),
            from_name=FROM_NAME,
        )
        html = maybe_polish_with_llm(html)

        err = send_email_smtp(to_email, subject, html, FROM_EMAIL, FROM_NAME)
        if err is None:
            print(f"✓ Sent to {to_email} (key={gsu_key})")
            sent.append(gsu_key)
        else:
            print(f"✗ Failed for {to_email}: {err}")
            errors.append(f"{to_email}: {err}")
    return {"sent": sent, "errors": errors}

def node_mark(state: State) -> State:
    sent = state.get("sent", [])
    # Only mark if we were NOT in resend mode; or keep marking to refresh timestamp.
    # Choose one policy. Here we always mark (harmless).
    mark_notified(sent)
    print(f"Marked {len(sent)} recipient(s) as notified.")
    return state


def route_after_fetch(state: State):
    return END if not state.get("candidates") else "send"


graph = StateGraph(State)
graph.add_node("fetch", node_fetch)
graph.add_node("send", node_send)
graph.add_node("mark", node_mark)

graph.add_edge(START, "fetch")
graph.add_conditional_edges("fetch", route_after_fetch, {END: END, "send": "send"})
graph.add_edge("send", "mark")
graph.add_edge("mark", END)

app = graph.compile()


if __name__ == "__main__":
    final_state = app.invoke({})
    print("\nDone. Summary:")
    print("Sent   :", len(final_state.get("sent", [])))
    print("Errors :", len(final_state.get("errors", [])))
