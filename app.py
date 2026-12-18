"""
AI Construction Site Reporting Assistant  -  hackathon prototype (PRD Rev.01)

Voice (Urdu, Sindhi, Punjabi, Pashto, English ...) + site photos -> validated Daily Progress Report (DPR)

AI workflow (each step has a defined input, output and check):
  1. Capture      : project details, voice (record/upload) or typed text, site photos
  2. Transcribe   : Groq-hosted Whisper  -> transcript (user can correct it)
  3. Extract      : Groq-hosted LLM      -> structured JSON (never invents facts)
  4. Validate     : deterministic Python rules -> missing / ambiguous / conflicting flags
  5. Clarify      : bounded loop - targeted questions, user answers update the report
  6. Review       : user edits tables, assigns photos, approves
  7. Export       : PDF (+ JSON)

Run locally:  streamlit run app.py
Secrets:      GROQ_API_KEY in .streamlit/secrets.toml (local) or the Streamlit Cloud "Secrets" box.
"""
import hashlib
import io
import json
import os
import re
import uuid
from datetime import date, datetime
from xml.sax.saxutils import escape

import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Page setup (responsive: single column on phones, side-by-side on laptops)
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Construction Site Reporting Assistant",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1200px;}
      /* correct display of right-to-left scripts (Urdu, Sindhi, Pashto, Shahmukhi) */
      textarea, input[type="text"] {unicode-bidi: plaintext; text-align: start;}
      .stButton > button, .stDownloadButton > button {min-height: 2.75rem;}   /* touch friendly */
      .badge {display:inline-block; padding:.25rem .7rem; border-radius:1rem; font-weight:600; font-size:.85rem;}
      .b-draft {background:#e8eef0; color:#33434a;}
      .b-need  {background:#fff1d6; color:#8a5a00;}
      .b-rev   {background:#dcefe9; color:#11513f;}
      .b-appr  {background:#11513f; color:#ffffff;}
      @media (max-width: 640px) {
        .block-container {padding-left: .8rem; padding-right: .8rem;}
        h1 {font-size: 1.5rem !important;}
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
LANGS = {
    "Auto-detect": None,
    "Urdu – اردو": "ur",
    "English": "en",
    "Sindhi – سنڌي": "sd",
    "Punjabi – پنجابی": "pa",
    "Pashto – پښتو": "ps",
    "Other regional (Saraiki, Balochi, Hindko, Brahui…) – best effort": None,
}

COLS = {
    "activities": ["description", "location", "quantity", "unit", "status", "remarks", "source_quote"],
    "manpower": ["trade", "count", "hours", "source_quote"],
    "equipment": ["type", "count", "hours_status", "source_quote"],
    "materials": ["material", "quantity", "unit", "source_quote"],
    "delays": ["affected_activity", "duration", "reason", "action_taken", "source_quote"],
    "issues": ["category", "description", "location", "action", "responsible", "source_quote"],
    "next_day_plan": ["activity", "notes", "source_quote"],
}
TITLES = {
    "activities": "Work progress",
    "manpower": "Manpower",
    "equipment": "Equipment",
    "materials": "Materials",
    "delays": "Delays / blockers",
    "issues": "Quality / safety / other issues",
    "next_day_plan": "Next-day plan",
}

DEMO_TRANSCRIPT = "آج site پر 12 مزدور کام کر رہے تھے، 30 cubic meter concrete pour کیا، لیکن بجلی کی خرابی کی وجہ سے دو گھنٹے کام بند رہا۔"
DEMO_EXTRACTION = {
    "language": "ur",
    "weather": "",
    "activities": [{"description": "Concrete pouring", "location": "", "quantity": "30", "unit": "m3",
                    "status": "", "remarks": "", "source_quote": "30 cubic meter concrete pour کیا"}],
    "manpower": [{"trade": "", "count": "12", "hours": "", "source_quote": "12 مزدور کام کر رہے تھے"}],
    "equipment": [], "materials": [],
    "delays": [{"affected_activity": "", "duration": "2 hours", "reason": "Electricity failure",
                "action_taken": "", "source_quote": "بجلی کی خرابی کی وجہ سے دو گھنٹے کام بند رہا"}],
    "issues": [], "next_day_plan": [],
}

SYSTEM_PROMPT = """You are an extraction engine for construction Daily Progress Reports (DPR).
The input is a transcript of a site engineer's voice update. It may be in Urdu, Sindhi, Punjabi, Pashto,
English, another Pakistani language, or a mix (often with English technical terms and numbers).

STRICT RULES
1. Extract ONLY facts explicitly stated in the transcript. NEVER invent or infer quantities, units,
   locations, trades, causes, dates, percentages or durations. If something is not stated, use "".
2. Keep quantity and unit as separate fields. Preserve the reported unit (use m3 for cubic meter(s)).
   Write numbers as digits (convert spoken numbers such as "do ghante" -> "2 hours" only when clearly stated).
3. Write all field values in English, except "source_quote" which must be the exact words from the
   transcript (original language and script) that support the item.
4. A delay is a reported interruption. Do not calculate schedule or critical-path impact.
5. Do not interpret safety, structural adequacy or quality beyond what is stated.
6. Return ONLY one JSON object with exactly these keys:
{
 "language": "ISO code of the main spoken language (ur, sd, pa, ps, en, skr, bal, hno, brh) or mixed or unknown",
 "weather": "",
 "activities":  [{"description":"","location":"","quantity":"","unit":"","status":"","remarks":"","source_quote":""}],
 "manpower":    [{"trade":"","count":"","hours":"","source_quote":""}],
 "equipment":   [{"type":"","count":"","hours_status":"","source_quote":""}],
 "materials":   [{"material":"","quantity":"","unit":"","source_quote":""}],
 "delays":      [{"affected_activity":"","duration":"","reason":"","action_taken":"","source_quote":""}],
 "issues":      [{"category":"","description":"","location":"","action":"","responsible":"","source_quote":""}],
 "next_day_plan":[{"activity":"","notes":"","source_quote":""}]
}
Use empty arrays when nothing is reported."""

VOCAB_HINT = "Construction site update: concrete pour, cubic meter, shuttering, rebar, excavation, plaster, workers, mixer, generator."

# ----------------------------------------------------------------------------
# Secrets / client
# ----------------------------------------------------------------------------
def get_secret(name, default=""):
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name, default)


def get_client():
    key = get_secret("GROQ_API_KEY")
    if not key:
        return None
    try:
        from groq import Groq
    except ImportError:
        notify("error", "The 'groq' package is not installed. Check that requirements.txt is in the repo root, then reboot the app.")
        return None
    return Groq(api_key=key)


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
ss = st.session_state
DEFAULTS = {
    "transcript": "", "lang_detected": "", "data": None, "orig": None, "notice": None,
    "approved": False, "approved_by": "", "approved_at": "", "demo": False,
    "photo_assign": {}, "photo_caption": {}, "pdf_bytes": None,
    "report_id": uuid.uuid4().hex[:6].upper(), "weather_ai": "", "base": None, "ver": 0,
}
for k, v in DEFAULTS.items():
    ss.setdefault(k, v)


def notify(kind, text):
    ss.notice = (kind, text)


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
def to_str(v):
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def normalise(raw):
    """Turn the LLM JSON into one DataFrame per table with fixed columns (all strings)."""
    dfs = {}
    for name, cols in COLS.items():
        rows = raw.get(name) or []
        clean = []
        for r in rows if isinstance(rows, list) else []:
            if isinstance(r, dict):
                clean.append({c: to_str(r.get(c, "")) for c in cols})
        dfs[name] = pd.DataFrame(clean, columns=cols).astype(str) if clean else pd.DataFrame(columns=cols)
    return dfs


def row_key(row, cols):
    return tuple(to_str(row[c]) for c in cols if c != "source_quote")


def provenance(name, now_df, orig_df):
    cols = COLS[name]
    orig = {row_key(r, cols) for _, r in orig_df.iterrows()} if orig_df is not None else set()
    return ["Source-reported" if row_key(r, cols) in orig else "User-edited/added" for _, r in now_df.iterrows()]


ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def numbers_in(text):
    return set(re.findall(r"\d+(?:\.\d+)?", to_str(text).translate(ARABIC_DIGITS)))


def is_number(s):
    try:
        float(to_str(s).translate(ARABIC_DIGITS).replace(",", ""))
        return True
    except ValueError:
        return False


# ----------------------------------------------------------------------------
# Validation (deterministic - not left to the LLM)
# ----------------------------------------------------------------------------
def validate(proj, dfs, transcript, orig):
    flags = []

    def add(sev, table, row, col, msg, question=None):
        flags.append({"sev": sev, "table": table, "row": row, "col": col, "msg": msg, "question": question})

    if not proj["name"].strip():
        add("high", None, None, None, "Project name is missing.")
    if not proj["prepared_by"].strip():
        add("medium", None, None, None, "'Prepared by' is missing.")
    if all(len(dfs[t]) == 0 for t in ("activities", "manpower", "equipment", "materials", "delays", "issues")):
        add("high", None, None, None, "Nothing was extracted. Check the transcript or type the facts into the tables.")

    t_nums = numbers_in(transcript)

    def check_source_numbers(name, df, cols):
        orig_keys = {row_key(r, COLS[name]) for _, r in orig[name].iterrows()} if orig else set()
        for i, r in df.iterrows():
            if row_key(r, COLS[name]) not in orig_keys:
                continue  # user-edited rows are the user's responsibility
            for c in cols:
                missing = numbers_in(r[c]) - t_nums
                if missing:
                    add("low", name, i, c,
                        f"{TITLES[name]} row {i+1}: value '{r[c]}' is not written as digits in the transcript "
                        f"(it may be spoken as a word) - please verify.")

    a = dfs["activities"]
    for i, r in a.iterrows():
        d = r["description"] or f"activity {i+1}"
        if not r["location"].strip():
            add("medium", "activities", i, "location", f"'{d}': work location not stated.",
                f"Which location or structural element does '{d}' relate to?")
        if not r["quantity"].strip():
            add("medium", "activities", i, "quantity", f"'{d}': quantity not stated.",
                f"What quantity of '{d}' was completed today?")
        elif not is_number(r["quantity"]):
            add("medium", "activities", i, "quantity", f"'{d}': quantity '{r['quantity']}' is not a number.",
                f"Please give the quantity of '{d}' as a number.")
        if r["quantity"].strip() and not r["unit"].strip():
            add("medium", "activities", i, "unit", f"'{d}': unit missing for quantity {r['quantity']}.",
                f"What is the unit for {r['quantity']} of '{d}'?")
    check_source_numbers("activities", a, ["quantity"])

    m = dfs["manpower"]
    for i, r in m.iterrows():
        t = r["trade"] or f"row {i+1}"
        if not r["count"].strip() or not is_number(r["count"]):
            add("medium", "manpower", i, "count", f"Manpower '{t}': head-count missing or not a number.",
                f"How many workers for '{t}'?")
        if not r["trade"].strip():
            add("low", "manpower", i, "trade", f"Manpower row {i+1}: trade/category not stated.",
                f"Does the {r['count'] or ''} workers figure cover total site manpower or one trade? Please name the trade or write 'Total site'.")
    check_source_numbers("manpower", m, ["count"])
    seen = {}
    for i, r in m.iterrows():
        k = r["trade"].strip().lower()
        if k in seen and seen[k][1] != r["count"].strip():
            add("medium", "manpower", i, "count",
                f"Conflict: manpower '{r['trade'] or 'unspecified'}' reported as {seen[k][1]} and {r['count']}.",
                "Two different head-counts were reported. Which one is correct?")
        seen.setdefault(k, (i, r["count"].strip()))

    seen = {}
    for i, r in a.iterrows():
        k = (r["description"].strip().lower(), r["unit"].strip().lower())
        if k[0] and k in seen and seen[k][1] != r["quantity"].strip():
            add("medium", "activities", i, "quantity",
                f"Conflict: '{r['description']}' reported with quantities {seen[k][1]} and {r['quantity']}.",
                "Two different quantities were reported for the same activity. Which one is correct?")
        seen.setdefault(k, (i, r["quantity"].strip()))

    for i, r in dfs["delays"].iterrows():
        if not r["duration"].strip():
            add("medium", "delays", i, "duration", f"Delay {i+1}: duration not stated.", "How long did this delay last?")
        if not r["reason"].strip():
            add("medium", "delays", i, "reason", f"Delay {i+1}: reason not stated.", "What was the stated reason for this delay?")
        if not r["affected_activity"].strip():
            add("medium", "delays", i, "affected_activity",
                f"Delay {i+1}: affected activity not stated.",
                f"Which activity was affected by the delay ({r['reason'] or 'reason not stated'}, {r['duration'] or 'duration not stated'})? Was work fully stopped or partly affected?")
    for name in ("equipment", "materials"):
        check_source_numbers(name, dfs[name], ["count"] if name == "equipment" else ["quantity"])
    return flags


def report_status(flags):
    if ss.data is None:
        return "Draft"
    if ss.approved:
        return "Approved"
    if any(f["sev"] in ("high", "medium") for f in flags):
        return "Needs clarification"
    return "Reviewed"


def badge(status):
    cls = {"Draft": "b-draft", "Needs clarification": "b-need", "Reviewed": "b-rev", "Approved": "b-appr"}[status]
    return f'<span class="badge {cls}">{status}</span>'


# ----------------------------------------------------------------------------
# AI steps (callbacks run before widgets are drawn, so they may set widget state)
# ----------------------------------------------------------------------------
def pick_audio():
    for key in ("rec_audio", "up_audio"):
        f = ss.get(key)
        if f is not None:
            name = getattr(f, "name", None) or "recording.wav"
            return name, f.getvalue()
    return None, None


def cb_transcribe():
    client = get_client()
    if client is None:
        return None if ss.notice else notify("error", "No Groq API key found. Add GROQ_API_KEY to Streamlit secrets, or type the transcript manually.")
    name, data = pick_audio()
    if not data:
        return notify("error", "Record or upload an audio file first (tab 2).")
    if len(data) > 25 * 1024 * 1024:
        return notify("error", "Audio is larger than 25 MB (Groq free-tier limit). Please upload a shorter recording.")
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in {"flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "wav", "webm"}:
        return notify("error", f"Unsupported audio format '.{ext}'. Use mp3, m4a, wav, webm, ogg or flac.")
    kwargs = dict(file=(name, data), model=ss.get("stt_model", "whisper-large-v3"),
                  response_format="verbose_json", temperature=0.0)
    code = LANGS.get(ss.get("lang_choice", "Auto-detect"))
    if code:
        kwargs["language"] = code
    if ss.get("use_vocab", True) and code in (None, "en"):
        kwargs["prompt"] = VOCAB_HINT
    try:
        resp = client.audio.transcriptions.create(**kwargs)
        text = getattr(resp, "text", None) or (resp.get("text") if isinstance(resp, dict) else "")
        lang = getattr(resp, "language", None) or (resp.get("language") if isinstance(resp, dict) else "")
        ss.transcript = (text or "").strip()
        ss.lang_detected = lang or (code or "")
        ss.data = None
        notify("success", "Transcription finished. Please read it and correct any mistakes before extracting.")
    except Exception as e:  # network, quota (429), bad file ...
        notify("error", f"Transcription failed: {e}. You can retry, upload another file, or type the transcript.")


def cb_extract():
    client = get_client()
    if client is None:
        return None if ss.notice else notify("error", "No Groq API key found. Add GROQ_API_KEY to secrets, or use the prepared demo sample.")
    text = ss.transcript.strip()
    if not text:
        return notify("error", "The transcript is empty. Transcribe audio or type the update first.")
    user_msg = (f"Report date: {ss.get('report_date')}\nProject: {ss.get('proj_name', '')}\n\nTRANSCRIPT:\n{text}")
    try:
        resp = client.chat.completions.create(
            model=ss.get("llm_model", "openai/gpt-oss-120b"),
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            response_format={"type": "json_object"}, temperature=0.0,
        )
        content = (resp.choices[0].message.content or "").strip()
        if not content.startswith("{"):          # tolerate code fences / stray text around the JSON
            m = re.search(r"\{.*\}", content, re.S)
            content = m.group(0) if m else content
        raw = json.loads(content)
    except json.JSONDecodeError:
        return notify("error", "The AI returned text that is not valid JSON. Please press Extract again.")
    except Exception as e:
        return notify("error", f"Extraction failed: {e}. Check the model name in the sidebar and your Groq quota, then retry.")
    load_extraction(raw)
    notify("success", "Fields extracted. Review the flags in tab 4 and answer the clarification questions.")


def load_extraction(raw, demo=False):
    dfs = normalise(raw)
    ss.data = {k: v.copy() for k, v in dfs.items()}
    ss.base = {k: v.copy() for k, v in dfs.items()}
    ss.ver += 1
    ss.orig = {k: v.copy() for k, v in dfs.items()}
    ss.weather_ai = to_str(raw.get("weather"))
    if not ss.lang_detected:
        ss.lang_detected = to_str(raw.get("language"))
    ss.approved, ss.approved_at, ss.pdf_bytes, ss.demo = False, "", None, demo


def cb_demo():
    ss.transcript = DEMO_TRANSCRIPT
    ss.lang_detected = "ur (prepared sample)"
    load_extraction(DEMO_EXTRACTION, demo=True)
    notify("info", "Prepared demo sample loaded (not a live AI result). Go to tab 4 - Review.")


def cb_apply_answers():
    changed = 0
    for key in [k for k in ss.keys() if k.startswith("clar|")]:
        ans = to_str(ss[key])
        if ans:
            _, table, row, col = key.split("|")
            df = ss.data[table]
            if int(row) < len(df):
                df.at[int(row), col] = ans
                changed += 1
        ss[key] = ""
    ss.base = {k: v.copy() for k, v in ss.data.items()}
    ss.ver += 1
    ss.pdf_bytes = None
    notify("success", f"{changed} answer(s) applied. The checks were run again.")


def cb_reset():
    for k in list(ss.keys()):
        del ss[k]


# ----------------------------------------------------------------------------
# PDF export
# ----------------------------------------------------------------------------
def find_font():
    import glob
    here = os.path.dirname(os.path.abspath(__file__))
    extra = glob.glob(os.path.join(here, "fonts", "*.ttf")) + glob.glob("/usr/share/fonts/**/NotoNaskhArabic-Regular.ttf", recursive=True)
    for p in extra + ["/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return p
    return None


ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")


def build_pdf(proj, dfs, orig, photos, status, flags):
    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    font, bold = "Helvetica", "Helvetica-Bold"
    fp = find_font()
    unicode_ok = False
    if fp:
        try:
            pdfmetrics.registerFont(TTFont("AppFont", fp))
            font = bold = "AppFont"
            unicode_ok = True
        except Exception:
            pass
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        shaping = True
    except Exception:
        shaping = False

    def fix(text):
        t = to_str(text)
        if ARABIC_RE.search(t):
            if unicode_ok and shaping:
                return get_display(arabic_reshaper.reshape(t))
            if not unicode_ok:
                return t.encode("latin-1", "replace").decode("latin-1")
        elif not unicode_ok:
            return t.encode("latin-1", "replace").decode("latin-1")
        return t

    ss_ = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss_["BodyText"], fontName=font, fontSize=8.5, leading=11)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=9.5)
    h = ParagraphStyle("h", parent=ss_["Heading2"], fontName=bold, fontSize=11, textColor=colors.HexColor("#11513F"),
                       spaceBefore=10, spaceAfter=4)
    title = ParagraphStyle("t", parent=ss_["Title"], fontName=bold, fontSize=16, textColor=colors.HexColor("#11513F"))

    def P(t, st_=body):
        return Paragraph(escape(fix(t)).replace("\n", "<br/>"), st_)

    grid = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123B35")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9FB5AE")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F7F6")]),
    ])

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.6 * cm, title="Daily Progress Report")
    story = [P("DAILY PROGRESS REPORT", title)]
    banner = "APPROVED" if status == "Approved" else "DRAFT - NOT APPROVED (" + status + ")"
    if ss.get("demo"):
        banner += " - PREPARED DEMO SAMPLE"
    story.append(P(banner, ParagraphStyle("bn", parent=body, fontName=bold, textColor=colors.HexColor("#8A5A00") if status != "Approved" else colors.HexColor("#11513F"))))
    story.append(Spacer(1, 6))
    head = [["Project", proj["name"] or "Not reported", "Report no.", proj["report_no"]],
            ["Site / location", proj["site"] or "Not reported", "Report date", proj["date"]],
            ["Prepared by", proj["prepared_by"] or "Not reported", "Status", status],
            ["Weather", proj["weather"] or "Not reported", "Input language", ss.lang_detected or "Not reported"]]
    ht = Table([[P(c, small if j % 2 == 0 else body) for j, c in enumerate(r)] for r in head],
               colWidths=[2.6 * cm, 6.2 * cm, 2.6 * cm, 6.4 * cm])
    ht.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9FB5AE")),
                            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF4F0")),
                            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#EAF4F0"))]))
    story.append(ht)

    for name in COLS:
        df = dfs[name]
        story.append(P(TITLES[name], h))
        if df.empty:
            story.append(P("Not reported", body))
            continue
        cols = [c for c in COLS[name] if c != "source_quote"]
        prov = provenance(name, df, orig[name] if orig else None)
        rows = [["#"] + [c.replace("_", " ").title() for c in cols] + ["Source"]]
        for i, (_, r) in enumerate(df.iterrows()):
            rows.append([str(i + 1)] + [r[c] or "-" for c in cols] + [prov[i]])
        n = len(rows[0])
        total = 17.8
        cw = [x * cm for x in ([0.8] + [(total - 0.8 - 2.4) / (n - 2)] * (n - 2) + [2.4])]
        t = Table([[P(c, small if ri == 0 else body) if ri else Paragraph(f"<font color='white'><b>{escape(c)}</b></font>", small)
                    for c in r] for ri, r in enumerate(rows)], colWidths=cw, repeatRows=1)
        t.setStyle(grid)
        story.append(t)
        quotes = [(i + 1, q) for i, q in enumerate(df["source_quote"].tolist()) if to_str(q)] if "source_quote" in df else []
        if quotes:
            story.append(P("Source quotes: " + "  |  ".join(f"[{i}] {q}" for i, q in quotes), small))

    open_flags = [f for f in flags if f["sev"] in ("high", "medium")]
    story.append(P("Open items requiring confirmation", h))
    story.append(P("\n".join("- " + f["msg"] for f in open_flags) if open_flags else "None", body))

    story.append(P("Photographic record", h))
    if not photos:
        story.append(P("No photographs attached.", body))
    for p in photos:
        try:
            im = PILImage.open(io.BytesIO(p["bytes"])).convert("RGB")
            im.thumbnail((1000, 1000))
            b = io.BytesIO()
            im.save(b, "JPEG", quality=80)
            b.seek(0)
            wpx, hpx = im.size
            maxw, maxh = 8 * cm, 6 * cm
            sc = min(maxw / wpx, maxh / hpx)
            img = Image(b, width=wpx * sc, height=hpx * sc)
            a = p["assign"]
            cap = f"{p['name']} - " + (f"Activity: {a}" if a != "Unassigned" else "Unassigned") + (f" - {p['caption']}" if p["caption"] else "")
            story.append(Table([[img, P(cap, body)]], colWidths=[8.3 * cm, 9.5 * cm],
                               style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")])))
            story.append(Spacer(1, 4))
        except Exception:
            story.append(P(f"{p['name']}: image could not be read.", body))

    story.append(P("Review / sign-off", h))
    sign = [["Prepared by", proj["prepared_by"] or "-", "Reviewed / approved by", ss.approved_by or "-"],
            ["Approval status", status, "Timestamp", ss.approved_at or "-"]]
    story.append(Table([[P(c, body) for c in r] for r in sign], colWidths=[3 * cm, 5.8 * cm, 4 * cm, 5 * cm],
                       style=TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9FB5AE"))])))
    story.append(Spacer(1, 6))
    story.append(P("Prototype record generated with AI assistance (speech-to-text and extraction). Values marked "
                   "'Source-reported' come from the voice/text update; 'User-edited/added' were changed by the user. "
                   "Approval here is a workflow marker, not a legal signature.", small))

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont(font, 7)
        canvas.drawString(1.6 * cm, 0.9 * cm, f"AI Construction Site Reporting Assistant | {proj['report_no']} | {status}")
        canvas.drawRightString(A4[0] - 1.6 * cm, 0.9 * cm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    st.caption("Groq API key: " + ("✅ found" if get_secret("GROQ_API_KEY") else "❌ not found (add GROQ_API_KEY to secrets)"))
    st.text_input("Speech-to-text model", value=get_secret("GROQ_STT_MODEL", "whisper-large-v3"), key="stt_model",
                  help="whisper-large-v3 = best accuracy; whisper-large-v3-turbo = faster")
    st.text_input("LLM model (extraction)", value=get_secret("GROQ_LLM_MODEL", "openai/gpt-oss-120b"), key="llm_model",
                  help="Any chat model currently listed in the Groq console that supports JSON output")
    st.checkbox("Add construction vocabulary hint to speech recognition (English / auto only)", value=True, key="use_vocab")
    st.divider()
    st.caption("Audio and text are sent to Groq's API for transcription and extraction. Use sample or consented data only.")
    st.button("Reset everything", on_click=cb_reset)

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🏗️ AI Construction Site Reporting Assistant")
st.caption("Speak your site update in your language, add photos, review, approve and download a Daily Progress Report. "
           "AI prepares the draft - the engineer stays accountable.")

# derive current state used by several tabs
proj = {
    "name": ss.get("proj_name", ""), "site": ss.get("proj_site", ""), "prepared_by": ss.get("proj_by", ""),
    "date": str(ss.get("report_date", date.today())), "weather": ss.get("proj_weather", "") or ss.get("weather_ai", ""),
    "report_no": f"DPR-{str(ss.get('report_date', date.today())).replace('-', '')}-{ss.report_id}",
}
flags = validate(proj, ss.data, ss.transcript, ss.orig) if ss.data is not None else []
status = report_status(flags)

top = st.columns([3, 2])
top[0].markdown(f"**Report status:** {badge(status)}", unsafe_allow_html=True)
if ss.notice:
    kind, text = ss.notice
    {"error": st.error, "success": st.success, "info": st.info}[kind](text)
    ss.notice = None

tabs = st.tabs(["1 · Project", "2 · Capture", "3 · Process", "4 · Review", "5 · Export"])

# ---- 1 Project ---------------------------------------------------------------
with tabs[0]:
    c1, c2 = st.columns(2)
    c1.text_input("Project name *", key="proj_name", placeholder="e.g. Sample Building Project")
    c2.text_input("Site / location", key="proj_site")
    c3, c4 = st.columns(2)
    c3.date_input("Report date", value=date.today(), key="report_date")
    c4.text_input("Prepared by (site engineer) *", key="proj_by")
    st.text_input("Weather (optional - leave blank if not reported)", key="proj_weather")
    st.caption("Next: open tab **2 · Capture**.")

# ---- 2 Capture ---------------------------------------------------------------
with tabs[1]:
    st.selectbox("Spoken language", list(LANGS.keys()), key="lang_choice",
                 help="Pick the language if you know it. Use Auto-detect for mixed speech.")
    st.caption("Tier-1 tested languages: Urdu, English, Sindhi, Punjabi, Pashto. For Saraiki, Balochi, Hindko, Brahui etc. "
               "choose the closest language (e.g. Urdu or Punjabi) and correct the transcript, or type it in tab 3.")
    a1, a2 = st.columns(2)
    with a1:
        if hasattr(st, "audio_input"):
            st.audio_input("🎙️ Record voice update", key="rec_audio")
        else:
            st.info("Voice recording needs a newer Streamlit. Use the upload box instead.")
    with a2:
        st.file_uploader("…or upload an audio file", type=["mp3", "m4a", "wav", "webm", "ogg", "flac", "mp4", "mpeg", "mpga"],
                         key="up_audio")
    st.file_uploader("📷 Site photographs (camera or gallery on mobile)", type=["jpg", "jpeg", "png", "webp"],
                     accept_multiple_files=True, key="photos")
    if ss.get("photos"):
        st.caption(f"{len(ss.photos)} photo(s) attached. You can assign them to activities in tab 4.")

# ---- 3 Process ---------------------------------------------------------------
with tabs[2]:
    st.markdown("**Step A – Transcribe** (or type / paste the update)")
    b1, b2, b3 = st.columns(3)
    b1.button("① Transcribe audio", on_click=cb_transcribe, width="stretch", type="primary")
    b2.button("② Extract fields", on_click=cb_extract, width="stretch", type="primary")
    b3.button("Load demo sample (no API)", on_click=cb_demo, width="stretch")
    st.text_area("Transcript (editable – correct any mistakes before extraction)", key="transcript", height=200)
    if ss.lang_detected:
        st.caption(f"Language: {ss.lang_detected}")
    st.caption("The original wording is kept as evidence. The AI is told never to invent quantities, locations, causes or dates.")
    if ss.data is not None:
        st.success("Fields are ready - open tab **4 · Review**.")

# ---- 4 Review ----------------------------------------------------------------
with tabs[3]:
    if ss.data is None:
        st.info("Nothing to review yet. Transcribe and extract in tab 3, or load the demo sample.")
    else:
        if ss.demo:
            st.warning("This is a prepared demo sample, not a live AI result.")
        # --- clarification loop
        ask = [f for f in flags if f["question"] and f["table"] and f["sev"] in ("high", "medium")]
        st.subheader(f"Needs clarification ({len(ask)})" if ask else "Checks")
        if ask:
            st.caption("Answer what you know. Leave blank anything you cannot confirm - it will stay flagged.")
            with st.form("clarify"):
                for f in ask:
                    st.text_input(f["question"], key=f"clar|{f['table']}|{f['row']}|{f['col']}")
                st.form_submit_button("Apply answers and re-check", on_click=cb_apply_answers)
        others = [f for f in flags if f not in ask]
        for f in others:
            icon = {"high": "🔴", "medium": "🟠", "low": "🟡"}[f["sev"]]
            st.markdown(f"{icon} {f['msg']}")
        if not flags:
            st.success("No open flags.")

        # --- editable tables
        st.subheader("Report content (editable)")
        for name in COLS:
            with st.expander(TITLES[name], expanded=name in ("activities", "manpower", "delays")):
                cfg = {"source_quote": st.column_config.TextColumn("source_quote", disabled=True,
                                                                  help="Exact words from the transcript")}
                edited = st.data_editor(ss.base[name], num_rows="dynamic", width="stretch",
                                        key=f"ed_{name}_{ss.ver}", column_config=cfg)
                new = edited.reset_index(drop=True).fillna("").astype(str)
                if not new.equals(ss.data[name].reset_index(drop=True)):
                    ss.data[name] = new
                    ss.pdf_bytes = None
                    st.rerun()

        # --- photos
        if ss.get("photos"):
            st.subheader("Photographic record")
            acts = ["Unassigned"] + [f"{i+1}. {d or 'activity'}" for i, d in enumerate(ss.data["activities"]["description"])]
            cols = st.columns(3)
            for i, up in enumerate(ss.photos):
                with cols[i % 3]:
                    st.image(up.getvalue(), width="stretch")
                    cur = ss.photo_assign.get(up.name, "Unassigned")
                    ss.photo_assign[up.name] = st.selectbox("Activity", acts, index=acts.index(cur) if cur in acts else 0,
                                                            key=f"pa_{i}_{up.name}")
                    ss.photo_caption[up.name] = st.text_input("Caption (optional)", value=ss.photo_caption.get(up.name, ""),
                                                              key=f"pc_{i}_{up.name}")
            st.caption("Photos are never linked automatically - only the activity you choose is recorded.")

        # --- approval
        st.subheader("Approval")
        blocking = [f for f in flags if f["sev"] == "high"]
        if blocking:
            st.error("Resolve the red items before approval.")
        reviewer = st.text_input("Reviewed / approved by", key="rev_name")
        ok = st.checkbox("I have checked this report against the site facts and approve it.", key="appr_chk")
        if st.button("Approve report", disabled=bool(blocking) or not ok or not reviewer.strip()):
            ss.approved, ss.approved_by = True, reviewer.strip()
            ss.approved_at = datetime.now().strftime("%Y-%m-%d %H:%M")
            ss.pdf_bytes = None
            st.rerun()
        if ss.approved and st.button("Re-open as draft"):
            ss.approved = False
            ss.pdf_bytes = None
            st.rerun()

# ---- 5 Export ----------------------------------------------------------------
with tabs[4]:
    if ss.data is None:
        st.info("Complete the review first.")
    else:
        st.markdown(f"Status: {badge(status)}", unsafe_allow_html=True)
        if status != "Approved":
            st.caption("The PDF will be marked **DRAFT – NOT APPROVED** until you approve it in tab 4.")
        photos = []
        for up in ss.get("photos") or []:
            photos.append({"name": up.name, "bytes": up.getvalue(),
                           "assign": ss.photo_assign.get(up.name, "Unassigned"),
                           "caption": ss.photo_caption.get(up.name, "")})
        if st.button("Generate PDF", type="primary"):
            try:
                ss.pdf_bytes = build_pdf(proj, ss.data, ss.orig, photos, status, flags)
            except Exception as e:
                st.error(f"PDF export failed: {e}. Your editable report is still on screen - press Generate PDF to retry.")
        if ss.pdf_bytes:
            st.download_button("⬇️ Download PDF", ss.pdf_bytes, file_name=f"{proj['report_no']}.pdf", mime="application/pdf")
        payload = {"project": proj, "status": status, "transcript": ss.transcript, "language": ss.lang_detected,
                   "approved_by": ss.approved_by, "approved_at": ss.approved_at,
                   "data": {k: v.to_dict("records") for k, v in ss.data.items()}}
        st.download_button("⬇️ Download JSON", json.dumps(payload, ensure_ascii=False, indent=2),
                           file_name=f"{proj['report_no']}.json", mime="application/json")
        with st.expander("Original transcript (evidence)"):
            st.write(ss.transcript)
