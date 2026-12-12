"""EV Buyer Advisor: Streamlit front end.

Reads the dictionary returned by src.pipeline.evaluate_listing_text and shows it
as a short buyer's report. All numbers and the verdict come from code, never
from free text.
"""
import html
import re
import sys
from pathlib import Path
from unittest import result

import streamlit as st
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import evaluate_listing_text  # noqa: E402

# Set this to the coverage used in src/uncertainty.py (e.g. 0.90 for a 90% interval).
INTERVAL_COVERAGE = 0.90

EXAMPLE_LISTING = (
    "2023 Tesla Model 3 Long Range AWD, 32,000 miles, "
    "clean title, one owner. Asking price $27,500."
)

FEATURE_LABELS = {
    "make": "Make",
    "model": "Model",
    "make_model": "Make and model",
    "year": "Model year",
    "mileage_miles": "Mileage",
    "drivetrain_clean": "Drivetrain",
    "drivetrain": "Drivetrain",
    "body_type": "Body type",
    "cpo": "Certified pre-owned",
    "trim_clean": "Trim",
    "trim": "Trim",
}

TONES = {
    "good": "✓",
    "caution": "!",
    "bad": "▲",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--navy:#0B2536;--navy2:#14425B;--teal:#0E8A9A;--teal-d:#0A6F7D;--teal-soft:#DDF1F4;--ink:#14212C;
--muted:#5C6F7E;--line:#D5E1E8;--card:#fff;--good:#1B7F4F;--good-bg:#E6F5EC;--caution:#946200;--caution-bg:#FFF2D6;
--bad:#B5341F;--bad-bg:#FCE9E5;}
.stApp,.stApp p,.stApp label,.stApp textarea,.stApp button,.stApp h1,.stApp h2,.stApp h3,.stApp h4{
font-family:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',sans-serif;}
.block-container{max-width:1080px;padding-top:1.6rem;padding-bottom:3rem;}
footer,[data-testid="stAppDeployButton"],.stDeployButton{visibility:hidden;display:none;}
header[data-testid="stHeader"]{background:transparent;}
svg.ic{width:1.15rem;height:1.15rem;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;}

/* hero */
.hero{position:relative;overflow:hidden;background:var(--navy);border-radius:20px;padding:2rem 2.2rem 1.9rem;margin-bottom:1.3rem;}
.hero h1{color:#fff;font-size:2.4rem;font-weight:800;letter-spacing:-.025em;margin:0 0 .5rem;padding:0;line-height:1.1;}
.hero p{color:#B7CFDB;font-size:1.05rem;max-width:46ch;margin:0 0 1.2rem;line-height:1.55;}
.hero .logo{display:inline-flex;align-items:center;justify-content:center;width:2.6rem;height:2.6rem;border-radius:12px;
background:var(--teal);color:#fff;margin-bottom:1rem;}
.hero .logo svg.ic{width:1.35rem;height:1.35rem;}
.chips{display:flex;flex-wrap:wrap;gap:.55rem;}
.chip{display:inline-flex;align-items:center;gap:.45rem;padding:.4rem .8rem;border-radius:999px;font-size:.85rem;font-weight:600;
color:#CFEBF1;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.16);}
.chip svg.ic{width:.95rem;height:.95rem;color:#6FD6E3;}
.hero-art{position:absolute;right:1.6rem;top:50%;transform:translateY(-50%);width:260px;opacity:.95;}

/* input + buttons */
div[data-baseweb="textarea"]{border-radius:14px;border:1.5px solid #BFD0DA;background:#fff;}
div[data-baseweb="textarea"]:focus-within{border-color:var(--teal);box-shadow:0 0 0 4px rgba(14,138,154,.16);}
div[data-baseweb="textarea"] textarea{background:#fff;font-size:1rem;line-height:1.55;padding:.9rem 1rem;color:var(--ink);}
.stButton button{border-radius:12px;height:2.9rem;font-weight:700;border:1.5px solid #BFD0DA;background:#fff;color:var(--ink);}
.stButton button:hover{border-color:var(--teal);color:var(--teal-d);}
.stButton button[kind="primary"],.stButton button[data-testid="stBaseButton-primary"]{background:var(--teal);border-color:var(--teal);color:#fff;}
.stButton button[kind="primary"]:hover,.stButton button[data-testid="stBaseButton-primary"]:hover{background:var(--teal-d);border-color:var(--teal-d);color:#fff;}
div[data-testid="stExpander"] details{border-radius:14px;border:1px solid var(--line);background:#fff;}

/* cards */
.card{background:var(--card);border:1px solid var(--line);border-top-width:4px;border-radius:16px;padding:1.3rem 1.5rem;box-sizing:border-box;}
.card.top{min-height:18.5rem;}
.card.c-price{border-top-color:var(--teal);} .card.c-veh{border-top-color:var(--navy2);} .card.c-why{border-top-color:#E0A030;}
.head{display:flex;align-items:center;gap:.65rem;margin:0 0 1rem;}
.head h3{font-size:1.05rem;font-weight:700;color:var(--ink);margin:0;padding:0;}
.ico{display:inline-flex;align-items:center;justify-content:center;width:2.1rem;height:2.1rem;border-radius:10px;flex:none;}
.ico-teal{background:var(--teal-soft);color:var(--teal-d);} .ico-navy{background:#DCE8F0;color:var(--navy2);} .ico-amber{background:#FFEFCF;color:#8F5F00;}
.sec-head{margin:1.6rem 0 .6rem;} .sec-head .sub{color:var(--muted);font-size:.9rem;margin:-.5rem 0 0 2.75rem;}
.muted{color:var(--muted);} .small{font-size:.86rem;}

/* verdict */
.verdict{display:flex;align-items:center;gap:1.2rem;flex-wrap:wrap;padding:1.2rem 1.5rem;border-radius:16px;border:1px solid;border-left-width:7px;margin:0 0 1.1rem;}
.v-icon{width:2.9rem;height:2.9rem;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:1.3rem;color:#fff;flex:none;box-shadow:0 0 0 5px rgba(255,255,255,.65);}
.v-body{flex:1 1 18rem;} .v-label{font-size:1.6rem;font-weight:800;letter-spacing:-.015em;line-height:1.15;}
.v-text{margin-top:.25rem;color:var(--ink);opacity:.85;}
.v-conf{text-align:right;font-size:.82rem;color:var(--muted);background:rgba(255,255,255,.7);padding:.55rem .9rem;border-radius:12px;}
.v-conf b{display:block;font-size:1.02rem;color:var(--ink);}
.dots{display:inline-flex;gap:4px;margin-left:.45rem;vertical-align:middle;} .dots i{width:9px;height:9px;border-radius:50%;background:#C5D3DC;}
.dots i.on{background:var(--teal);}
.tone-good{background:var(--good-bg);border-color:#B7DEC8;} .tone-good .v-icon,.pin-good i{background:var(--good);} .tone-good .v-label{color:var(--good);}
.tone-caution{background:var(--caution-bg);border-color:#F1D690;} .tone-caution .v-icon,.pin-caution i{background:var(--caution);} .tone-caution .v-label{color:var(--caution);}
.tone-bad{background:var(--bad-bg);border-color:#F0BDB3;} .tone-bad .v-icon,.pin-bad i{background:var(--bad);} .tone-bad .v-label{color:var(--bad);}

/* price */
.price-row{display:flex;align-items:baseline;gap:.8rem;flex-wrap:wrap;}
.price-big{font-size:2.9rem;font-weight:800;letter-spacing:-.035em;color:var(--navy);line-height:1;}
.price-cap{color:var(--muted);font-size:.9rem;margin-top:.3rem;}
.diff{display:inline-block;padding:.2rem .65rem;border-radius:999px;font-size:.82rem;font-weight:700;}
.diff-good{background:var(--good-bg);color:var(--good);} .diff-caution{background:var(--caution-bg);color:var(--caution);} .diff-bad{background:var(--bad-bg);color:var(--bad);}
.gauge{position:relative;margin:3.6rem 2.6rem 4.6rem;height:18px;}
.g-track{position:absolute;inset:0;background:#E1EBF1;border-radius:9px;}
.g-range{position:absolute;top:0;bottom:0;background:linear-gradient(90deg,#BFE6EB,#8FD2DB);border:1px solid #5DB9C4;border-radius:9px;box-sizing:border-box;transform-origin:left;animation:grow .8s ease-out both;}
.g-fair{position:absolute;top:-7px;bottom:-7px;width:4px;margin-left:-2px;background:var(--navy);border-radius:3px;}
.g-fair span{position:absolute;top:33px;left:50%;transform:translateX(-50%);font-size:.8rem;font-weight:700;color:var(--navy);white-space:nowrap;}
.g-edge{position:absolute;top:18px;height:34px;border-left:1px dashed #9DB4C2;}
.g-edge span{position:absolute;top:34px;left:0;transform:translateX(-50%);font-size:.78rem;font-weight:600;color:var(--muted);white-space:nowrap;}
.g-ask{position:absolute;top:50%;animation:drop .5s .5s ease-out both;}
.g-ask i{position:absolute;width:24px;height:24px;border-radius:50%;margin:-12px 0 0 -12px;border:4px solid #fff;box-shadow:0 0 0 1px rgba(20,33,44,.3),0 2px 6px rgba(20,33,44,.25);box-sizing:border-box;}
.g-ask span{position:absolute;bottom:22px;left:0;transform:translateX(-50%);font-size:.82rem;font-weight:800;color:var(--ink);white-space:nowrap;}
@keyframes grow{from{transform:scaleX(0);}} @keyframes drop{from{opacity:0;transform:translateY(-12px);}}
@media (prefers-reduced-motion:reduce){.g-range,.g-ask{animation:none;}}

/* vehicle */
.veh-title{font-size:1.2rem;font-weight:800;color:var(--navy);line-height:1.3;margin-bottom:.7rem;}
.kv{display:flex;justify-content:space-between;gap:1rem;padding:.55rem 0;border-top:1px solid var(--line);font-size:.95rem;}
.kv span:first-child{color:var(--muted);} .kv span:last-child{color:var(--ink);font-weight:700;text-align:right;} .kv .na{color:#98A8B4;font-weight:500;}

/* drivers */
.drv-row{display:grid;grid-template-columns:minmax(8rem,36%) 1fr 5.8rem;align-items:center;gap:.9rem;padding:.6rem .4rem;border-top:1px solid var(--line);font-size:.95rem;}
.drv-row.first{border-top:none;background:#F2F7FA;border-radius:10px;}
.drv-bar{position:relative;height:14px;} .drv-bar::before{content:"";position:absolute;left:50%;top:-5px;bottom:-5px;width:1px;background:#B9C9D4;}
.drv-bar i{position:absolute;top:0;bottom:0;border-radius:4px;} .drv-bar i.pos{left:50%;background:var(--good);} .drv-bar i.neg{right:50%;background:var(--bad);}
.drv-val{text-align:right;font-weight:700;font-variant-numeric:tabular-nums;} .drv-val.pos{color:var(--good);} .drv-val.neg{color:var(--bad);}
.drv-row.edge .drv-label{font-weight:700;} .drv-row.edge .drv-val{font-weight:800;}
.drv-row.total{background:var(--navy);color:#fff;border-radius:12px;border-top:none;margin-top:.5rem;padding:.8rem 1rem;}
.drv-row.total .drv-label,.drv-row.total .drv-val{color:#fff;font-size:1.05rem;}

.note{display:flex;gap:.7rem;align-items:flex-start;margin-top:2rem;padding:1rem 1.2rem;background:#fff;border:1px solid var(--line);border-radius:14px;color:var(--muted);font-size:.86rem;}
.note svg.ic{flex:none;margin-top:.1rem;color:var(--teal-d);}
@media (max-width:760px){.hero-art{display:none;}.hero h1{font-size:1.9rem;}.price-big{font-size:2.3rem;}.gauge{margin-left:1.6rem;margin-right:1.6rem;}
.drv-row{grid-template-columns:1fr 5rem;}.drv-bar{display:none;}.v-conf{text-align:left;}}
</style>
"""


# ----------------------------- helpers -----------------------------

def flat(markup: str) -> str:
    """Strip indentation and blank lines so Markdown never treats HTML as a code block."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def usd(value: float) -> str:
    return f"${value:,.0f}"


def signed_usd(value: float) -> str:
    return f"{'+' if value >= 0 else '−'}${abs(value):,.0f}"


def esc(value) -> str:
    return html.escape(str(value))


def pretty_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, str(feature).replace("_", " ").strip().capitalize())


def find_asking_price(result: dict, listing_text: str):
    """Look for the asking price in the extracted details, then in the raw text."""
    details = result.get("vehicle_details") or {}
    for key in ("asking_price", "asking_price_usd", "listing_price", "price_usd", "price"):
        value = details.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    match = re.search(r"asking[^$\d]{0,20}\$\s?([\d,]+)", listing_text, flags=re.I)
    if not match:
        match = re.search(r"\$\s?([\d,]{4,})", listing_text)
    if match:
        try:
            return float(match.group(1).replace(",", ""))
        except ValueError:
            return None
    return None


def confidence_label(predicted: float, lower: float, upper: float) -> str:
    """Narrow range relative to the price means higher confidence. Thresholds are a design choice."""
    width = (upper - lower) / max(predicted, 1)
    if width < 0.20:
        return "High"
    if width < 0.35:
        return "Medium"
    return "Low"


def assess(asking, predicted, lower, upper, pipeline_verdict):
    """Return (label, tone, headline). Rules mirror the verdict table in the project plan."""
    if asking is None:
        verdict = (pipeline_verdict or "Result").strip()
        low = verdict.lower()
        tone = "good" if "fair" in low else "caution" if ("deal" in low or "low" in low) else "bad"
        return verdict, tone, "No asking price was found in the listing, so this is the model's own read."

    diff = (asking - predicted) / predicted
    position = (asking - lower) / max(upper - lower, 1)
    pct = abs(diff)

    if asking > upper:
        return ("Overpriced", "bad",
                f"The asking price is {pct:.0%} above the estimate and above the likely range.")
    if diff > 0.05:
        return ("Slightly high", "caution",
                f"The asking price is {pct:.0%} above the estimate, but still inside the likely range. There is room to negotiate.")
    if diff >= -0.05:
        return ("Fairly priced", "good",
                "The asking price is within about 5% of the estimate.")
    if position > 0.10:
        return ("Good price", "good",
                f"The asking price is {pct:.0%} below the estimate. Confirm the car's condition before you celebrate.")
    return ("Unusually low", "caution",
            f"The asking price is {pct:.0%} below the estimate and at the very bottom of the likely range. "
            "That can mean a bargain or a hidden problem.")


def checklist_for(tone: str, label: str, asking, predicted):
    items = [
        "Ask for the title status and run a VIN history report",
        "Ask for a battery health report",
        "Book an independent pre-purchase inspection",
    ]
    if label == "Unusually low":
        items.insert(0, "Ask the seller why it is priced below similar cars")
    elif label in ("Overpriced", "Slightly high") and asking is not None:
        items.insert(0, f"Compare similar listings and negotiate toward {usd(predicted)}")
    return items


def build_driver_rows(explanation: dict, predicted: float):
    """Return [(label, value)] and the base value. Adds 'Other factors' so the rows add up."""
    base = float(explanation.get("base_value", 0.0))
    frame = explanation.get("buyer_explanation")
    rows = []
    if frame is not None:
        for _, row in frame.iterrows():
            rows.append((pretty_label(row["feature"]), float(row["contribution"])))
    rows.sort(key=lambda r: abs(r[1]), reverse=True)
    gap = predicted - base - sum(v for _, v in rows)
    if abs(gap) >= 50:
        rows.append(("Other factors", gap))
    return base, rows


# ----------------------------- html blocks -----------------------------

ICONS = {
    "bolt": '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/>',
    "dollar": '<line x1="12" x2="12" y1="2" y2="22"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>',
    "car": '<path d="M19 17h2c.6 0 1-.4 1-1v-3c0-.9-.7-1.7-1.5-1.9C18.7 10.6 16 10 16 10s-1.3-1.4-2.2-2.3c-.5-.4-1.1-.7-1.8-.7H5c-.6 0-1.1.4-1.4.9l-1.4 2.9A3.7 3.7 0 0 0 2 12v4c0 .6.4 1 1 1h2"/><circle cx="7" cy="17" r="2"/><path d="M9 17h6"/><circle cx="17" cy="17" r="2"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "list": '<path d="m3 17 2 2 4-4"/><path d="m3 7 2 2 4-4"/><path d="M13 6h8"/><path d="M13 12h8"/><path d="M13 18h8"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
}


def icon(name: str) -> str:
    return f'<svg class="ic" viewBox="0 0 24 24">{ICONS[name]}</svg>'


def head_html(name, title, color):
    return f'<div class="head"><span class="ico ico-{color}">{icon(name)}</span><h3>{esc(title)}</h3></div>'


def section_head(name, title, sub):
    return flat(f'<div class="sec-head">{head_html(name, title, "teal")}<div class="sub">{esc(sub)}</div></div>')


def hero_html():
    art = """<svg class="hero-art" viewBox="0 0 260 150" fill="none" stroke-linecap="round">
    <path d="M20 130A110 110 0 0 1 240 130" stroke="#FFFFFF" stroke-opacity=".12" stroke-width="14"/>
    <path d="M20 130A110 110 0 0 1 150 22" stroke="#2FB8C8" stroke-width="14"/>
    <path d="M150 22A110 110 0 0 1 205 50" stroke="#6FD6E3" stroke-opacity=".55" stroke-width="14"/>
    <circle cx="130" cy="130" r="9" fill="#fff"/><path d="M130 130 176 62" stroke="#fff" stroke-width="4"/></svg>"""
    chips = "".join(f'<span class="chip">{icon(i)}{esc(t)}</span>' for i, t in
                    (("dollar", "Fair price and range"), ("chart", "Why it costs what it does"),
                     ("list", "What to check first")))
    return flat(f"""
    <div class="hero">
      {art}
      <div class="logo">{icon("bolt")}</div>
      <h1>EV Buyer Advisor</h1>
      <p>Paste a used EV listing. Get a fair price estimate, the reasons behind it, and what to check before you buy.</p>
      <div class="chips">{chips}</div>
    </div>
    """)


def verdict_html(label, tone, headline, confidence):
    n = {"High": 3, "Medium": 2, "Low": 1}.get(confidence, 2)
    dots = '<span class="dots">' + '<i class="on"></i>' * n + '<i></i>' * (3 - n) + '</span>'
    return flat(f"""
    <div class="verdict tone-{tone}">
      <div class="v-icon">{TONES[tone]}</div>
      <div class="v-body"><div class="v-label">{esc(label)}</div><div class="v-text">{esc(headline)}</div></div>
      <div class="v-conf">Confidence<b>{esc(confidence)}{dots}</b></div>
    </div>
    """)


def price_card_html(predicted, lower, upper, asking, tone):
    axis_min = min(lower, asking if asking else lower) * 0.97
    axis_max = max(upper, asking if asking else upper) * 1.03
    span = max(axis_max - axis_min, 1)

    def pos(x):
        return max(0.0, min(100.0, (x - axis_min) / span * 100))

    ask_marker, diff = "", ""
    if asking:
        ask_marker = (f'<div class="g-ask pin-{tone}" style="left:{pos(asking):.1f}%">'
                      f'<i></i><span>Asking {usd(asking)}</span></div>')
        diff = f'<span class="diff diff-{tone}">{signed_usd(asking - predicted)} vs estimate</span>'

    return flat(f"""
    <div class="card top c-price">
      {head_html("dollar", "The price at a glance", "teal")}
      <div class="price-row"><div class="price-big">{usd(predicted)}</div>{diff}</div>
      <div class="price-cap">Estimated fair price. Likely range: {usd(lower)} to {usd(upper)}</div>
      <div class="gauge">
        <div class="g-track"></div>
        <div class="g-range" style="left:{pos(lower):.1f}%;width:{pos(upper) - pos(lower):.1f}%"></div>
        <div class="g-edge" style="left:{pos(lower):.1f}%"><span>{usd(lower)}</span></div>
        <div class="g-edge" style="left:{pos(upper):.1f}%"><span>{usd(upper)}</span></div>
        <div class="g-fair" style="left:{pos(predicted):.1f}%"><span>Estimate</span></div>
        {ask_marker}
      </div>
      <div class="muted small">In our held-out test data, prediction intervals covered approximately
90% of observed prices. Individual estimates may fall outside this range.</div>
    </div>
    """)


def vehicle_card_html(details: dict, asking):
    title = " ".join(str(details.get(k)) for k in ("year", "make", "model", "trim") if details.get(k)) or "Vehicle"
    skip = {"year", "make", "model", "trim", "vin", "asking_price", "asking_price_usd",
            "listing_price", "price_usd", "price"}
    rows = []
    if asking:
        rows.append(("Asking price", usd(asking), False))
    for key, value in details.items():
        if key in skip:
            continue
        label = pretty_label(key)
        if value in (None, "", "Unknown"):
            rows.append((label, "Not found", True))
        elif isinstance(value, (int, float)):
            rows.append((label, f"{value:,.0f}{' mi' if 'mile' in key else ''}", False))
        else:
            rows.append((label, str(value), False))
    body = "".join(f'<div class="kv"><span>{esc(k)}</span><span class="{"na" if na else ""}">{esc(v)}</span></div>'
                   for k, v, na in rows)
    return flat(f"""
    <div class="card top c-veh">
      {head_html("car", "The vehicle we read", "navy")}
      <div class="veh-title">{esc(title)}</div>
      {body}
    </div>
    """)


def drivers_html(base, rows, predicted):
    max_abs = max([abs(v) for _, v in rows] + [1.0])
    parts = [f'<div class="drv-row edge first"><div class="drv-label">Typical used EV</div>'
             f'<div class="drv-bar"></div><div class="drv-val">{usd(base)}</div></div>']
    for label, value in rows:
        cls = "pos" if value >= 0 else "neg"
        parts.append(f'<div class="drv-row"><div class="drv-label">{esc(label)}</div>'
                     f'<div class="drv-bar"><i class="{cls}" style="width:{abs(value) / max_abs * 50:.1f}%"></i></div>'
                     f'<div class="drv-val {cls}">{signed_usd(value)}</div></div>')
    parts.append(f'<div class="drv-row edge total"><div class="drv-label">Estimated fair price</div>'
                 f'<div class="drv-bar"></div><div class="drv-val">{usd(predicted)}</div></div>')
    return flat(f"""
    <div class="card c-why">
      {head_html("chart", "Why this price", "amber")}
      <div class="muted small" style="margin:-.4rem 0 .7rem">Each line shows how much one factor moves the
      price compared with a typical used EV in our data. Amounts are approximate.</div>
      {"".join(parts)}
    </div>
    """)


# ----------------------------- page -----------------------------

def set_example():
    st.session_state["listing_text"] = EXAMPLE_LISTING


def main():
    st.set_page_config(page_title="EV Buyer Advisor", page_icon="🚗", layout="wide")
    st.markdown(flat(CSS), unsafe_allow_html=True)

    st.markdown(hero_html(), unsafe_allow_html=True)

    st.text_area(
        "Listing",
        key="listing_text",
        height=130,
        label_visibility="collapsed",
        placeholder="Paste the listing text here, for example: " + EXAMPLE_LISTING,
    )

    col_go, col_example, _ = st.columns([1.2, 1, 4])
    analyze = col_go.button("Check this listing", type="primary")
    col_example.button("Try an example", on_click=set_example)


    

    if analyze:
        text = st.session_state.get("listing_text", "").strip()

        if not text:
            st.session_state["analysis"] = None
            st.warning("Paste a listing first, or choose Try an example.")

        else:
            try:
                with st.spinner("Reading the listing and estimating a price..."):
                    result = evaluate_listing_text(text)

                st.session_state["analysis"] = {
                    "result": result,
                    "text": text
                }
                st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1

            except ValueError as exc:
                st.session_state["analysis"] = None
                st.warning(f"Please check the listing: {exc}")

            except Exception as exc:
                st.session_state["analysis"] = None
                st.error("Something went wrong while analyzing this listing.")

                with st.expander("Technical details"):
                    st.code(str(exc))

        analysis = st.session_state.get("analysis")

        if analysis:
            render_report(analysis["result"], analysis["text"])




    st.markdown(flat(f"""
    <div class="note">{icon("info")}<div>Estimates come from asking prices on Cars.com, not final sale prices. The model
    does not see battery health, accident history, condition, trim details or location. Treat the
    result as a starting point for your own checks, not as a guarantee.</div></div>
    """), unsafe_allow_html=True)


def render_report(result: dict, listing_text: str):
    predicted = float(result["predicted_price"])
    lower = float(result["lower_bound"])
    upper = float(result["upper_bound"])
    details = result.get("vehicle_details") or {}
    asking = find_asking_price(result, listing_text)

    label, tone, headline = assess(asking, predicted, lower, upper, result.get("verdict"))
    confidence = confidence_label(predicted, lower, upper)

    st.markdown(
    verdict_html(label, tone, headline, confidence),
    unsafe_allow_html=True
    )

    # Vehicle training-support warning
    support = result.get("vehicle_support") or {}
    support_status = support.get("status")

    if support_status == "unsupported_manufacturer":
        st.error(
            "Limited model reliability: "
            + support.get("message", "This manufacturer is not represented in the training data.")
        )

    elif support_status == "unsupported_model":
        st.warning(
            "Limited model reliability: "
            + support.get("message", "This vehicle model has no training examples.")
        )
    elif support_status == "unsupported_trim":
        st.warning("Limited trim reliability: " + support.get("message", "This trim was not represented in the training data."))
    elif support_status == "very_limited":
        st.warning(support.get("message"))

    elif support_status == "limited":
        st.info(support.get("message"))

    left, right = st.columns([1.35, 1], gap="medium")
    with left:
        st.markdown(price_card_html(predicted, lower, upper, asking, tone), unsafe_allow_html=True)
    with right:
        st.markdown(vehicle_card_html(details, asking), unsafe_allow_html=True)

    st.write("")
    explanation = result.get("explanation") or {}
    if explanation.get("buyer_explanation") is not None:
        base, rows = build_driver_rows(explanation, predicted)
        st.markdown(drivers_html(base, rows, predicted), unsafe_allow_html=True)

    # Similar historical EV listings
    similar = result.get("similar_cars") or {}

    st.write("")
    st.markdown(
        section_head(
            "car",
            "Similar EV Listings",
            "Comparable vehicles from our historical dataset — not live listings."
        ),
        unsafe_allow_html=True
    )

    listings = similar.get("listings", [])

    if listings:
        st.caption(
            f"{similar['count']} comparable vehicles found"
        )

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Median historical price",
            usd(similar["median_price"])
        )

        metric2.metric(
            "Lowest price",
            usd(similar["lowest_price"])
        )

        metric3.metric(
            "Highest price",
            usd(similar["highest_price"])
        )

        similar_df = pd.DataFrame(listings)

        display_columns = [
            "year",
            "make",
            "model",
            "trim_clean",
            "drivetrain_clean",
            "mileage_miles",
            "price_usd"
        ]

        available_columns = [
            col for col in display_columns
            if col in similar_df.columns
        ]

        similar_df = similar_df[available_columns].rename(
            columns={
                "year": "Year",
                "make": "Make",
                "model": "Model",
                "trim_clean": "Trim",
                "drivetrain_clean": "Drivetrain",
                "mileage_miles": "Mileage (mi)",
                "price_usd": "Historical Price ($)"
            }
        )

        st.dataframe(
            similar_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "No sufficiently similar historical vehicles were found."
        )

    # What-If Analysis
    what_if = result.get("what_if_analysis") or {}

    st.write("")
    st.markdown(
        section_head(
            "car",
            "What-If Analysis",
            "Explore how mileage and vehicle age affect the estimated value."
        ),
        unsafe_allow_html=True
    )

    scenarios = what_if.get("scenarios", [])

    if scenarios:
        st.metric(
            "Original estimated value",
            usd(what_if["original_price"])
        )

        scenario_columns = st.columns(2)

        for index, scenario in enumerate(scenarios):
            with scenario_columns[index % 2]:
                price_change = scenario["price_change"]

                if price_change > 0:
                    change_text = f"+{usd(price_change)}"
                elif price_change < 0:
                    change_text = f"-{usd(abs(price_change))}"
                else:
                    change_text = usd(0)

                st.markdown(
                    f"""
                    <div class="vehicle-card">
                        <div class="muted">
                            {html.escape(scenario["scenario"])}
                        </div>
                        <h2>{usd(scenario["predicted_price"])}</h2>
                        <div>
                            Change: <strong>{change_text}</strong>
                        </div>
                        <div class="muted">
                            Estimated range:
                            {usd(scenario["lower_bound"])}
                            – {usd(scenario["upper_bound"])}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                note = what_if.get("note", "")

        if note:
            st.caption(note)

        if any(
            scenario["scenario"] == "One year newer"
            for scenario in scenarios
        ):
            st.caption(
                "Year-based estimates reflect patterns learned from "
                "historical listings. A newer model year does not "
                "guarantee this increase in actual resale value. "
                "Vehicle condition, battery health and market timing "
                "also affect value."
            )

    else:
        st.info("What-if scenarios are not available for this listing.")

    st.write("")
    st.markdown(section_head("list", "Before you buy", "Tick these off as you go."), unsafe_allow_html=True)
    run_id = st.session_state.get("run_id", 0)
    for i, item in enumerate(checklist_for(tone, label, asking, predicted)):
        st.checkbox(item, key=f"check_{run_id}_{i}")

    with st.expander("How this estimate works"):
        st.markdown(
            f"""
- **Reading the listing.** An AI model pulls the year, make, model and mileage out of the text.
- **Estimating the price.** A model trained on thousands of used EV listings predicts a fair asking price.
- **The likely range.** In held-out testing, our prediction intervals covered approximately
  90% of observed prices. Individual estimates may fall outside this range.
- **Confidence.** High means a narrow range (under 20% of the price), Medium under 35%, Low above that.
- **Why this price.** Each factor's amount shows how much it moves the estimate compared with a typical used EV.
"""
        )
        if result.get("message"):
            st.caption("Model note: " + str(result["message"]))


main()
