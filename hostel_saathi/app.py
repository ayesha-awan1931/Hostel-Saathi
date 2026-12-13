from html import escape
from pathlib import Path
import pandas as pd, streamlit as st
import models as m

BASE_DIR = Path(__file__).resolve().parent

# Midnight and gold theme
for _key, _val in (("base", "dark"), ("primaryColor", "#e3b557"), ("textColor", "#eef1fa"),
                   ("backgroundColor", "#070b17"), ("secondaryBackgroundColor", "#111832")):
    st._config.set_option(f"theme.{_key}", _val)

st.set_page_config(page_title="Hostel Saathi", layout="wide")

# run once more so the browser picks up the theme
if "themed" not in st.session_state:
    st.session_state.themed = True
    st.rerun()

@st.cache_data
def load():
    data_dir = BASE_DIR / "data"
    return tuple(pd.read_csv(data_dir / f"{n}.csv") for n in ("hostels", "reviews", "phrases", "test_reviews"))

@st.cache_resource
def train():
    h, _, p, t = load()
    return m.train_price(h), m.train_sentiment(p, t)

hostels, reviews, _, _ = load()
(price_model, price_name, price_scores), (senti, senti_acc) = train()

def expected_rent(area, room, ac, wifi, meals):
    x = pd.DataFrame([dict(area=area, room_type=room, ac=int(ac), wifi=int(wifi), meals=int(meals))])
    return float(price_model.predict(x)[0])

def html(code):
    st.markdown(code, unsafe_allow_html=True)

def tag(text, kind="info"):
    return f'<span class="tag {kind}">{text}</span>'

def heading(title, sub):
    html(f'<div class="head"><h3>{title}</h3><p>{sub}</p></div>')

KIND = {"Fair": "info", "Good deal": "good", "High": "warn"}

html("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@700;800&display=swap');
.stApp {background:radial-gradient(900px 500px at 8% -5%,rgba(88,101,242,.22),transparent 60%),
  radial-gradient(800px 500px at 100% 10%,rgba(227,181,87,.13),transparent 60%), #070b17;}
.stApp p,.stApp label,.stApp button,.stApp input,.stApp textarea,.stApp .card,.stApp .hero,.stApp .kpi {font-family:'Inter',sans-serif;}
header[data-testid="stHeader"] {background:transparent;}
[data-testid="stToolbar"], [data-testid="stDecoration"] {display:none;}
.block-container {max-width:1150px; padding-top:1.4rem;}
@keyframes up {from {opacity:0; transform:translateY(16px);} to {opacity:1; transform:none;}}

.hero {position:relative; overflow:hidden; border-radius:28px; padding:52px 52px 40px; margin-bottom:24px;
  background:linear-gradient(120deg,#101a3f 0%,#1b2a66 55%,#2d2463 100%); border:1px solid rgba(227,181,87,.35);
  box-shadow:0 30px 70px rgba(0,0,0,.55); animation:up .7s ease both;}
.hero svg {position:absolute; right:0; bottom:0; width:48%; height:88%;}
.hero .inner {position:relative; z-index:1; max-width:600px;}
.eyebrow {display:inline-block; color:#f3d38a; font-size:.72rem; font-weight:700; letter-spacing:.2em; text-transform:uppercase;
  border:1px solid rgba(227,181,87,.45); background:rgba(227,181,87,.09); border-radius:99px; padding:6px 14px;}
.stApp .hero h1 {font-family:'Playfair Display',Georgia,serif; font-size:3.6rem; font-weight:800; line-height:1.1; margin:18px 0 0; padding:0; color:#fff;}
.stApp .hero h1 span {background:linear-gradient(90deg,#f8e0a0,#d9a441); -webkit-background-clip:text; background-clip:text; color:transparent;}
.hero p {color:#c5cdea; font-size:1.08rem; margin:14px 0 28px;}
.stats {display:flex; gap:14px; flex-wrap:wrap;}
.stats div {background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.13); border-radius:16px; padding:12px 22px; backdrop-filter:blur(8px);}
.stats b {display:block; color:#f3d38a; font-size:1.6rem; font-weight:800;}
.stats small {color:#aab4d8; font-size:.68rem; letter-spacing:.14em; text-transform:uppercase;}

.stApp [role="tablist"] {gap:6px; flex-wrap:wrap; height:auto; padding:7px; border-radius:18px; background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.1);}
.stApp [role="tab"] {border-radius:12px; padding:10px 22px; height:auto; transition:.2s;}
.stApp [role="tab"]:hover {background:rgba(255,255,255,.08);}
.stApp [role="tab"] p {color:#b7c0e0; font-weight:600;}
.stApp [role="tab"][aria-selected="true"] {background:linear-gradient(135deg,#f3d38a,#cf9a3a); box-shadow:0 8px 22px rgba(227,181,87,.35);}
.stApp [role="tab"][aria-selected="true"] p {color:#1a1305;}
.stApp [data-baseweb="tab-highlight"], .stApp [data-baseweb="tab-border"], .stApp .react-aria-SelectionIndicator {display:none;}

.head {margin:18px 0 6px;}
.stApp .head h3 {font-family:'Playfair Display',Georgia,serif; font-size:1.7rem; margin:0; padding:0; color:#fff;}
.head p {color:#8f99bd; margin:4px 0 0;}
.stApp label p {font-weight:600; font-size:.82rem; color:#c9d0ec;}
.stApp .stButton button {background:linear-gradient(135deg,#f3d38a,#cf9a3a); border:none; border-radius:12px; padding:10px 34px;}
.stApp .stButton button p {color:#1a1305; font-weight:700;}

.card {position:relative; background:linear-gradient(160deg,rgba(255,255,255,.075),rgba(255,255,255,.025)); border:1px solid rgba(255,255,255,.11);
  border-radius:20px; padding:24px 26px; margin-bottom:16px; animation:up .55s ease both; transition:border-color .25s, box-shadow .25s, translate .25s;}
.card:hover {translate:0 -4px; border-color:rgba(227,181,87,.6); box-shadow:0 20px 44px rgba(0,0,0,.45);}
.card.best {border-color:rgba(227,181,87,.75); background:linear-gradient(160deg,rgba(227,181,87,.15),rgba(255,255,255,.03));}
.ribbon {position:absolute; top:-10px; left:24px; background:linear-gradient(135deg,#f3d38a,#cf9a3a); color:#1a1305; font-size:.68rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; border-radius:99px; padding:3px 14px;}
.row {display:flex; align-items:center; gap:20px; flex-wrap:wrap;}
.grow {flex:1; min-width:220px;}
.ring {width:74px; height:74px; border-radius:50%; display:flex; align-items:center; justify-content:center; flex:none;}
.ring div {width:60px; height:60px; border-radius:50%; background:#111831; display:flex; flex-direction:column; align-items:center; justify-content:center; font-weight:800; font-size:1.05rem; color:#fff; line-height:1;}
.ring small {font-size:.55rem; color:#8f99bd; letter-spacing:.12em; text-transform:uppercase; margin-top:4px;}
.name {font-family:'Playfair Display',Georgia,serif; font-size:1.35rem; font-weight:700; color:#fff;}
.muted {color:#8f99bd; font-size:.86rem;}
.price {font-size:1.55rem; font-weight:800; color:#f3d38a; text-align:right;}
.line {border-top:1px solid rgba(255,255,255,.09); margin:16px 0 10px;}
.tag {display:inline-block; border-radius:99px; padding:5px 13px; margin:3px 6px 3px 0; font-size:.78rem; font-weight:600; border:1px solid transparent;}
.good {background:rgba(52,211,153,.12); color:#6ee7b7; border-color:rgba(52,211,153,.3);}
.bad {background:rgba(248,113,113,.12); color:#fca5a5; border-color:rgba(248,113,113,.3);}
.warn {background:rgba(251,191,36,.12); color:#fcd34d; border-color:rgba(251,191,36,.3);}
.info {background:rgba(129,140,248,.13); color:#c0c7ff; border-color:rgba(129,140,248,.3);}
.label {color:#8f99bd; font-size:.68rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; margin-right:8px;}
.kpis {display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin:10px 0 16px;}
.kpi {background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.1); border-radius:18px; padding:18px 22px; animation:up .5s ease both;}
.kpi b {display:block; font-size:1.75rem; font-weight:800; color:#fff; margin-top:6px;}
.footer {text-align:center; color:#6d77a0; font-size:.8rem; margin-top:34px; border-top:1px solid rgba(255,255,255,.08); padding-top:16px;}
@media (max-width:760px) {.hero {padding:30px 24px;} .hero svg {display:none;} .stApp .hero h1 {font-size:2.5rem;}}
</style>""")

# ---------- header with a simple city illustration ----------
windows = lambda x0, y0, cols, rows: "".join(
    f'<rect x="{x0+c*22}" y="{y0+r*26}" width="10" height="13" rx="2" fill="#f3d38a" opacity="{.85 if (c+r*2)%3 else .2}"/>'
    for c in range(cols) for r in range(rows))
art = ('<svg viewBox="0 0 500 300" preserveAspectRatio="xMaxYMax meet">'
       '<circle cx="400" cy="62" r="30" fill="#f3d38a" opacity=".9"/>'
       '<path d="M0 230 L90 140 L160 200 L260 105 L370 210 L430 160 L500 220 V300 H0Z" fill="#38418a" opacity=".55"/>'
       '<rect x="120" y="150" width="92" height="150" rx="6" fill="#121a42"/>'
       '<rect x="226" y="100" width="112" height="200" rx="6" fill="#0d1434"/>'
       '<rect x="352" y="170" width="100" height="130" rx="6" fill="#121a42"/>'
       + windows(136, 168, 3, 4) + windows(243, 120, 4, 6) + windows(368, 188, 4, 3) + '</svg>')
html(f"""<div class="hero">{art}<div class="inner">
<span class="eyebrow">Hostel City · Park Road, Islamabad</span>
<h1>Hostel <span>Saathi</span></h1>
<p>Hostels in Hostel City for students of the universities around it: fair prices and honest reviews in one place.</p>
<div class="stats"><div><b>{len(hostels)}</b><small>Hostels</small></div><div><b>{len(reviews):,}</b><small>Reviews</small></div>
<div><b>{len(m.CAMPUSES)}</b><small>Universities</small></div></div>
</div></div>""")

t1, t2, t3, t4, t5 = st.tabs(["Find a hostel", "Price checker", "Review analyzer",
                              "Fake listing check", "Model results"])

def listing_inputs(key):
    c2, c3 = st.columns(2)
    area = "Hostel City"
    room = c2.selectbox("Room type", ["Single", "Double", "Triple", "Dorm"], key=key+"r")
    rent = c3.number_input("Monthly rent (Rs.)", 3000, 60000, 25000, 500, key=key+"p")
    c4, c5, c6 = st.columns(3)
    ac = c4.checkbox("AC", key=key+"ac"); wifi = c5.checkbox("Wi-Fi", True, key=key+"w")
    meals = c6.checkbox("Meals", True, key=key+"m")
    return area, room, rent, ac, wifi, meals

with t1:
    heading("Find your hostel", "Set your university and budget to see your best matches.")
    c1, c2, c3, c4 = st.columns(4)
    gender = c1.selectbox("Hostel for", ["Girls", "Boys"])
    campus = c2.selectbox("University", list(m.CAMPUSES))
    budget = c3.slider("Max budget (Rs.)", 8000, 40000, 22000, 500)
    room = c4.selectbox("Room", ["Any", "Single", "Double", "Triple", "Dorm"])
    wants = st.multiselect("Preferences", ["wifi", "meals", "ac"], ["wifi"])
    res = m.recommend(hostels, reviews, senti, gender, campus, budget, room, wants)
    if res.empty:
        st.warning("No hostel matches. Increase the budget or choose another room type.")
    else:
        html(f"""<div class="kpis">
<div class="kpi"><span class="label">Best match</span><b>{res['match_%'].max()}%</b></div>
<div class="kpi"><span class="label">Lowest rent shown</span><b>Rs. {res.rent.min():,}</b></div>
<div class="kpi"><span class="label">Nearest shown</span><b>{res.distance_km.min()} km</b></div></div>""")
    for i, (_, h) in enumerate(res.iterrows()):
        label, _ = m.price_label(h.rent, expected_rent(h.area, h.room_type, h.ac, h.wifi, h.meals))
        pros, cons = m.summarise(reviews[reviews.hostel_id == h.hostel_id].text, senti)
        facts = (tag(label + " price", KIND.get(label, "bad"))
                 + (tag("Verified", "good") if h.verified else tag("Not verified", "warn"))
                 + tag(f"Safety {h.safety}/10") + tag(f"{h.distance_km} km straight-line")
                 + "".join(tag(t) for on, t in ((h.wifi, "Wi-Fi"), (h.meals, "Meals"), (h.ac, "AC")) if on))
        praise = "".join(tag(f"{a} · {n}", "good") for a, n in pros.items())
        issues = "".join(tag(f"{a} · {n}", "bad") for a, n in cons.items())
        praise = f'<div><span class="label">Praised</span>{praise}</div>' if praise else ""
        issues = f'<div><span class="label">Complaints</span>{issues}</div>' if issues else ""
        ribbon = '<span class="ribbon">Top pick</span>' if i == 0 else ""
        score = h['match_%']
        html(f"""<div class="card {'best' if i == 0 else ''}" style="animation-delay:{i*.08}s">{ribbon}<div class="row">
<div class="ring" style="background:conic-gradient(#e3b557 {score*3.6}deg,rgba(255,255,255,.1) 0)"><div>{score}%<small>match</small></div></div>
<div class="grow"><div class="name">{escape(str(h['name']))}</div><div class="muted">{escape(str(h.area))} · {h.room_type} room · {h.gender} hostel</div></div>
<div><div class="price">Rs. {h.rent:,}</div><div class="muted" style="text-align:right">per month</div></div></div>
<div class="line"></div><div>{facts}</div>{praise}{issues}</div>""")

with t2:
    heading("Is this rent fair?", "Compare a rent with what similar hostels charge.")
    area, room, rent, ac, wifi, meals = listing_inputs("pc")
    exp = expected_rent(area, room, ac, wifi, meals)
    label, gap = m.price_label(rent, exp)
    html(f"""<div class="kpis">
<div class="kpi"><span class="label">Expected rent</span><b>Rs. {exp:,.0f}</b></div>
<div class="kpi"><span class="label">Your rent</span><b>Rs. {rent:,}</b></div>
<div class="kpi"><span class="label">Difference</span><b>{gap:+.0%}</b></div>
<div class="kpi"><span class="label">Verdict</span><b>{tag(label, KIND.get(label, "bad"))}</b></div></div>""")

with t3:
    heading("What are students saying?", "Write reviews in English or Roman Urdu, one per line.")
    txt = st.text_area("Reviews", "khana bohat acha hai\nwashroom bohat ganda hai\nsecurity is strong", height=140)
    lines = [l for l in txt.splitlines() if l.strip()]
    if lines:
        probs = senti.predict_proba(lines)[:, 1]
        good = int((probs >= .5).sum())
        html(f"""<div class="kpis"><div class="kpi"><span class="label">Reviews</span><b>{len(lines)}</b></div>
<div class="kpi"><span class="label">Positive</span><b style="color:#6ee7b7">{good}</b></div>
<div class="kpi"><span class="label">Negative</span><b style="color:#fca5a5">{len(lines)-good}</b></div></div>""")
        for line, p in zip(lines, probs):
            topics = "".join(tag(a) for a in (m.aspects_of(line) or ["General"]))
            verdict = tag("Positive", "good") if p >= .5 else tag("Negative", "bad")
            html(f"""<div class="card"><div class="row"><div class="grow">{escape(line)}</div>
<div>{topics}{verdict}<span class="muted">{max(p, 1-p):.0%} confidence</span></div></div></div>""")

with t4:
    heading("Check a listing", "Look for warning signs before you pay any advance.")
    area, room, rent, ac, wifi, meals = listing_inputs("fk")
    contact = st.text_input("Owner contact number", "0300-1000001")
    c1, c2 = st.columns(2)
    new = c1.file_uploader("Photo of new listing", ["jpg", "jpeg", "png"])
    old = c2.file_uploader("Existing photo to compare", ["jpg", "jpeg", "png"])
    if st.button("Check listing"):
        flags = m.check_listing(rent, expected_rent(area, room, ac, wifi, meals), contact, hostels)
        if new and old and m.same_photo(new, old):
            flags.append("Photo looks like a copy of an existing photo")
        if flags:
            for f in flags:
                html(f'<div class="card">{tag("Warning", "bad")} {f}</div>')
        else:
            html(f'<div class="card">{tag("Clear", "good")} No warning signs found. A physical visit is still needed.</div>')

with t5:
    heading("Model results", "How the two models performed on the demo data.")
    cards = "".join(f'<div class="kpi"><span class="label">{n} error</span><b>Rs. {v:,.0f}</b></div>'
                    for n, v in price_scores.items())
    html(f'<div class="kpis">{cards}<div class="kpi"><span class="label">Sentiment accuracy</span><b>{senti_acc:.0%}</b></div></div>')
    st.info(f"Price model in use: {price_name}. Sentiment accuracy is measured on separate test reviews. "
            "These numbers come from demo data and do not show real-world performance.")

html('<div class="footer">Hostel Saathi · Prototype by Ayesha and Muhaddisa · Demo data, the hostels shown are not real</div>')
