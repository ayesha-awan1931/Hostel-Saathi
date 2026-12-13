"""AI components of Hostel Saathi."""
import numpy as np
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import OneHotEncoder

CAT = ["area", "room_type"]
NUM = ["ac", "wifi", "meals"]
# Universities around Hostel City (coordinates from Google Maps)
CAMPUSES = {"COMSATS University": (33.6524, 73.1570),
            "Iqra University (Chak Shahzad)": (33.6494, 73.1596),
            "Hamdard University": (33.6485, 73.1568),
            "Abasyn University": (33.6479, 73.1640),
            "Shifa Tameer-e-Millat University (Park Road)": (33.6520, 73.1546),
            "King Hamad University of Nursing (KHI-NUMS)": (33.6573, 73.1531),
            "FUUAST (Kuri campus)": (33.6794, 73.1950)}

# ---------- 1. Price checker ----------
def _price_model(est):
    enc = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT)], remainder="passthrough")
    return make_pipeline(enc, est)

def train_price(df):
    """Compare two models with 5-fold cross-validation and keep the better one."""
    X, y = df[CAT + NUM], df["rent"]
    options = {"Linear Regression": LinearRegression(),
               "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=0)}
    cv = KFold(5, shuffle=True, random_state=0)
    scores = {n: mean_absolute_error(y, cross_val_predict(_price_model(e), X, y, cv=cv))
              for n, e in options.items()}
    best = min(scores, key=scores.get)
    return _price_model(options[best]).fit(X, y), best, scores

def price_label(rent, expected):
    gap = (rent - expected) / expected
    if gap > .15:  return "High", gap
    if gap < -.30: return "Suspicious (too cheap)", gap
    if gap < -.15: return "Good deal", gap
    return "Fair", gap

# ---------- 2. Review analyzer ----------
def _sentiment_model():
    feats = make_union(TfidfVectorizer(ngram_range=(1, 2)),
                       TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)))
    return make_pipeline(feats, LogisticRegression(max_iter=1000, C=5))

def train_sentiment(phrases, test):
    """Train on phrases, measure accuracy on separately written test reviews."""
    model = _sentiment_model().fit(phrases["phrase"], phrases["label"])
    return model, accuracy_score(test["label"], model.predict(test["text"]))

ASPECT_WORDS = {"Food": ["food", "khana", "mess", "meal", "nashta"],
    "Cleanliness": ["clean", "saaf", "safai", "washroom", "dirty", "gand", "hygien"],
    "Noise": ["noise", "shor", "quiet", "loud", "sukoon", "khamosh", "peaceful", "hungama"],
    "Security": ["secur", "guard", "safe", "mehfooz", "chori", "dar "],
    "Management": ["owner", "warden", "staff", "malik", "wifi", "bijli", "water", "pani"]}

def aspects_of(text):
    t = text.lower() + " "
    return [a for a, words in ASPECT_WORDS.items() if any(w in t for w in words)]

def summarise(texts, model):
    pros, cons = {}, {}
    for t, p in zip(texts, model.predict(list(texts))):
        for a in aspects_of(t):
            d = pros if p == 1 else cons
            d[a] = d.get(a, 0) + 1
    return pros, cons

# ---------- 3. Recommendation ----------
def distance_km(lat, lon, campus):
    la, lo = map(np.radians, CAMPUSES[campus])
    lat, lon = np.radians(lat), np.radians(lon)
    a = np.sin((lat-la)/2)**2 + np.cos(la)*np.cos(lat)*np.sin((lon-lo)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

def safety_score(df):
    """Transparent formula (not AI) so that the score can be explained. Out of 10."""
    return 4*df["verified"] + 3*df["guard"] + 3*df["cctv"]

def recommend(df, reviews, model, gender, campus, budget, room, wants, top=5):
    d = df[(df.gender == gender) & (df.rent <= budget)].copy()
    if room != "Any": d = d[d.room_type == room]
    if d.empty: return d
    r = reviews.assign(p=model.predict(list(reviews.text))).groupby("hostel_id")["p"].mean()
    d["distance_km"] = distance_km(d.lat, d.lon, campus).round(1)
    d["positive_reviews"] = d.hostel_id.map(r).fillna(.5)
    d["safety"] = safety_score(d)
    pref = d[wants].mean(axis=1) if wants else 1.0
    d["match_%"] = (100*(.30*(1 - d.distance_km/d.distance_km.max().clip(.1)*.9)
                         + .25*(1 - d.rent/budget*.5) + .20*pref
                         + .15*d.positive_reviews + .10*d.safety/10)).round().astype(int)
    return d.sort_values("match_%", ascending=False).head(top)

# ---------- 4. Fake listing detection ----------
def photo_hash(file):
    """Average hash: survives resizing and light compression."""
    a = np.asarray(Image.open(file).convert("L").resize((16, 16)), dtype=float)
    return (a > a.mean()).flatten()

def same_photo(f1, f2, max_diff=12):
    return int((photo_hash(f1) != photo_hash(f2)).sum()) <= max_diff

def check_listing(rent, expected, contact, df):
    flags = []
    label, gap = price_label(rent, expected)
    if label.startswith("Suspicious"):
        flags.append(f"Rent is {abs(gap):.0%} below similar hostels")
    n = int((df.contact == contact.strip()).sum())
    if n: flags.append(f"Contact number already used by {n} listing(s)")
    return flags
