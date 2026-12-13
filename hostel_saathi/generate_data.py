"""Creates DEMO (synthetic) data. Replace the CSV files with real survey data."""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
# Only Hostel City (Park Road): (base rent in Rs., latitude, longitude)
AREAS = {"Hostel City": (13000, 33.6573, 73.1569)}
ROOM = {"Single": 8000, "Double": 2500, "Triple": 0, "Dorm": -2000}

rows = []
for i in range(1, 121):
    area = rng.choice(list(AREAS))
    base, lat, lon = AREAS[area]
    room = rng.choice(list(ROOM), p=[.2, .35, .3, .15])
    gender = rng.choice(["Girls", "Boys"])
    ac, wifi, meals = int(rng.random() < .4), int(rng.random() < .8), int(rng.random() < .6)
    guard, cctv = int(rng.random() < .7), int(rng.random() < .6)
    rent = base + ROOM[room] + 3000*ac + 800*wifi + 5000*meals + rng.normal(0, 1000)
    rows.append(dict(hostel_id=i, name=f"Demo Hostel {i}", area=area, gender=gender,
        room_type=room, ac=ac, wifi=wifi, meals=meals, guard=guard, cctv=cctv,
        verified=int(rng.random() < .7), rent=int(round(rent, -2)),
        lat=round(lat + rng.normal(0, .0015), 5), lon=round(lon + rng.normal(0, .0015), 5),
        contact=f"0300-{1000000+i}"))
pd.DataFrame(rows).to_csv("data/hostels.csv", index=False)

# Reviews: (aspect, label, text). label 1 = positive, 0 = negative
P = {
 "food": (["food is very good","khana bohat acha hai","mess food is tasty","khana ghar jaisa hai",
           "meals are fresh","nashta acha milta hai","food quality is excellent","khana mazay ka hota hai"],
          ["food is very bad","khana bilkul acha nahi","mess food is tasteless","khana bohat kharab hai",
           "meals are stale","nashta late aur thanda milta hai","food quality is poor","khana kha kar bimar ho gaye"]),
 "cleanliness": (["rooms are clean","safai bohat achi hai","washrooms are neat","kamray saaf hotay hain",
           "cleaning is done daily","hostel saaf suthra hai","very hygienic place","washroom saaf milta hai"],
          ["rooms are dirty","safai bilkul nahi hoti","washrooms are filthy","kamray gandy hotay hain",
           "no cleaning for weeks","hostel mein gandagi hai","very unhygienic place","washroom bohat ganda hai"]),
 "noise": (["environment is peaceful","mahol pur sukoon hai","quiet for study","parhai ke liye khamoshi hai",
           "no noise at night","raat ko sukoon hota hai"],
          ["too much noise","bohat shor hota hai","cannot study due to noise","shor ki wajah se parhai nahi hoti",
           "very loud at night","raat ko bohat hungama hota hai"]),
 "security": (["security is strong","security bohat achi hai","guard is always present","larkiyon ke liye mehfooz hai",
           "i feel safe here","yahan koi dar nahi lagta"],
          ["security is weak","security ka koi intezam nahi","guard is never there","yeh jagah mehfooz nahi",
           "i feel unsafe here","saman chori ho jata hai"]),
 "management": (["owner is cooperative","warden bohat achi hain","staff is helpful","malik har masla hal karta hai",
           "wifi and water never stop","bijli pani ka koi masla nahi"],
          ["owner is rude","warden ka rawaiya bura hai","staff never helps","malik advance wapas nahi karta",
           "wifi and water always stop","bijli pani ka bohat masla hai"]),
}
reviews = []
for h in range(1, 121):
    quality = rng.uniform(.2, .9)
    for _ in range(rng.integers(3, 9)):
        aspect = rng.choice(list(P))
        label = int(rng.random() < quality)
        text = rng.choice(P[aspect][0 if label else 1])
        text = rng.choice(["", "yahan ", "overall ", "honestly "]) + text + rng.choice(["", ".", " !", " hai na"])
        reviews.append(dict(hostel_id=h, aspect=aspect, label=label, text=text))
pd.DataFrame(reviews).to_csv("data/reviews.csv", index=False)

phrases = [dict(aspect=a, label=1-j, phrase=t) for a, pair in P.items() for j, l in enumerate(pair) for t in l]
pd.DataFrame(phrases).to_csv("data/phrases.csv", index=False)
print(len(rows), "hostels,", len(reviews), "reviews")

# ---------- extra training phrases (word combinations) ----------
subjects = ["food", "khana", "room", "kamra", "washroom", "security", "staff", "warden", "owner",
            "wifi", "mahol", "safai", "hostel", "water", "service", "management"]
good = ["good", "very good", "excellent", "clean", "helpful", "nice", "acha", "achi", "bohat acha",
        "zabardast", "behtareen", "saaf", "theek"]
bad = ["bad", "very bad", "poor", "dirty", "rude", "terrible", "kharab", "ganda", "gandi", "bura",
       "bekaar", "bohat bura", "ghatiya"]
extra = []
for s in subjects:
    for words, lab, neg_en, neg_ur in ((good, 1, "is not", "nahi"), (bad, 0, "is not", "nahi")):
        for w in rng.choice(words, 6, replace=False):
            extra.append((f"{s} is {w}", lab)); extra.append((f"{s} {w} hai", lab))
        for w in rng.choice(words, 3, replace=False):
            extra.append((f"{s} {neg_en} {w}", 1-lab)); extra.append((f"{s} {w} {neg_ur} hai", 1-lab))
ph = pd.concat([pd.DataFrame(phrases)[["phrase", "label"]], pd.DataFrame(extra, columns=["phrase", "label"])])
ph.drop_duplicates("phrase").to_csv("data/phrases.csv", index=False)
