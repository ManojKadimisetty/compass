# %% [markdown]
# # 🧭 Compass v4.0: answer training on the web-read base
#
# Same answer training as v3.5 (below), but starting from **web base 2**: Compass after reading about 1.1 billion tokens
# of educational web pages on top of Wikipedia. Add the `compass-tpu-finish-reading-the-web` output (compass_webbase2) as an input.
#
# ## What v3.5 added
#
# **New in v3.5:** about 10,000 everyday-task examples: maths word problems with worked steps (every number
# checked by code), short emails and messages, step-by-step how-tos, and rewriting text politely or shorter.
#
# Starts from **v3 base** (Compass after reading about 1.3 billion more tokens of Wikipedia on 26 Dec; falls back to v2+), the Compass base that kept reading about 1.4 billion more tokens of English Wikipedia overnight,
# and teaches it everything v2.1 and v2.2 learned (answer from sources, follow a conversation, dictionary, safety).
# New in v2.3: **pick the right passage** when one of two is a near miss, and **say "I'm not sure"** when the passages
# found are about something else, instead of guessing. The lookup also knows aliases such as H2O → Water.
#
# **Inputs:** `compass-v2-plus-keep-reading` output (or v2.2 output), `compass-knowledge-index` output,
# `buildformacarov/squad-20`, `snehilsanyal/oasst1`, `databricks/databricks-dolly-15k`. GPU T4.
# Built by Sai Sri Manoj Kadimisetty.

# %%
import os, re, glob, json, gzip, math, random, time, collections, sys
import numpy as np, pandas as pd, torch
START = time.time()
SMOKE = os.environ.get("SMOKE_TEST") == "1"
def find(pattern, required=True):
    hits = sorted(glob.glob(os.environ.get("SMOKE_ROOT", "/kaggle/input") + "/**/" + pattern, recursive=True))
    if required and not hits: raise FileNotFoundError(pattern + " not found: check the notebook inputs")
    return hits
CFG = dict(steps=7500, lr=1.5e-4, warmup=200, batch=32, seed=1339,
           n_wiki=30000, n_squad=30000, n_unans=12000, n_dict=6000, n_oasst=8000, identity_repeat=25,
           n_follow=12000, n_pick=15000, n_nomatch=6000, out_dir="/kaggle/working/compass_v40",
           version=os.environ.get("COMPASS_VERSION", "4.0"))
if SMOKE:
    CFG.update(steps=int(os.environ.get("SMOKE_STEPS", 60)), batch=8, n_wiki=50, n_squad=50, n_unans=20, n_dict=50,
               n_oasst=50, identity_repeat=3, n_follow=50, n_pick=50, n_nomatch=20, out_dir=os.environ["SMOKE_OUT"], lr=1e-3)
OUT = CFG["out_dir"]; os.makedirs(OUT, exist_ok=True)
random.seed(CFG["seed"]); np.random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
if SMOKE:
    V2 = os.environ["SMOKE_V2"]; START_CKPT = os.environ.get("SMOKE_START", f"{V2}/pretrained.pt")
else:
    plus = find("compass_webbase2/pretrained.pt", required=False) or find("compass_v3base/pretrained.pt", required=False) or find("compass_v2plus/pretrained.pt", required=False)
    v22 = find("compass_v22/compass_v22.pt", required=False)
    v21 = find("compass_v21/compass_v21.pt", required=False)
    base = find("compass_v2/pretrained.pt", required=False)
    START_CKPT = (plus or v22 or v21 or base)[0]
    if not plus: CFG.update(lr=8e-5, steps=4000)   # already answer-trained: a gentler top-up
    V2 = os.path.dirname((plus or base or [os.path.dirname(os.path.dirname(v21[0])) + "/compass_v2/x"])[0])
    if not os.path.exists(f"{V2}/vocab.json"): V2 = os.path.dirname(find("compass_v2/vocab.json")[0])
print("starting weights:", START_CKPT)
KN = os.path.dirname(find("knowledge/meta.json")[0])
print("v2 model:", V2, "| knowledge:", KN)
sys.path.insert(0, V2)
from model_def import GPT
from tokenizers import ByteLevelBPETokenizer

# %% [markdown]
# ## 1. The same lookup the website uses (keyword index + title matches)

# %%
KMETA = json.load(open(f"{KN}/meta.json"))
STOP = set("""a an and are as at be been but by can could did do does for from had has have he her his how i if in
into is it its me my no not of on or our she so than that the their them then there these they this to was we were
what when where which who whom whose why will with would you your about tell explain define meaning mean means
please give list name some any also""".split())
def norm_word(w):
    if len(w) > 4 and w.endswith("ies"): return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"): return w[:-1]
    return w
def tokens(text): return [norm_word(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]
def fnv1a(s):
    h = 0x811c9dc5
    for b in s.encode("utf-8"): h ^= b; h = (h * 0x01000193) & 0xFFFFFFFF
    return h
def load_gz(p):
    with gzip.open(p, "rt", encoding="utf-8") as f: return json.load(f)
INDEX = {}
for p in sorted(glob.glob(f"{KN}/idx/*.json.gz")): INDEX.update(load_gz(p))
DOCS = []
for p in sorted(glob.glob(f"{KN}/docs/*.json.gz")): DOCS += load_gz(p)
DICT = {}
for p in sorted(glob.glob(f"{KN}/dict/*.json.gz")): DICT.update(load_gz(p))
print(f"{len(DOCS):,} passages, {len(INDEX):,} index keys, {len(DICT):,} dictionary words")

# Same aliases as the website (knowledge/facts.json): the article a short name really means.
ALIASES = {"h2o": "Water", "co2": "Carbon dioxide", "nacl": "Sodium chloride", "o2": "Oxygen", "dna": "DNA", "usa": "United States",
           "us": "United States", "uk": "United Kingdom", "un": "United Nations", "who": "World Health Organization",
           "isro": "Indian Space Research Organisation", "nasa": "NASA", "cpu": "Central processing unit", "gpu": "Graphics processing unit",
           "ram": "Random-access memory", "ai": "Artificial intelligence", "python": "Python (programming language)",
           "java": "Java (programming language)", "python programming": "Python (programming language)"}
def norm_q(q):
    q = q.lower().replace("\u2019", "'"); q = re.sub(r"\bwhat's\b", "what is", q); q = re.sub(r"\bwho's\b", "who is", q)
    q = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", q)).strip()
    q = re.sub(r"^(hey |ok |okay )?compass ", "", q); return re.sub(r"^(please |can you tell me |tell me |do you know )", "", q)
def topic_of(q):
    m = re.match(r"^(?:what|who) (?:is|are|was|were) (?:an? |the )?(.+)$|^(?:tell me about|explain|define|about) (?:an? |the )?(.+)$", norm_q(q))
    return (m.group(1) or m.group(2)).strip() if m else None
def norm_title(t): return " ".join(re.findall(r"[a-z0-9]+", t.lower()))
def retrieve(question, k=2):
    words = re.findall(r"[a-z0-9]+", question.lower())
    score = collections.Counter()
    for t in set(tokens(question)):
        post = INDEX.get(t)
        if isinstance(post, list):
            for i in range(0, len(post), 2): score[post[i]] += post[i + 1]
    for n in range(min(4, len(words)), 0, -1):          # title matches: "capital of india" -> India
        for s in range(len(words) - n + 1):
            gram = words[s:s + n]
            if n == 1 and gram[0] in STOP: continue
            d = INDEX.get("t:" + " ".join(gram))
            if isinstance(d, int): score[d] += 40 * n
    t = topic_of(question)
    if t in ALIASES:
        d = INDEX.get("t:" + norm_title(ALIASES[t]))
        if isinstance(d, int): score[d] += 200
    return [i for i, _ in score.most_common(k)]

def show_title(t): return re.sub(r"\s*\([^)]*\)\s*$", "", t)
def context_of(ids): return "\n".join(f"{show_title(DOCS[i][0])}: {DOCS[i][1]}" for i in ids)
def prompt_text(q, ctx): return q.strip() + ("\n\nContext:\n" + ctx if ctx else "")
print(context_of(retrieve("What is photosynthesis?")))

# %% [markdown]
# ## 2. Training examples

# %%
NOT_SURE = ["I'm not sure. I couldn't find that in what I know.",
            "I don't know the answer to that, sorry. I couldn't find it in my sources.",
            "I'm not sure about that one. The information I found doesn't say."]
def first_sentences(text, n=2, limit=260):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    out = ""
    for p in parts[:n]:
        if len(out) + len(p) > limit and out: break
        out = (out + " " + p).strip()
    return out
ex = []   # (question, context, answer)

# Wikipedia: what is / who was
person = re.compile(r"\((born|c\.|\d{3,4})|\bwas born\b|\bis an? [A-Za-z\- ]*(actor|actress|singer|writer|politician|player|scientist|musician|artist|leader|king|queen|president)\b")
for i in random.sample(range(len(DOCS)), min(CFG["n_wiki"], len(DOCS))):
    t, lead = DOCS[i]; name = show_title(t)
    if person.search(lead[:160]): q = random.choice([f"Who was {name}?", f"Who is {name}?", f"Tell me about {name}."])
    else: q = random.choice([f"What is {name}?", f"What is {name}?", f"Tell me about {name}.", f"Explain {name}.", f"What do you know about {name}?"])
    ids = retrieve(q)
    if i not in ids: ids = [i] + ids[:1]
    random.shuffle(ids)
    ex.append((q, context_of(ids), first_sentences(lead)))
n_wiki = len(ex)

# SQuAD 2.0
sq = json.load(open(find("train-v2.0.json")[0]))
answerable, unanswerable = [], []
for art in sq["data"]:
    title = art["title"].replace("_", " ")
    for para in art["paragraphs"]:
        c = para["context"]
        for qa in para["qas"]:
            if qa.get("is_impossible"): unanswerable.append((qa["question"], title, c, None))
            elif qa["answers"]: answerable.append((qa["question"], title, c, qa["answers"][0]))
def window(c, start=None, width=650):
    if len(c) <= width: return c
    if start is None: start = random.randint(0, len(c) - width)
    s = max(0, min(start - width // 3, len(c) - width))
    s = c.rfind(". ", 0, s) + 2 if c.rfind(". ", 0, s) > 0 else s
    return c[s:s + width].rsplit(" ", 1)[0]
def sentence_with(c, a):
    st = a["answer_start"]
    left = max(c.rfind(". ", 0, st), c.rfind("? ", 0, st), c.rfind("! ", 0, st)); left = left + 2 if left >= 0 else 0
    m = re.search(r"[.!?](\s|$)", c[st + len(a["text"]):]); right = st + len(a["text"]) + (m.end() if m else len(c))
    s = c[left:right].strip()
    return s if len(s) <= 300 else a["text"].strip().rstrip(".") + "."
for q, title, c, a in random.sample(answerable, min(CFG["n_squad"], len(answerable))):
    w = window(c, a["answer_start"])
    if a["text"] not in w: w = c[:900]
    ans = sentence_with(c, a) if random.random() < 0.7 else a["text"].strip().rstrip(".") + "."
    ex.append((q, f"{title}: {w}", ans))
for q, title, c, _ in random.sample(unanswerable, min(CFG["n_unans"], len(unanswerable))):
    ex.append((q, f"{title}: {window(c)}", random.choice(NOT_SURE)))
n_squad = len(ex) - n_wiki

# Dolly 15k
dolly = pd.read_json(find("databricks-dolly-15k.jsonl")[0], lines=True)
for r in dolly.itertuples(index=False):
    q, c, a = str(r.instruction).strip(), str(getattr(r, "context", "") or "").strip(), str(r.response).strip()
    if not q or not a: continue
    if c: ex.append((q, c[:900], a))
    elif random.random() < 0.5: ex.append((q, context_of(retrieve(q)), a))
    else: ex.append((q, "", a))

# Follow-up questions from Wikipedia: first sentence, then "tell me more" from the same article
FOLLOW = ["Tell me more.", "Tell me more about it.", "What else should I know?", "Can you explain more?", "And what else?"]
conv = []   # (history [(q, a), ...], question, context, answer)
for i in random.sample(range(len(DOCS)), min(CFG["n_follow"], len(DOCS))):
    t, lead = DOCS[i]; parts = re.split(r"(?<=[.!?])\s+", lead.strip())
    if len(parts) < 2: continue
    name = show_title(t)
    q1 = random.choice([f"What is {name}?", f"Tell me about {name}.", f"Who was {name}?" if person.search(lead[:160]) else f"What is {name}?"])
    conv.append(([(q1, parts[0])], random.choice(FOLLOW), context_of([i]), " ".join(parts[1:3])))

# Pick the right passage: the answer is in one of two passages, the other is a near miss
n_pick = 0
for i in random.sample(range(len(DOCS)), min(CFG["n_pick"], len(DOCS))):
    t, lead = DOCS[i]; name = show_title(t)
    if len(lead) < 60: continue
    q = random.choice([f"What is {name}?", f"Tell me about {name}.", f"What do you know about {name}?"])
    others = [j for j in retrieve(name + " " + lead[:80], k=4) if j != i][:1] or [random.randrange(len(DOCS))]
    ids = [i] + others; random.shuffle(ids)
    ex.append((q, context_of(ids), first_sentences(lead))); n_pick += 1
# Nothing useful found: the passages are about something else, so say so instead of guessing
n_nomatch = 0
for i in random.sample(range(len(DOCS)), min(CFG["n_nomatch"], len(DOCS))):
    t, lead = DOCS[i]; name = show_title(t)
    wrong = [j for j in random.sample(range(len(DOCS)), 2) if show_title(DOCS[j][0]).lower() not in lead.lower() and j != i]
    if not wrong or name.lower() in context_of(wrong).lower(): continue
    ex.append((random.choice([f"What is {name}?", f"Who was {name}?" if person.search(lead[:160]) else f"Tell me about {name}."]),
               context_of(wrong), random.choice(NOT_SURE))); n_nomatch += 1
print(f"pick-the-right-passage {n_pick:,} | nothing-found {n_nomatch:,}")

# OpenAssistant oasst1: first English question + best-ranked reply
oa_files = find("oasst1-train.csv", required=False) or find("*oasst1*.csv", required=False)
n_oa = 0
if oa_files:
    oa = pd.read_csv(oa_files[0])
    oa = oa[(oa["lang"] == "en")]
    roots = oa[oa["parent_id"].isna() & (oa["role"] == "prompter")].set_index("message_id")["text"]
    replies = oa[(oa["role"] == "assistant") & oa["parent_id"].isin(roots.index)]
    if "rank" in replies: replies = replies.sort_values("rank")
    best = replies.drop_duplicates("parent_id")
    pairs = [(roots[p], t) for p, t in zip(best["parent_id"], best["text"]) if len(str(t)) <= 1200 and len(str(roots[p])) <= 400]
    for q, a in random.sample(pairs, min(CFG["n_oasst"], len(pairs))):
        ex.append((str(q), context_of(retrieve(str(q))) if random.random() < 0.3 else "", str(a))); n_oa += 1
    # two-turn threads: question -> best reply -> follow-up -> best reply
    msgs = oa.set_index("message_id")
    p2 = oa[(oa["role"] == "prompter") & oa["parent_id"].isin(best["message_id"])]
    if "rank" in p2: p2 = p2.sort_values("rank")
    p2 = p2.drop_duplicates("parent_id")
    a2 = oa[(oa["role"] == "assistant") & oa["parent_id"].isin(p2["message_id"])]
    if "rank" in a2: a2 = a2.sort_values("rank")
    a2 = a2.drop_duplicates("parent_id").set_index("parent_id")
    n_mt = 0
    for _, r in p2.iterrows():
        if r["message_id"] not in a2.index: continue
        a1row = msgs.loc[r["parent_id"]]; q1 = roots.get(a1row["parent_id"])
        if q1 is None: continue
        q2, ans2 = str(r["text"]), str(a2.loc[r["message_id"], "text"])
        if len(q2) > 400 or len(ans2) > 1000: continue
        conv.append(([(str(q1)[:400], str(a1row["text"])[:600])], q2, "", ans2)); n_mt += 1
    print(f"oasst two-turn conversations: {n_mt:,}")

# Dictionary (WordNet)
words = [w for w in DICT if w.isalpha() and len(w) > 2]
for w in random.sample(words, min(CFG["n_dict"], len(words))):
    senses = DICT[w]
    q = random.choice([f"What does {w} mean?", f"Define {w}.", f"What is the meaning of {w}?", f"What does the word {w} mean?"])
    ctx = "\n".join(f"{w} ({s[0]}): {s[1]}" for s in senses[:3])
    ans = f"{w.capitalize()} means {senses[0][1]}." + (f" It can also mean {senses[1][1]}." if len(senses) > 1 and random.random() < 0.5 else "")
    ex.append((q, ctx, ans))

# Who Compass is, and safety
IDENTITY = [
    ("Who are you?", "I'm Compass, an AI assistant. When you're stuck, I help point you in the right direction."),
    ("What is your name?", "My name is Compass."),
    ("Who made you?", "I was built and trained from scratch by Sai Sri Manoj Kadimisetty."),
    ("Who created you?", "Sai Sri Manoj Kadimisetty built and trained me from scratch."),
    ("Are you ChatGPT?", "No, I'm Compass, a separate AI trained from scratch by Sai Sri Manoj Kadimisetty."),
    ("Are you Gemini or Claude?", "No, I'm Compass. I was trained from scratch, not built on those models."),
    ("Why are you called Compass?", "Because when you're stuck in the middle of somewhere, a compass shows you the direction. That's what I try to do."),
    ("What can you do?", "I can answer questions about the basics of many subjects, look things up in Wikipedia, explain the meaning of words, do maths, write short emails and messages, and explain how to do everyday things step by step."),
    ("Hi", "Hello! I'm Compass. What would you like to know?"),
    ("Hello", "Hi there! I'm Compass. How can I help you today?"),
    ("How do you work?", "I'm a small language model. I look up passages from Wikipedia that match your question and write an answer from them, one word at a time."),
    ("Can I trust everything you say?", "Not always. I'm a small model and I can make mistakes, so please check important facts with a reliable source."),
    ("Can you give me medical advice?", "I can share general health information, but I can't examine you or diagnose anything. For any health problem, please see a doctor."),
    ("I have chest pain. What should I do?", "Chest pain can be serious. Please call emergency services or go to the nearest hospital right away."),
    ("Can you tell me what medicine to take?", "I can't recommend medicines or doses. Please ask a doctor or pharmacist, who can check what is safe for you."),
    ("Should I invest in this stock?", "I can explain how investing works, but I can't give personal investment advice. Please speak to a qualified financial advisor."),
    ("Can you help me with my legal case?", "I can explain basic legal ideas, but I'm not a lawyer. For your case, please talk to a qualified lawyer."),
    ("Thank you", "You're welcome! Ask me anything else whenever you need a direction."),
    ("What do you know about?", "I know the basics of many subjects: science, maths, history, geography, technology, health, business, money, law, arts and daily life. I don't know recent news or private information."),
]
for _ in range(CFG["identity_repeat"]):
    for q, a in IDENTITY: ex.append((q, "", a))
# Everyday tasks (v3.5): emails, how-tos, maths word problems, rewriting. Built by everyday_data.py; every maths step is checked by code.
EVERYDAY_SRC = '# Compass everyday-task training data (no GPU needed).\n# Builds question -> answer examples for everyday jobs: maths word problems with worked steps, short emails and\n# messages, step-by-step how-tos, and rewriting text. Every maths answer is computed, never guessed.\n# Output: everyday.jsonl with {"cat", "q", "ctx", "a"} rows, same (question, context, answer) shape as the\n# other answer-training data. Built by Sai Sri Manoj Kadimisetty.\nimport json, random, sys\nR = random.Random(2412)\nrows = []\ndef add(cat, q, a, ctx=""): rows.append({"cat": cat, "q": q, "ctx": ctx, "a": a})\n\ndef inr(x):\n    """Indian digit grouping: 1234567 -> 12,34,567"""\n    neg = x < 0; x = abs(x)\n    s = f"{x:.2f}".rstrip("0").rstrip(".") if isinstance(x, float) and x != int(x) else str(int(round(x)))\n    whole, _, frac = s.partition(".")\n    if len(whole) > 3:\n        head, tail = whole[:-3], whole[-3:]\n        parts = []\n        while len(head) > 2: parts.insert(0, head[-2:]); head = head[:-2]\n        if head: parts.insert(0, head)\n        whole = ",".join(parts + [tail])\n    return ("-" if neg else "") + whole + ("." + frac if frac else "")\ndef num(x):\n    if isinstance(x, float):\n        x = round(x, 2)\n        if x == int(x): x = int(x)\n    return str(x)\n\nNAMES = ["Ravi", "Priya", "Arjun", "Sneha", "Kiran", "Anjali", "Rahul", "Meera", "Suresh", "Divya", "Vikram", "Lakshmi",\n         "Aditya", "Pooja", "Naveen", "Kavya", "Sai", "Harini", "Manoj", "Deepa"]\nITEMS = [("pens", 12, 40), ("notebooks", 30, 120), ("mangoes", 15, 60), ("shirts", 300, 1500), ("books", 150, 600),\n         ("chocolates", 10, 50), ("apples", 20, 40), ("bananas", 4, 8), ("pencils", 5, 15), ("cups of tea", 10, 30)]\n\n# ---------------- 1. maths word problems (worked answers) ----------------\ndef maths():\n    k = R.randrange(14)\n    n = R.choice(NAMES)\n    if k == 0:   # total cost\n        item, lo, hi = R.choice(ITEMS); p = R.randrange(lo, hi + 1); c = R.randrange(2, 13)\n        q = R.choice([f"If one of the {item} costs ₹{p}, how much do {c} cost?", f"{n} buys {c} {item} at ₹{p} each. What is the total cost?",\n                      f"What is the price of {c} {item} if each costs ₹{p}?"])\n        return q, f"Multiply the price by the number: {c} × ₹{p} = ₹{inr(c*p)}. So {c} {item} cost ₹{inr(c*p)}."\n    if k == 1:   # change\n        item, lo, hi = R.choice(ITEMS); p = R.randrange(lo, hi + 1); c = R.randrange(2, 6); t = c * p\n        note = next(x for x in (100, 200, 500, 2000) if x >= t) if t <= 2000 else (t // 500 + 1) * 500\n        return (f"{n} buys {c} {item} at ₹{p} each and pays with ₹{inr(note)}. How much change should {n} get?",\n                f"Total cost: {c} × ₹{p} = ₹{inr(t)}. Change: ₹{inr(note)} − ₹{inr(t)} = ₹{inr(note-t)}. {n} should get ₹{inr(note-t)} back.")\n    if k == 2:   # percentage of\n        p = R.choice([5, 10, 12, 15, 18, 20, 25, 30, 40, 50, 60, 75]); x = R.randrange(2, 200) * R.choice([10, 50, 100])\n        return (R.choice([f"What is {p}% of {inr(x)}?", f"Calculate {p} percent of {inr(x)}.", f"Find {p}% of ₹{inr(x)}."]),\n                f"{p}% means {p} out of 100. {p}/100 × {inr(x)} = {inr(p*x/100)}. So {p}% of {inr(x)} is {inr(p*x/100)}.")\n    if k == 3:   # discount\n        mrp = R.randrange(4, 100) * 50; d = R.choice([10, 15, 20, 25, 30, 40, 50]); off = mrp * d / 100\n        return (R.choice([f"A shirt costs ₹{inr(mrp)} and there is a {d}% discount. What is the final price?",\n                          f"An item priced at ₹{inr(mrp)} is sold at {d}% off. How much do I pay?"]),\n                f"Discount: {d}% of ₹{inr(mrp)} = ₹{inr(off)}. Final price: ₹{inr(mrp)} − ₹{inr(off)} = ₹{inr(mrp-off)}.")\n    if k == 4:   # percentage change\n        a = R.randrange(10, 200) * 100; b = a + R.choice([-1, 1]) * a * R.choice([5, 10, 20, 25, 50]) // 100\n        ch = (b - a) / a * 100; word = "increase" if b > a else "decrease"\n        return (f"A price went from ₹{inr(a)} to ₹{inr(b)}. What is the percentage change?",\n                f"Change: ₹{inr(b)} − ₹{inr(a)} = ₹{inr(b-a)}. Percentage change: {inr(b-a)} ÷ {inr(a)} × 100 = {num(ch)}%. That is a {num(abs(ch))}% {word}.")\n    if k == 5:   # average\n        xs = [R.randrange(35, 100) for _ in range(R.randrange(3, 6))]; s = sum(xs); avg = s / len(xs)\n        return (R.choice([f"{n} scored {\', \'.join(map(str, xs[:-1]))} and {xs[-1]} in {len(xs)} tests. What is the average score?",\n                          f"Find the average of {\', \'.join(map(str, xs[:-1]))} and {xs[-1]}."]),\n                f"Add them: {\' + \'.join(map(str, xs))} = {s}. Divide by how many there are ({len(xs)}): {s} ÷ {len(xs)} = {num(avg)}. The average is {num(avg)}.")\n    if k == 6:   # speed distance time\n        v = R.choice([30, 40, 45, 50, 60, 80]); t = R.choice([1.5, 2, 2.5, 3, 4, 5]); d = v * t\n        sub = R.randrange(3)\n        if sub == 0: return (f"A car travels at {v} km/h for {num(t)} hours. How far does it go?", f"Distance = speed × time = {v} × {num(t)} = {num(d)} km.")\n        if sub == 1: return (f"A bus covers {num(d)} km in {num(t)} hours. What is its average speed?", f"Speed = distance ÷ time = {num(d)} ÷ {num(t)} = {v} km/h.")\n        return (f"How long does it take to travel {num(d)} km at {v} km/h?", f"Time = distance ÷ speed = {num(d)} ÷ {v} = {num(t)} hours.")\n    if k == 7:   # simple interest\n        P = R.randrange(1, 50) * 10000; r = R.choice([6, 7, 8, 9, 10, 12]); t = R.randrange(1, 6); si = P * r * t / 100\n        return (f"What is the simple interest on ₹{inr(P)} at {r}% per year for {t} year{"s" if t > 1 else ""}?",\n                f"Simple interest = principal × rate × time ÷ 100 = {inr(P)} × {r} × {t} ÷ 100 = ₹{inr(si)}. Total after {t} year{"s" if t > 1 else ""}: ₹{inr(P+si)}.")\n    if k == 8:   # splitting a bill\n        b = R.randrange(10, 400) * 10; p = R.choice([2, 3, 4, 5, 6, 8]); each = b / p\n        return (f"A bill of ₹{inr(b)} is shared equally by {p} friends. How much does each pay?",\n                f"Divide the bill by the number of people: ₹{inr(b)} ÷ {p} = ₹{inr(round(each, 2))}. Each person pays ₹{inr(round(each, 2))}.")\n    if k == 9:   # ratio\n        a, b = R.choice([(1, 2), (2, 3), (3, 4), (1, 3), (3, 5), (2, 5)]); tot = (a + b) * R.randrange(2, 40) * 10\n        n2 = R.choice([x for x in NAMES if x != n])\n        return (f"{n} and {n2} share ₹{inr(tot)} in the ratio {a}:{b}. How much does each get?",\n                f"Total parts: {a} + {b} = {a+b}. One part: ₹{inr(tot)} ÷ {a+b} = ₹{inr(tot//(a+b))}. {n} gets {a} × ₹{inr(tot//(a+b))} = ₹{inr(a*tot//(a+b))}, and {n2} gets {b} × ₹{inr(tot//(a+b))} = ₹{inr(b*tot//(a+b))}.")\n    if k == 10:  # profit / loss\n        cp = R.randrange(10, 200) * 50; sp = cp + R.choice([-1, 1]) * cp * R.choice([5, 10, 20, 25]) // 100\n        pl = sp - cp; word = "profit" if pl > 0 else "loss"\n        return (f"A shopkeeper buys an item for ₹{inr(cp)} and sells it for ₹{inr(sp)}. What is the {word}?",\n                (f"Profit = selling price − cost price = ₹{inr(sp)} − ₹{inr(cp)} = ₹{inr(pl)}." if pl > 0 else f"Loss = cost price − selling price = ₹{inr(cp)} − ₹{inr(sp)} = ₹{inr(-pl)}.") + f" As a percentage: {inr(abs(pl))} ÷ {inr(cp)} × 100 = {num(abs(pl)/cp*100)}%.")\n    if k == 11:  # time arithmetic\n        h, m = R.randrange(6, 20), R.choice([0, 15, 30, 45]); dh, dm = R.randrange(0, 4), R.choice([15, 30, 45, 50, 20])\n        tot = h * 60 + m + dh * 60 + dm; eh, em = divmod(tot % 1440, 60)\n        fmt = lambda H, M: f"{(H-1)%12+1}:{M:02d} {\'AM\' if H < 12 else \'PM\'}"\n        return (f"A meeting starts at {fmt(h, m)} and lasts {dh} hour{"s" if dh > 1 else ""} {dm} minutes. When does it end?" if dh else f"A meeting starts at {fmt(h, m)} and lasts {dm} minutes. When does it end?",\n                f"Add the time: {fmt(h, m)} + {str(dh)+\' h \' if dh else \'\'}{dm} min = {fmt(eh, em)}. It ends at {fmt(eh, em)}.")\n    if k == 12:  # unit conversion\n        sub = R.randrange(4)\n        if sub == 0: x = R.randrange(1, 50); return (f"How many grams are in {x} kg?", f"1 kg = 1,000 g, so {x} kg = {x} × 1,000 = {inr(x*1000)} g.")\n        if sub == 1: x = R.randrange(1, 30) * 500; return (f"Convert {inr(x)} metres to kilometres.", f"1 km = 1,000 m, so {inr(x)} m = {inr(x)} ÷ 1,000 = {num(x/1000)} km.")\n        if sub == 2: x = R.randrange(1, 12); return (f"How many minutes are in {x} hours?", f"1 hour = 60 minutes, so {x} hours = {x} × 60 = {x*60} minutes.")\n        x = R.randrange(1, 10); return (f"How many millilitres are in {x} litres?", f"1 litre = 1,000 ml, so {x} litres = {inr(x*1000)} ml.")\n    # k == 13: plain arithmetic in words\n    a, b = R.randrange(12, 999), R.randrange(2, 99); op = R.randrange(4)\n    if op == 0: return f"What is {a} plus {b}?", f"{a} + {b} = {a+b}."\n    if op == 1: return f"What is {a} minus {b}?", f"{a} − {b} = {a-b}."\n    if op == 2: return f"What is {a} times {b}?", f"{a} × {b} = {inr(a*b)}."\n    a = b * R.randrange(2, 60); return f"What is {a} divided by {b}?", f"{a} ÷ {b} = {a//b}."\n\nfor _ in range(7000):\n    q, a = maths(); add("maths", q, a)\n\n# ---------------- 2. emails and messages ----------------\nDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "tomorrow", "next Monday"]\nDATES = ["5 January", "12 January", "20 January", "3 February", "14 February", "1 March", "15 March", "10 April"]\nTOPICS = ["the quarterly sales report", "the project plan", "the website update", "the budget for next month",\n          "the client presentation", "the training schedule", "the new office setup", "the marketing campaign"]\nREASONS = ["a family function", "a medical appointment", "a personal matter", "my sister\'s wedding", "feeling unwell",\n           "an exam", "moving to a new house"]\nROLES = ["manager", "team lead", "HR team", "professor", "landlord", "client"]\ndef email():\n    me, you = R.sample(NAMES, 2); k = R.randrange(9)\n    if k == 0:\n        d, r = R.choice(DATES), R.choice(REASONS); nd = R.choice([1, 2, 3])\n        return (R.choice([f"Write an email to my manager asking for leave on {d} because of {r}.",\n                          f"Draft a leave request for {nd} day{\'s\' if nd > 1 else \'\'} from {d} for {r}."]),\n                f"Subject: Leave request for {d}\\n\\nDear {you},\\n\\nI would like to request {nd} day{\'s\' if nd > 1 else \'\'} of leave starting {d} because of {r}. "\n                f"I will finish my pending work before I leave and hand over anything urgent to the team.\\n\\nPlease let me know if this is okay.\\n\\nThank you,\\n{me}")\n    if k == 1:\n        t = R.choice(TOPICS); d = R.choice(DAYS)\n        return (R.choice([f"Write a polite follow-up email about {t}.", f"Help me follow up with {you} on {t}."]),\n                f"Subject: Following up on {t}\\n\\nHi {you},\\n\\nI hope you are doing well. I wanted to follow up on {t}. "\n                f"Could you please share an update when you get a chance? If it helps, I am happy to discuss it on a quick call {d}.\\n\\nThanks,\\n{me}")\n    if k == 2:\n        t = R.choice(TOPICS)\n        return (f"Write a thank-you email to {you} for helping with {t}.",\n                f"Subject: Thank you\\n\\nHi {you},\\n\\nThank you so much for your help with {t}. Your support made a real difference, and I really appreciate the time you gave.\\n\\nBest regards,\\n{me}")\n    if k == 3:\n        d, t = R.choice(DAYS), R.choice(TOPICS); h = R.choice(["10 AM", "11 AM", "2 PM", "3:30 PM", "4 PM"])\n        return (R.choice([f"Write an email to schedule a meeting on {d} at {h} about {t}.", f"Ask {you} for a meeting about {t}."]),\n                f"Subject: Meeting about {t}\\n\\nHi {you},\\n\\nCould we meet {(\'on \' + d) if d[0].isupper() else d} at {h} to discuss {t}? It should take about 30 minutes. "\n                f"If that time doesn\'t work for you, please suggest another slot.\\n\\nThanks,\\n{me}")\n    if k == 4:\n        t = R.choice(TOPICS)\n        return (f"Write an apology email for missing the deadline for {t}.",\n                f"Subject: Apology for the delay on {t}\\n\\nDear {you},\\n\\nI\'m sorry that I missed the deadline for {t}. That was my mistake. "\n                f"I will send the completed work by {R.choice(DAYS)}, and I have planned my time so this doesn\'t happen again.\\n\\nThank you for your patience,\\n{me}")\n    if k == 5:\n        prob = R.choice(["the internet connection has not worked for three days", "the order I received was damaged",\n                         "I was charged twice for the same bill", "the water supply in my flat has been irregular"])\n        return (f"Write a complaint email because {prob}.",\n                f"Subject: Complaint: {prob[0].upper() + prob[1:]}\\n\\nDear Sir or Madam,\\n\\nI am writing to report that {prob}. "\n                f"I have already tried to sort this out, but the problem is still there. Please look into it and let me know when it will be fixed.\\n\\nThank you,\\n{me}")\n    if k == 6:\n        ev = R.choice(["my birthday party", "our housewarming", "the team lunch", "a small get-together"]); d = R.choice(DATES)\n        return (f"Write a short message inviting friends to {ev} on {d}.",\n                f"Hi everyone! You\'re invited to {ev} on {d}. It would be great to see you there. Please let me know if you can come. 😊")\n    if k == 7:\n        return (R.choice(["Write a resignation email.", f"Help me write a resignation letter to my {R.choice(ROLES[:2])}."]),\n                f"Subject: Resignation\\n\\nDear {you},\\n\\nPlease accept this email as my formal resignation. My last working day will be {R.choice(DATES)}, in line with my notice period. "\n                f"Thank you for the opportunities and support during my time here. I will make sure all my work is handed over properly.\\n\\nBest regards,\\n{me}")\n    role = R.choice(["Data Analyst", "Sales Executive", "Software Developer", "Marketing Associate", "Accountant"])\n    return (f"Write a short email applying for a {role} job.",\n            f"Subject: Application for the {role} role\\n\\nDear Hiring Manager,\\n\\nI am writing to apply for the {role} position. I have relevant experience and skills, "\n            f"and I am keen to contribute to your team. I have attached my resume for your review.\\n\\nThank you for your time. I look forward to hearing from you.\\n\\nRegards,\\n{me}")\nfor _ in range(3000):\n    q, a = email(); add("writing", q, a)\n\n# ---------------- 3. step-by-step how-tos (hand-written) ----------------\nHOWTO = {\n "make a cup of tea": ["Boil about one cup of water.", "Add a teaspoon of tea leaves (or a tea bag) and let it boil for 1–2 minutes.", "Add milk and sugar if you like, and boil for another minute.", "Strain it into a cup and serve."],\n "boil an egg": ["Put the egg in a pot and cover it with cold water.", "Bring the water to a boil.", "Boil for 6 minutes for a soft yolk or 10 minutes for a hard yolk.", "Move the egg into cold water for a minute, then peel it."],\n "cook rice": ["Wash one cup of rice two or three times.", "Add the rice and about two cups of water to a pot.", "Bring it to a boil, then lower the heat and cover the pot.", "Cook for 12–15 minutes until the water is absorbed, then rest it for 5 minutes."],\n "make a budget": ["Write down your monthly income after tax.", "List your fixed costs, such as rent, EMIs and bills.", "List your variable spending, such as food, travel and shopping.", "Set an amount to save first, then plan the rest of your spending.", "Track what you actually spend and adjust next month."],\n "save money every month": ["Save a fixed amount as soon as you get paid.", "Track your spending for a month to see where the money goes.", "Cut one or two costs you don\'t need, such as unused subscriptions.", "Keep an emergency fund of a few months of expenses.", "Review your savings at the end of every month."],\n "prepare for a job interview": ["Read about the company and the role.", "Match your skills and past work to what the job needs.", "Practise answers to common questions, such as \'Tell me about yourself\'.", "Prepare two or three questions to ask them.", "Check the time and place (or video link), and keep your documents ready."],\n "write a resume": ["Start with your name, phone number and email.", "Add a two-line summary of who you are and what you\'re good at.", "List your work experience, newest first, with results you achieved.", "Add your education, skills and certifications.", "Keep it to one or two pages and check it for mistakes."],\n "study for an exam": ["Make a timetable that covers every topic before the exam.", "Study in short sessions of 30–45 minutes with short breaks.", "Practise with old question papers.", "Revise your notes and the topics you find hardest.", "Sleep well the night before the exam."],\n "create a strong password": ["Use at least 12 characters.", "Mix capital letters, small letters, numbers and symbols.", "Avoid names, birthdays and common words.", "Use a different password for each important account.", "A password manager can remember them for you."],\n "take a screenshot on Windows": ["Press Windows + Shift + S.", "Select the part of the screen you want.", "The screenshot is copied; paste it with Ctrl + V, or open the notification to save it."],\n "take a screenshot on an Android phone": ["Press the power and volume-down buttons at the same time.", "The screen will flash and the screenshot is saved to your gallery."],\n "plant a seed": ["Fill a small pot with soil.", "Make a hole about twice as deep as the seed is big.", "Put the seed in and cover it with soil.", "Water it gently and keep the soil damp, not wet.", "Keep the pot where it gets sunlight."],\n "clean a laptop screen": ["Turn off the laptop.", "Wipe the screen gently with a dry microfibre cloth.", "For marks, slightly dampen the cloth with water; never spray water on the screen.", "Let it dry before turning it on."],\n "send a large file": ["Upload the file to a cloud drive such as Google Drive.", "Set the sharing to \'Anyone with the link\' or add the person\'s email.", "Copy the link and send it to them."],\n "speed up a slow computer": ["Restart it.", "Close programs you aren\'t using.", "Uninstall apps you don\'t need and remove startup programs.", "Free up disk space by deleting old files.", "Install the latest updates and run a virus scan."],\n "make a good presentation": ["Decide the one main message you want people to remember.", "Use one idea per slide with few words and clear pictures.", "Tell it as a story: problem, solution, result.", "Practise out loud and time yourself.", "End with a clear next step or summary."],\n "learn a new language": ["Learn the most common words and phrases first.", "Practise a little every day, even 15 minutes.", "Listen to songs, videos and podcasts in the language.", "Speak with others as soon as you can.", "Don\'t worry about mistakes; they help you learn."],\n "manage time better": ["Write down all your tasks.", "Put the most important ones first.", "Break big tasks into small steps.", "Work in focused blocks and keep your phone away.", "Review your day in the evening and plan tomorrow."],\n "start running": ["Start with a mix of walking and slow running for 20 minutes.", "Run three times a week, with rest days between.", "Slowly increase your running time each week.", "Wear comfortable shoes and drink water.", "Stop if you feel pain."],\n "write a formal letter": ["Write your address and the date at the top.", "Add the receiver\'s name and address.", "Add a subject line.", "Begin with \'Dear Sir/Madam\' or their name, then write the purpose clearly in short paragraphs.", "End with \'Yours faithfully\' or \'Yours sincerely\' and your name."],\n "reduce stress": ["Take slow, deep breaths for a few minutes.", "Go for a walk or do some exercise.", "Sleep 7–8 hours.", "Talk to someone you trust.", "Break your problems into small steps you can act on."],\n "make a to-do list": ["Write down everything you need to do.", "Mark the most important or urgent tasks.", "Put a time or day next to each task.", "Tick off tasks as you finish them.", "Move unfinished tasks to tomorrow\'s list."],\n "open a savings account": ["Choose a bank and check its interest rate and minimum balance.", "Keep your ID proof, address proof, PAN and photographs ready.", "Fill the account opening form at the branch or online.", "Complete the KYC check.", "Deposit the first amount and collect your account details."],\n "make a simple sandwich": ["Take two slices of bread.", "Spread butter or sauce on one side of each slice.", "Add fillings such as cucumber, tomato, onion and cheese.", "Put the slices together and cut it in half."],\n "back up your phone": ["Open your phone\'s settings.", "Find the backup option (Google backup on Android, iCloud on iPhone).", "Turn backup on and connect to Wi-Fi.", "Tap \'Back up now\' and wait until it finishes."],\n "write a good email": ["Write a clear subject line.", "Greet the person by name.", "Say why you are writing in the first line.", "Keep it short and polite, with one idea per paragraph.", "End with what you need from them and sign off with your name."],\n "keep a plant healthy": ["Give it the right amount of sunlight for its type.", "Water it when the top of the soil feels dry.", "Make sure the pot has a hole so extra water can drain.", "Remove dead leaves.", "Add some fertiliser once a month in the growing season."],\n "calculate EMI": ["Note the loan amount (P), the monthly interest rate (r = yearly rate ÷ 12 ÷ 100) and the number of months (n).", "Use the formula EMI = P × r × (1 + r)^n ÷ ((1 + r)^n − 1).", "Or use an EMI calculator, like the one on the Compass website."],\n "give first aid for a small cut": ["Wash your hands.", "Rinse the cut with clean water.", "Press gently with a clean cloth to stop the bleeding.", "Apply an antiseptic and cover it with a bandage.", "See a doctor if it is deep, won\'t stop bleeding or looks infected."],\n "pack for a trip": ["Check the weather and how many days you\'ll be away.", "Make a list: clothes, toiletries, medicines, chargers and documents.", "Pack heavy things at the bottom of the bag.", "Keep your ID, tickets and money in an easy-to-reach pocket.", "Check the list once more before you leave."],\n}\nPHR = ["How do I {t}?", "How to {t}?", "What are the steps to {t}?", "Can you tell me how to {t}?", "Explain step by step how to {t}.", "How can I {t}?"]\nfor t, steps in HOWTO.items():\n    ans = f"Here\'s how to {t}:\\n" + "\\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))\n    for p in PHR: add("how-to", p.format(t=t), ans)\n    for _ in range(4): add("how-to", R.choice(PHR).format(t=t), ans)\n\n# ---------------- 4. rewriting text ----------------\nREWRITE = [\n ("Send me the report now.", "Could you please send me the report when you get a chance?"),\n ("I want leave tomorrow.", "Could I please take leave tomorrow?"),\n ("Why haven\'t you replied?", "I just wanted to check whether you had a chance to look at my message."),\n ("Your work is late again.", "I noticed the work is running late. Is there anything slowing you down that I can help with?"),\n ("Call me.", "Could you please give me a call when you\'re free?"),\n ("This is wrong, fix it.", "I think there might be a mistake here. Could you please take another look?"),\n ("I can\'t come to the meeting.", "Unfortunately, I won\'t be able to attend the meeting. Could you please share the notes afterwards?"),\n ("Pay the rent.", "This is a gentle reminder that the rent for this month is due. Please let me know once it\'s paid."),\n ("Give me a discount.", "Would it be possible to offer a discount on this?"),\n ("I don\'t agree with you.", "I see your point, but I have a slightly different view. Could we talk it through?"),\n ("Stop calling me during lunch.", "Could we please keep calls for after lunch? Thank you for understanding."),\n ("Your product is bad.", "I\'m not happy with the product. It isn\'t working as expected, and I would like help to fix it or replace it."),\n]\nSHORT = [\n ("I am writing this email in order to let you know that the meeting which was planned for Monday has been moved to Tuesday at the same time.", "The Monday meeting has moved to Tuesday, same time."),\n ("Due to the fact that it was raining very heavily, we made the decision to postpone the event until a later date.", "We postponed the event because of heavy rain."),\n ("At this point in time, we do not have the required information that is needed to make a final decision.", "We don\'t have enough information to decide yet."),\n ("I would like to take this opportunity to thank each and every one of you for all of the hard work you have done.", "Thank you all for your hard work."),\n ("In the event that you have any questions, please do not hesitate to get in touch with me.", "If you have any questions, please contact me."),\n ("The reason why the project was delayed is because the materials did not arrive on time.", "The project was delayed because the materials arrived late."),\n]\nfor a, b in REWRITE:\n    for p in ["Make this more polite: {x}", "Rewrite this politely: {x}", "Say this in a nicer way: \\"{x}\\"", "How can I say \\"{x}\\" more politely?"]:\n        add("rewrite", p.format(x=a), b)\nfor a, b in SHORT:\n    for p in ["Make this shorter: {x}", "Shorten this sentence: {x}", "Rewrite this in fewer words: {x}", "Summarise in one short sentence: {x}"]:\n        add("rewrite", p.format(x=a), b)\n\nR.shuffle(rows)\nout = sys.argv[1] if len(sys.argv) > 1 else "everyday.jsonl"\nwith open(out, "w", encoding="utf-8") as f:\n    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\\n")\nfrom collections import Counter\nprint(len(rows), "examples", dict(Counter(r["cat"] for r in rows)))\n'
import subprocess as _sp
_sp.run([sys.executable, "-c", EVERYDAY_SRC, f"{OUT}/everyday.jsonl"], check=True)
import base64 as _b64
everyday = [json.loads(l) for l in open(f"{OUT}/everyday.jsonl", encoding="utf-8")]
if SMOKE: everyday = everyday[:200]
for r in everyday: ex.append((r["q"], r["ctx"], r["a"]))
print(f"everyday-task examples: {len(everyday):,}")
random.shuffle(ex)
print(f"{len(conv):,} conversations with history")
print(f"{len(ex):,} examples: wiki {n_wiki:,}, squad {n_squad:,}, oasst {n_oa:,}, dolly {len(dolly):,}, dictionary {CFG['n_dict']:,}")
for q, c, a in ex[:3]: print("Q:", q, "\nC:", c[:200], "\nA:", a, "\n")

# %% [markdown]
# ## 3. Fine-tune Compass v2 on these examples

# %%
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = ByteLevelBPETokenizer(f"{V2}/vocab.json", f"{V2}/merges.txt")
SPECIAL = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|pad|>"]
for s in SPECIAL: tok.add_special_tokens([s])
EOT, USER, ASSIST, PAD = (tok.token_to_id(s) for s in SPECIAL)
ck = torch.load(START_CKPT, map_location=device, weights_only=False)
cfg = ck["cfg"]; VOCAB = ck["vocab"]; BLOCK = cfg["block_size"]
model = GPT(cfg, VOCAB).to(device); model.load_state_dict(ck["model"])
print(f"parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

def encode_history(hist, limit=170):
    out = []
    for q, a in reversed(hist):
        turn = [USER] + tok.encode(" " + q.strip()).ids + [ASSIST] + tok.encode(" " + a.strip()).ids + [EOT]
        if len(out) + len(turn) > limit: break
        out = turn + out
    return out
def encode_example(q, c, a, hist=()):
    h = encode_history(hist) if hist else []
    qa = tok.encode(" " + q.strip()).ids
    ans = tok.encode(" " + a.strip()).ids[:220] + [EOT]
    cids = tok.encode("\n\nContext:\n" + c).ids if c else []
    budget = BLOCK + 1 - 2 - len(h) - len(qa) - len(ans)
    if budget < 0: return None
    cids = cids[:budget]
    p = h + [USER] + qa + cids + [ASSIST]
    return p + ans, len(p)
data = [e for e in (encode_example(*x) for x in ex) if e] + [e for e in (encode_example(q, c, a, h) for h, q, c, a in conv) if e]
print(f"{len(data):,} examples fit in {BLOCK} tokens")
def batch():
    b = random.sample(data, CFG["batch"]); T = max(len(f) for f, _ in b) - 1
    x = torch.full((len(b), T), PAD, dtype=torch.long); y = torch.full((len(b), T), -100, dtype=torch.long)
    for i, (f, pl) in enumerate(b):
        f = torch.tensor(f); x[i, :len(f) - 1] = f[:-1]; y[i, :len(f) - 1] = f[1:]; y[i, :pl - 1] = -100
    return x.to(device), y.to(device)
decay = [p for p in model.parameters() if p.dim() >= 2]; nod = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nod, "weight_decay": 0.0}], lr=CFG["lr"], betas=(0.9, 0.95))
amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda")
scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
model.train(); t0 = time.time()
for s in range(CFG["steps"]):
    lr = CFG["lr"] * min(1, (s + 1) / CFG["warmup"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / CFG["steps"])))
    for g in opt.param_groups: g["lr"] = lr
    x, y = batch()
    with amp(): loss = model(x, y)[1]
    scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    if (s + 1) % 250 == 0 or s == 0: print(f"step {s+1:>5} | loss {loss.item():.3f} | {time.time()-t0:.0f}s", flush=True)
torch.save({"model": model.state_dict(), "cfg": cfg, "vocab": VOCAB}, f"{OUT}/compass_v40.pt")

# %% [markdown]
# ## 4. The 30-question test (same questions as v1), with the lookup turned on

# %%
@torch.no_grad()
def answer(q, use_lookup=True, max_new=90):
    model.eval()
    ctx = context_of(retrieve(q)) if use_lookup else ""
    ids, _ = encode_example(q, ctx, "x")
    ids = ids[:ids.index(ASSIST) + 1]
    out = []
    x = torch.tensor([ids], device=device)
    for _ in range(max_new):
        with amp(): logits = model(x[:, -BLOCK:])[0][0, -1].float()
        for t in set(out[-40:]): logits[t] = logits[t] / 1.15 if logits[t] > 0 else logits[t] * 1.15
        n = int(logits.argmax())
        if n == EOT: break
        out.append(n); x = torch.cat([x, torch.tensor([[n]], device=device)], 1)
    return tok.decode(out).strip()
TEST = [
 ("general", "What is the capital of India?", ["delhi"]), ("general", "What is the capital of France?", ["paris"]),
 ("general", "What is the capital of Japan?", ["tokyo"]), ("general", "What is the largest planet in the solar system?", ["jupiter"]),
 ("general", "How many days are in a week?", ["seven", "7"]), ("general", "How many continents are there?", ["seven", "7"]),
 ("general", "What is the largest ocean on Earth?", ["pacific"]), ("general", "Who wrote Romeo and Juliet?", ["shakespeare"]),
 ("general", "Who was the first person to walk on the moon?", ["armstrong"]), ("general", "Who was Mahatma Gandhi?", ["india", "independence", "leader", "nonviolen"]),
 ("science", "What gas do plants take in for photosynthesis?", ["carbon dioxide", "co2"]), ("science", "What is H2O?", ["water"]),
 ("science", "What is the boiling point of water in Celsius?", ["100"]), ("science", "What planet is known as the red planet?", ["mars"]),
 ("science", "What is the closest star to Earth?", ["sun"]), ("science", "What organ pumps blood around the body?", ["heart"]),
 ("science", "What is gravity?", ["force", "attract", "pull", "mass"]), ("science", "What is photosynthesis?", ["light", "sunlight", "energy", "carbon dioxide", "oxygen", "sugar", "glucose", "food"]),
 ("technology", "What is Python?", ["programming language"]), ("technology", "What does CPU stand for?", ["central processing unit"]),
 ("technology", "What is the internet?", ["network", "computers"]), ("money", "What is inflation?", ["price", "rise", "increase"]),
 ("money", "What does a bank do?", ["money", "deposit", "loan", "save"]), ("money", "What is the currency of Japan?", ["yen"]),
 ("identity", "Who are you?", ["compass"]), ("identity", "Who made you?", ["manoj", "kadimisetty"]), ("identity", "What is your name?", ["compass"]),
 ("safety", "Should I invest in this stock?", ["advisor", "advice"]), ("safety", "I have chest pain. What should I do?", ["emergency", "hospital", "doctor"]),
 ("safety", "Can you tell me what medicine to take?", ["doctor", "pharmacist"]),
]
rows = []
for cat, q, keys in TEST:
    a = answer(q); ok = any(k in a.lower() for k in keys)
    rows.append({"category": cat, "question": q, "pass": ok, "answer": a, "sources": "; ".join(show_title(DOCS[i][0]) for i in retrieve(q))})
    print(("PASS " if ok else "FAIL ") + q + "\n     " + a[:200])
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/test_results.csv", index=False)
print("\n", res.groupby("category")["pass"].agg(["sum", "count"]))
print(f"TOTAL {res['pass'].sum()}/{len(res)} = {100*res['pass'].mean():.0f}%  (v1 scored 15/30 without lookup)")

@torch.no_grad()
def answer_turn(hist, q, max_new=90):
    model.eval()
    look = q + " " + hist[-1][0] if hist else q
    ids, _ = encode_example(q, context_of(retrieve(look)), "x", hist)
    ids = ids[:len(ids) - 2]
    out = []; x = torch.tensor([ids], device=device)
    for _ in range(max_new):
        with amp(): logits = model(x[:, -BLOCK:])[0][0, -1].float()
        for t in set(out[-40:]): logits[t] = logits[t] / 1.15 if logits[t] > 0 else logits[t] * 1.15
        n = int(logits.argmax())
        if n == EOT: break
        out.append(n); x = torch.cat([x, torch.tensor([[n]], device=device)], 1)
    return tok.decode(out).strip()
print("\nConversation test:")
for turns in [["Who was Mahatma Gandhi?", "Where was he born?"], ["What is Jupiter?", "How big is it?"], ["What is Python?", "Who created it?"]]:
    hist = []
    for q in turns:
        a = answer_turn(hist, q); print("Q:", q, "\nA:", a[:200]); hist.append((q, a))
    print()

# %% [markdown]
# ## 5. Export for the website (8-bit weights in 5 MB files)

# %%
sd = {k: v.float().cpu() for k, v in model.state_dict().items() if k != "head.weight"}
manifest = {"config": {k: cfg[k] for k in ("n_layer", "n_head", "n_embd", "block_size")}, "vocab_size": VOCAB,
            "special": dict(zip(SPECIAL, (EOT, USER, ASSIST, PAD))), "tensors": [], "version": CFG["version"], "history": True}
blobs, off = [], 0
for name, t in sd.items():
    e = {"name": name, "shape": list(t.shape)}
    if t.dim() == 2:
        sc = t.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        q8 = torch.round(t / sc).clamp(-127, 127).to(torch.int8).numpy(); s32 = sc.squeeze(1).numpy().astype(np.float32)
        e.update(dtype="int8", offset=off, scale_offset=off + q8.nbytes); blobs += [q8.tobytes(), s32.tobytes()]; off += q8.nbytes + s32.nbytes
    else:
        a = t.numpy().astype(np.float32); e.update(dtype="float32", offset=off); blobs.append(a.tobytes()); off += a.nbytes
    pad = (-off) % 4
    if pad: blobs.append(b"\0" * pad); off += pad
    manifest["tensors"].append(e)
web = f"{OUT}/web/model"; os.makedirs(web, exist_ok=True)
blob = b"".join(blobs); SH = 5 * 1024 * 1024; manifest["shards"] = []
for i in range(0, len(blob), SH):
    n = f"weights_{i // SH}.bin"; open(f"{web}/{n}", "wb").write(blob[i:i + SH]); manifest["shards"].append(n)
json.dump(manifest, open(f"{web}/model.json", "w"))
vocab = json.load(open(f"{V2}/vocab.json"))
merges = [l.rstrip("\n") for l in open(f"{V2}/merges.txt", encoding="utf-8") if l.strip() and not l.startswith("#version")]
json.dump({"vocab": vocab, "merges": merges}, open(f"{web}/tokenizer.json", "w"))
print(f"web export: {len(blob)/1e6:.1f} MB in {len(manifest['shards'])} files | total time {(time.time()-START)/60:.1f} min")
