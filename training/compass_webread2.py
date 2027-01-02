# %% [markdown]
# # 🧭 Compass web base, part 2: finish reading the web (GPU)
#
# Continues training Compass (104M parameters, trained from scratch) from the web base, which read about half of the
# prepared **educational web pages** before its time ran out. This run reads the rest once.
# (Planned for the free TPU, but Kaggle gave no TPU for three days, so it runs on both T4 GPUs.)
# Earlier description: continues training Compass from v3 base on **educational web pages**
# (FineWeb-Edu: how-to guides, health, science, history, business, technology), with some Wikipedia mixed in so it
# keeps what it knows. Gentle learning rate (7e-5) so it adds knowledge instead of overwriting it. Uses both T4 GPUs.
#
# **Inputs:** this account's `compass-v2-ai-trained-from-scratch` output, `ffatty/plaintext-wikipedia-full-english`,
# `ffatty/plain-text-wikipedia-simpleenglish`. Built by Sai Sri Manoj Kadimisetty.

# %%
import os, glob, math, time, json, random, re, shutil, subprocess, sys
import numpy as np
import pandas as pd
import torch

START = time.time()
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"

# ============================ CONFIG ============================
CFG = dict(
    simple_glob     = "/kaggle/input/**/simplewiki_*.txt",
    english_glob    = "/kaggle/input/**/enwiki_*.txt",
    qa_glob         = "/kaggle/input/**/databricks-dolly-15k.jsonl",
    prev_glob       = "/kaggle/input/**/compass_webbase/ckpt.pt",  # the web base (part 1 of this reading)
    data_glob       = "/kaggle/input/**/compass_data/train.bin",  # educational web pages + some Wikipedia, tokenized on CPU
    english_skip    = 500_000_000,      # characters per file that v2 already read
    english_take    = 700_000_000,      # new characters to read per file
    simple_repeats  = 2,                # Simple Wikipedia counts twice: it is the "basics of everything"
    val_fraction    = 0.002,
    vocab_size      = 24576,
    # --- model: about 105M parameters ---
    n_layer         = 12,
    n_head          = 12,
    n_embd          = 768,
    block_size      = 512,
    dropout         = 0.0,              # ~1 pass over a large dataset, so no dropout needed
    # --- pretraining (global batch = batch_per_gpu x GPUs x 512 tokens) ---
    batch_per_gpu   = 24,
    max_steps       = 48_000,           # replaced below by the time left in this session
    lr              = 7e-5,             # gentle: keeps what it already knows (2e-4 knocked v4 base off course)
    min_lr          = 1e-5,
    warmup_steps    = 200,
    weight_decay    = 0.1,
    eval_every      = 1000,
    eval_batches    = 100,              # more held-back text, so small differences are real
    ckpt_every      = 1000,
    session_hours   = 9.0,              # enough to read the rest of the text once
    reserve_minutes = 15,               # time kept back to save the model
    # --- question answering ---
    qa_steps        = 2000,
    qa_lr           = 1.5e-4,
    qa_batch        = 32,
    out_dir         = "/kaggle/working/compass_webbase2",
    seed            = 1337,
)
if SMOKE_TEST:
    CFG.update(simple_glob=os.environ["SMOKE_SIMPLE"], english_glob=os.environ["SMOKE_ENGLISH"],
               qa_glob=os.environ["SMOKE_QA"], prev_glob=os.environ.get("SMOKE_PREV", "/nonexistent/x"),
               english_skip=2_000, english_take=200_000, vocab_size=700, n_layer=2, n_head=2, n_embd=64, block_size=64,
               batch_per_gpu=8, max_steps=int(os.environ.get("SMOKE_STEPS", 80)), warmup_steps=10,
               eval_every=40, eval_batches=3, ckpt_every=40, qa_steps=int(os.environ.get("SMOKE_QA_STEPS", 30)),
               qa_lr=1e-3, qa_batch=8, out_dir=os.environ["SMOKE_OUT"],
               session_hours=float(os.environ.get("SMOKE_HOURS", 12)), reserve_minutes=0)
# ================================================================
OUT = CFG["out_dir"]; os.makedirs(OUT, exist_ok=True)
random.seed(CFG["seed"]); np.random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
N_GPU = torch.cuda.device_count()
print("GPUs:", N_GPU, [torch.cuda.get_device_name(i) for i in range(N_GPU)])
prev = sorted(glob.glob(CFG["prev_glob"], recursive=True))
PREV_DIR = os.path.dirname(prev[0]) if prev else None
assert PREV_DIR, "web base not found: attach the compass-web-base-reads-beyond-wikipedia output as an input"
print("continuing from:", PREV_DIR)

# %% [markdown]
# ## 1. The model, written from scratch (saved as a small module so both GPUs can import it)

# %%
MODEL_SRC = r'''
import math, torch, torch.nn as nn, torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_head = c["n_head"]
        self.qkv = nn.Linear(c["n_embd"], 3 * c["n_embd"], bias=False)
        self.proj = nn.Linear(c["n_embd"], c["n_embd"], bias=False)
        self.dropout = c["dropout"]
        self.resid_drop = nn.Dropout(c["dropout"])
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.resid_drop(self.proj(y.transpose(1, 2).contiguous().view(B, T, C)))

class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc = nn.Linear(c["n_embd"], 4 * c["n_embd"], bias=False)
        self.proj = nn.Linear(4 * c["n_embd"], c["n_embd"], bias=False)
        self.drop = nn.Dropout(c["dropout"])
    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c["n_embd"]), nn.LayerNorm(c["n_embd"])
        self.attn, self.mlp = CausalSelfAttention(c), MLP(c)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, c, vocab_size):
        super().__init__()
        self.c = c
        self.tok_emb = nn.Embedding(vocab_size, c["n_embd"])
        self.pos_emb = nn.Embedding(c["block_size"], c["n_embd"])
        self.drop = nn.Dropout(c["dropout"])
        self.blocks = nn.ModuleList(Block(c) for _ in range(c["n_layer"]))
        self.ln_f = nn.LayerNorm(c["n_embd"])
        self.head = nn.Linear(c["n_embd"], vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c["n_layer"]))
    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1), ignore_index=-100)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=200, temperature=0.7, top_k=40, stop_id=None, rep_penalty=1.15):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.c["block_size"]:])
            logits = logits[:, -1, :].float() / max(temperature, 1e-5)
            if rep_penalty != 1.0:
                recent = idx[0, -64:].unique()
                vals = logits[0, recent]
                logits[0, recent] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
            if stop_id is not None and nxt.item() == stop_id:
                break
            idx = torch.cat([idx, nxt], dim=1)
        return idx
'''
open(os.path.join(OUT, "model_def.py"), "w").write(MODEL_SRC)
sys.path.insert(0, OUT)
from model_def import GPT

# %% [markdown]
# ## 2. Data: Wikipedia text, tokenizer and token files
# On a fresh start this reads the text and builds the token files (~20-30 minutes).
# When resuming, it reuses the token files and tokenizer from the previous run.

# %%
def read_wiki(path, max_chars=None):
    docs, title, total = [], None, 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if len(line) < 120 and not line.endswith("."):
                title = line
                continue
            line = re.sub(r"\s*==+\s*([^=]+?)\s*==+\s*", r"\n\n\1\n", line)
            doc = (title + "\n" + line) if title else line
            docs.append(doc); total += len(doc); title = None
            if max_chars and total >= max_chars:
                break
    return docs

from tokenizers import ByteLevelBPETokenizer
SPECIAL = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|pad|>"]
for f in ["vocab.json", "merges.txt", "meta.json", "val.bin"]:
    shutil.copy(os.path.join(PREV_DIR, f), os.path.join(OUT, f))
tok = ByteLevelBPETokenizer(os.path.join(OUT, "vocab.json"), os.path.join(OUT, "merges.txt"))
for sp in SPECIAL: tok.add_special_tokens([sp])
EOT = tok.token_to_id("<|endoftext|>")

def iter_wiki(path):
    title = None
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if len(line) < 120 and not line.endswith("."):
                title = line; continue
            line = re.sub(r"\s*==+\s*([^=]+?)\s*==+\s*", r"\n\n\1\n", line)
            yield (title + "\n" + line) if title else line
            title = None

n_tokens = 0
def write_docs(fh, docs):
    global n_tokens
    ids = []
    for enc in tok.encode_batch(docs):
        ids.extend(enc.ids); ids.append(EOT)
    arr = np.array(ids, dtype=np.uint16); fh.write(arr.tobytes()); n_tokens += len(arr)

# The next reading batch was already tokenized by the CPU notebook "Compass data - next reading batch",
# so no GPU time goes on reading and tokenizing here.
DATA_DIR = os.path.dirname(sorted(glob.glob(CFG["data_glob"], recursive=True))[0]) if not SMOKE_TEST else os.environ["SMOKE_DATA"]
info = json.load(open(os.path.join(DATA_DIR, "data_info.json")))
print(f"using prepared text: {info['train_tokens']:,} tokens ({info['part']}) from {DATA_DIR}", flush=True)
if not SMOKE_TEST: assert info["part"] == "web1", "attach the compass-data-beyond-wikipedia output"

tok = ByteLevelBPETokenizer(os.path.join(OUT, "vocab.json"), os.path.join(OUT, "merges.txt"))
for s in SPECIAL:
    tok.add_special_tokens([s])
EOT, USER, ASSIST, PAD = (tok.token_to_id(s) for s in SPECIAL)
VOCAB = json.load(open(os.path.join(OUT, "meta.json")))["vocab_size"]
train_tokens = os.path.getsize(os.path.join(DATA_DIR, "train.bin")) // 2
print(f"vocab {VOCAB} | train tokens {train_tokens:,} | special ids {EOT, USER, ASSIST, PAD}")
print("example:", tok.encode("Photosynthesis is how plants make food").tokens)

# %% [markdown]
# ## 3. Pretraining on both GPUs
# The training script runs once per GPU (DistributedDataParallel). It saves a checkpoint every
# `ckpt_every` steps and stops itself before the session limit.

# %%
TRAIN_SRC = r'''
import os, sys, json, math, time, numpy as np, torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
cfg = json.load(open(sys.argv[1]))
OUT, PREV, DEADLINE = cfg["out_dir"], cfg["prev_dir"], cfg["deadline"]
sys.path.insert(0, OUT)
from model_def import GPT

ddp = int(os.environ.get("WORLD_SIZE", 1)) > 1
cuda = torch.cuda.is_available()
if ddp:
    dist.init_process_group("nccl" if cuda else "gloo")
rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
local = int(os.environ.get("LOCAL_RANK", 0))
device = f"cuda:{local}" if cuda else "cpu"
if cuda: torch.cuda.set_device(device)
master = rank == 0
torch.manual_seed(cfg["seed"] + rank); rng = np.random.default_rng(cfg["seed"] + rank + int(time.time()))

train = np.memmap(os.path.join(cfg.get("data_dir") or OUT, "train.bin"), dtype=np.uint16, mode="r")
val = np.memmap(os.path.join(OUT, "val.bin"), dtype=np.uint16, mode="r")
B, T = cfg["batch_per_gpu"], cfg["block_size"]
def batch(src):
    ix = rng.integers(0, len(src) - T - 1, B)
    x = torch.from_numpy(np.stack([src[i:i + T] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([src[i + 1:i + 1 + T] for i in ix]).astype(np.int64))
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

model = GPT(cfg, cfg["vocab_size"]).to(device)
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=cfg["lr"], betas=(0.9, 0.95), fused=cuda)
step, history = 0, []
src_ckpt = os.path.join(OUT, "ckpt.pt") if os.path.exists(os.path.join(OUT, "ckpt.pt")) else (
           os.path.join(PREV, "ckpt.pt") if PREV and os.path.exists(os.path.join(PREV, "ckpt.pt")) else None)
if src_ckpt:
    ck = torch.load(src_ckpt, map_location=device)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
    step, history = ck["step"], ck["history"]
    if master: print(f"resumed at step {step} from {src_ckpt}", flush=True)
raw = model
if ddp: model = DDP(model, device_ids=[local] if cuda else None)
if master: print(f"parameters: {sum(p.numel() for p in raw.parameters())/1e6:.1f}M | GPUs: {world}", flush=True)

def lr_at(s):
    s = s - cfg.get("phase_start", 0); span = cfg["max_steps"] - cfg.get("phase_start", 0)
    if s < cfg["warmup_steps"]: return cfg["lr"] * (s + 1) / cfg["warmup_steps"]
    p = min(1.0, (s - cfg["warmup_steps"]) / max(1, span - cfg["warmup_steps"]))
    return cfg["min_lr"] + 0.5 * (1 + math.cos(math.pi * p)) * (cfg["lr"] - cfg["min_lr"])

amp = torch.autocast("cuda", dtype=torch.float16, enabled=cuda)
scaler = torch.amp.GradScaler("cuda", enabled=cuda)

@torch.no_grad()
def evaluate():
    raw.eval(); out = {}
    for name, src in (("train", train), ("val", val)):
        ls = []
        for _ in range(cfg["eval_batches"]):
            x, y = batch(src)
            with amp: ls.append(raw(x, y)[1].item())
        out[name] = float(np.mean(ls))
    raw.train(); return out

def save():
    tmp = os.path.join(OUT, "ckpt.tmp")
    torch.save({"model": raw.state_dict(), "optimizer": opt.state_dict(), "step": step, "history": history}, tmp)
    os.replace(tmp, os.path.join(OUT, "ckpt.pt"))

tok_per_step = B * T * world
model.train(); t0 = time.time()
while step < cfg["max_steps"]:
    for g in opt.param_groups: g["lr"] = lr_at(step)
    x, y = batch(train)
    with amp: loss = model(x, y)[1]
    scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    step += 1
    if step % 100 == 0:
        if master:
            dt = time.time() - t0; t0 = time.time()
            print(f"step {step:>6} | loss {loss.item():.3f} | {100*tok_per_step/dt:,.0f} tok/s", flush=True)
        stop = torch.tensor([1.0 if time.time() > DEADLINE else 0.0], device=device)
        if ddp: dist.broadcast(stop, 0)
        if stop.item() > 0:
            if master:
                save(); print(f"time limit reached: saved at step {step}; run again to continue", flush=True)
            break
    if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
        if master:
            l = evaluate(); history.append({"step": step, **l})
            print(f"== eval step {step}: train {l['train']:.3f}  val {l['val']:.3f}", flush=True)
        if ddp: dist.barrier()
    if step % cfg["ckpt_every"] == 0 or step == cfg["max_steps"]:
        if master: save()
        if ddp: dist.barrier()

if master:
    torch.save({"model": raw.state_dict(), "cfg": cfg, "vocab": cfg["vocab_size"], "step": step, "history": history},
               os.path.join(OUT, "pretrained.pt"))
    json.dump({"step": step, "finished": step >= cfg["max_steps"], "history": history}, open(os.path.join(OUT, "progress.json"), "w"))
    print("pretraining stopped at step", step, "(finished)" if step >= cfg["max_steps"] else "(will continue next run)", flush=True)
if ddp:
    dist.barrier(); dist.destroy_process_group()
'''
open(os.path.join(OUT, "train_v2.py"), "w").write(TRAIN_SRC)
deadline = START + CFG["session_hours"] * 3600 - CFG["reserve_minutes"] * 60
prev_step = torch.load(os.path.join(PREV_DIR, "ckpt.pt"), map_location="cpu", weights_only=False)["step"]
sec_per_step = 0.75 if not SMOKE_TEST else 0.05   # measured in the v2+ run
new_steps = max(100, int((deadline - time.time() - 120) / sec_per_step))
already = 22_568 * CFG["batch_per_gpu"] * 2 * CFG["block_size"]          # tokens part 1 read (0.55B)
rest_once = max(100, (train_tokens - already) // (CFG["batch_per_gpu"] * max(1, N_GPU) * CFG["block_size"]))
if not SMOKE_TEST: new_steps = min(new_steps, rest_once)                 # read the rest once, then stop
if SMOKE_TEST: new_steps = int(os.environ.get("SMOKE_STEPS", 80))
print(f"v2 stopped at step {prev_step}; v2+ stopped there; this run adds about {new_steps:,} steps ({new_steps*CFG['batch_per_gpu']*2*CFG['block_size']/1e9:.2f}B tokens)")
run_cfg = dict(CFG, vocab_size=VOCAB, prev_dir=PREV_DIR, data_dir=DATA_DIR, deadline=deadline, phase_start=prev_step, max_steps=prev_step + new_steps)
json.dump(run_cfg, open(os.path.join(OUT, "run_cfg.json"), "w"))
nproc = max(1, N_GPU) if not SMOKE_TEST else int(os.environ.get("SMOKE_NPROC", 1))
cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", "--standalone",
       os.path.join(OUT, "train_v2.py"), os.path.join(OUT, "run_cfg.json")]
print("running:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
progress = json.load(open(os.path.join(OUT, "progress.json")))
print("progress:", progress["step"], "steps,", "finished" if progress["finished"] else "not finished yet")

# %%
import matplotlib
if SMOKE_TEST: matplotlib.use("Agg")
import matplotlib.pyplot as plt
h = pd.DataFrame(progress["history"])
if len(h):
    plt.figure(figsize=(7, 4))
    plt.plot(h["step"], h["train"], label="train"); plt.plot(h["step"], h["val"], label="validation")
    plt.xlabel("step"); plt.ylabel("loss"); plt.title("Compass v2 pretraining loss"); plt.legend(); plt.grid(alpha=.3)
    plt.savefig(os.path.join(OUT, "loss_curve.png"), dpi=150, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## Done: the new base model is in `compass_webbase2/pretrained.pt` (and `ckpt.pt`); the answer-training notebook teaches it to answer.

# %%
print(f"total run time: {(time.time() - START)/3600:.2f} h")
