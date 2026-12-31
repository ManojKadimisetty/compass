# 🧭 Compass v3.1 — an AI built and trained from scratch (website v3.3)

📄 **Project report:** [Compass: an AI language model trained from scratch](https://claude.ai/artifact/EVLyV28cvsCJWpj2xQz8f6)

**Live:** https://manojkadimisetty.github.io/compass/

Compass is a 104M-parameter language model written and trained from scratch (PyTorch, Kaggle 2× T4 GPUs) by Sai Sri Manoj Kadimisetty, running fully in your browser.

**What's new in website v3.3: memory that stays on your device**
- Whole memory: tell Compass "I work at …", "I live in …", "My name is …" or "Remember that …", or correct it ("No, … is …"). It saves the fact on your device, keeps old facts as history ("Previously worked at …"), and answers from it next time. See and delete everything under My memory
- Chat folders: in Chrome and Edge, chats are saved as real files in a folder you choose (chats/<chat>/chat.json and summary.txt, plus whole-memory/memory.md). Reopen any chat and carry on where you stopped
- Online mode switch (off by default): latest news and current facts from Wikipedia "In the news" and "Current events", news headlines and live Wikipedia, with sources. Only the search words leave the device

**What's new in website v3.2: everyday tools**
- Maths word problems (bills, discounts, splitting, averages, speed, interest, profit and loss, ratios, time) are worked out exactly by code, step by step
- Writing helper: short emails and messages (leave, follow-up, thanks, apology, invitation, reminder, congratulations) built from your request, with [brackets] to fill in
- Rewriter (more polite, or shorter), 46 step-by-step how-to guides, and plain explanations of everyday money words (EMI, credit score, emergency fund)
- New 50-question everyday test: 13/50 before, 50/50 after; a second 30-question test written before the tools: 30/30. The 200-question test shows no drops

**What's new in website v3.1.1: source first**
- "What is X / Who was X" questions now answer straight from the matching Wikipedia article's opening lines: correct and nearly instant (under 1 second instead of 20–50)
- The model is used for questions that need reasoning (why, how, compare); Truth mode still checks those
- More hand-checked quick facts (e.g. diabetes, real estate)

**In v3.1: a model that read more**
- New model built on a longer reading run ("v3 base", validation loss 2.931 vs 2.962), then answer-trained
- 200-question test through the full website: 194/200 (v2.3: 190/200); the model's own answers 82/88 (v2.3: 78/88)

**In v2.5: tools (agents)**
- Compass hands exact jobs to a tool and labels the answer with the tool it used: unit converter (incl. sq ft, sq yd/gaj, acres, guntha), EMI calculator, GST and percent change, simple and compound interest, and dates (days until, day of the week, age)

**In v2.4: Truth mode**
- Answers are checked against their sources; if the model's words aren't backed by the article, Compass quotes the article instead
- Says "I'm not sure" when it can't find a source, instead of guessing
- Fixed answers about itself and for greetings; no live-data guesses (weather, news, prices)
- "Who was X?" finds the person's own article (not a station or film named after them)
- No personal money or medicine advice: points to an advisor, doctor or pharmacist

**In v2.3**
- Read about 1.4 billion more words of English Wikipedia before answer training
- Trained to pick the right article when two are close, and to say "I'm not sure" when nothing matches

**In v2.2**
- Answers with sources: looks up Simple English Wikipedia and shows where the answer came from
- Remembers the conversation for follow-ups ("Where was he born?")
- 🎤 Voice input, 🔊 read-aloud and voice commands ("new chat", "stop", "dark mode")
- Quick facts (countries, Indian state capitals, abbreviations), exact maths, WordNet dictionary
- 📁 My documents: answer from your own files, kept on your device
- Safety: emergency messages, and health, legal and money notes

**Test:** 190/200 on a 200-question test of the whole website (v2.2: 189). The model's own answers: 78/88 by keyword check; checked by hand, about 6 in 10 are genuinely good.

Data: Wikipedia text (CC BY-SA), SQuAD 2.0, OpenAssistant oasst1, Dolly 15k, Princeton WordNet, country facts from mledoze/countries (ODbL).

---
# 🧭 Compass

Compass is a GPT-style AI language model that I built and trained **from scratch**, with no pretrained weights. It runs fully in your browser: nothing you type leaves your device.

**Try it:** https://manojkadimisetty.github.io/compass/

- **Model (v1):** ~50M parameters, 8 transformer layers, written in PyTorch
- **Data:** Simple English Wikipedia + Databricks Dolly 15k questions and answers
- **Training:** free NVIDIA T4 GPU on Kaggle
- **In the browser:** a hand-written JavaScript engine (8-bit weights, KV cache)

Compass is a small experimental model and often gets facts wrong. For health, legal or money decisions, ask a qualified professional.

Built by **Sai Sri Manoj Kadimisetty**. Training data: Wikipedia contributors (CC BY-SA), Databricks Dolly 15k (CC BY-SA 3.0).
