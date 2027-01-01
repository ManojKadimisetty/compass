# 🧭 Compass — an AI language model built and trained from scratch

**Live:** https://manojkadimisetty.github.io/compass/ · **Model:** v3.1 (104M parameters) · **Website:** v3.6 · **Desktop app:** 1.0 (Windows)

📄 **Project report:** [Compass: an AI language model trained from scratch](https://claude.ai/artifact/EVLyV28cvsCJWpj2xQz8f6)

Compass is a GPT-style language model that I, **Sai Sri Manoj Kadimisetty**, wrote and trained from zero, with no pretrained weights. It runs entirely on your own device: in the browser, or as a Windows app that works offline. Your chats, memory and documents never leave your computer.

---

## What Compass can do

**Answer questions, with sources**
- Looks up Simple English Wikipedia and shows where each answer came from
- *Truth mode*: if the model's words aren't backed by the source, Compass quotes the source instead, and says "I'm not sure" rather than guessing
- Follow-up questions ("Where was he born?"), a WordNet dictionary, hand-checked quick facts (countries, Indian state capitals, abbreviations)
- **Online mode** (on by default, one click to switch off): today's news and current events from Wikipedia. Only the search words leave the device

**Faster, hands-free, and tools** *(new in v3.8)*
- Runs on the graphics chip with WebGPU when the browser has it (13.6 ms per token instead of 130.7 ms on the author's laptop), after checking its numbers match the CPU
- Talk mode: talk hands-free and interrupt Compass any time; on-device speech-to-text where the browser offers it, and a clear ask before using an online speech service
- Tools: agents (saved lists of questions, like "run film night for RRR"), plugins that can only hold answers, word lists and agents (see [plugins/](plugins/)), and a website builder that makes a one-file site

**Live answers for things that change** *(v3.7, Online mode)*
- **Who holds a post**: PM, President, chief ministers, governors, mayors, RBI Governor, CEOs and founders, read live from Wikidata and double-checked against each person's own record so out-of-date holders are dropped
- **People**: age, birthday, birthplace ("how old is Virat Kohli")
- **Cinema**: director, cast, music director, producer, writer, release date, length and box office of any film ("who directed RRR", "cast of Pushpa 2", "music director of Devara"), with Indian films preferred when names clash
- **Sports**: the winner of any IPL, World Cup, Wimbledon, Champions League and more by year or "the last one", and which team a player is in now
- **Currency** at today's rate (only the two currency codes are sent)
- Follow-ups are understood: "how old is he", "what about Germany", "and Kerala", and "I asked the name" goes back to your last question

**Sports and cinema on the device** *(v3.7, works offline)*
- Every IPL, Cricket World Cup, T20 World Cup, FIFA World Cup, Champions Trophy and WTC winner, with "how many times has CSK won" and full winner lists
- Cricket and football basics (LBW, overs, offside, team sizes), Olympic facts, records
- Indian cinema: first films and talkies, the film industries, India's Oscars, biggest studios and highest grossers
- A thesaurus for synonyms and opposites

**Understand how people really type** *(v3.5)*
- Fixes typos ("wat is photosynthsis" → "What is photosynthesis") and shows a "Read as" line so you can see what it understood
- Understands chat shorthand (pls, abt, hw, tmrw, bcz) and explains 110+ slang words (FOMO, rizz, ngl, GOAT, jugaad, prepone)
- Names, abbreviations and brand words are left as typed: it would rather not fix than fix wrongly

**Tools that work things out exactly**
- Maths and word problems (bills, discounts, splitting, interest, profit and loss, speed, ratios), step by step
- EMI, GST, percentages, simple and compound interest, unit conversion (including sq ft, gaj, acres, guntha), dates and ages
- **World clock** *(v3.5)*: the time anywhere, time differences, "3 pm IST to EST", time zones, all from the device's clock
- **Distances** *(v3.5)*: straight-line distance and direction between 3,800+ cities
- Writing helper for short emails and messages, a rewriter, and 46 how-to guides

**Remember you, privately**
- *Whole memory*: tell Compass "I work at …" or "Remember that …" and it keeps it on your device, with history when things change ("Previously worked at …"). Correct it or ask it to forget anything
- Reopen any chat and carry on where you stopped
- *My documents*: answer from your own files, which stay on your device

**The Vault: locked chats** *(new in v3.6)*
- Unlock with a **picture password** (tap spots on your own photo), a **safe dial** (turn it like a real combination lock), a pattern, a password, or **fingerprint / face / Windows Hello**, always together with your own unique ID
- Every chat gets its own password in the vault; a locked chat is encrypted and opens with the vault or with its own password
- Recovery code for a forgotten vault, a decoy password that opens an empty vault, hidden chats, auto-lock, an attempt log, view-once and expiring chats, and the vault erases itself after 20 wrong tries
- Built on the browser's own Web Crypto (AES-256-GCM, PBKDF2 with 310,000 rounds). Nothing is uploaded

**Made to be yours** *(v3.4)*
- Four backgrounds like old Twitter (Light, Dim, Dark, **Lights out** true black by default), nine accent colours plus any custom colour, four text sizes
- Drag the panels (chat list, chat, context) into any order, resize them, hide them, or move the icon bar to the other side
- Every keyboard shortcut can be changed
- Voice input, read-aloud and voice commands; works on phones

**Safety**
- Emergency questions get a fixed message with Indian helplines (112, Tele-MANAS 14416)
- Health, legal and money questions get a note to ask a professional; no personal medicine or investment advice

---

## Compass Desktop (Windows)

The `desktop/` folder builds Compass as a Windows app with [Tauri](https://tauri.app) (MIT/Apache). The app carries the model and its knowledge inside it, so it runs with no internet, and it can save chats as files in a folder you choose.

- **Setup .exe** to install, or a **portable .zip** to run `Compass.exe` from any folder or pendrive
- Built on GitHub's Windows servers: *Actions → Compass Desktop (Windows) → Run workflow*. The downloads appear under *Releases*
- Needs Microsoft Edge WebView2, which comes with Windows 10 and 11

---

## How it's built

| Part | Details |
|---|---|
| Model | GPT-style decoder, 12 layers, 768 wide, 512-token context, 24,576-token vocabulary, 104M parameters |
| Training | PyTorch on free Kaggle GPUs (2× NVIDIA T4): long reading runs on Wikipedia, then answer training |
| In the browser | A hand-written JavaScript engine: 8-bit weights, KV cache, runs in a Web Worker |
| Knowledge | 270,000 Wikipedia passages, WordNet, a city table and a word list, all loaded from this site |
| Privacy | No server, no account, no tracking. Fonts and data are served from this repository |

## Test results

| Test | Result |
|---|---|
| 200-question test of the whole website (model v3.1) | **194 / 200** |
| The model's own written answers | 82 / 88 |
| Everyday tasks (written before the tools were built) | 30 / 30 |
| Typo fixing: common misspellings corrected | 94 / 114 |
| Typo fixing: real questions changed by mistake | **0 / 6,912** |
| Time, places, slang and typo questions (v3.5) | 57 / 59 |
| Everyday questions, written to find weak spots (v3.7) | 116 / 152 before fixes, 152 / 152 after |
| Fresh everyday questions it was never tuned on (v3.7) | **42 / 50** |
| Sports and cinema questions (v3.7) | 37 / 40 on the first run; misses fixed |

Test sets are in [tests/](tests/).

## Version history

| Version | Highlights |
|---|---|
| 3.8 | WebGPU engine (about 10× faster where the browser supports it, checked against the CPU first), Talk mode you can interrupt, Tools: agents, data-only plugins, website builder |
| 3.8.7 | Accuracy release: fixed health guidance for symptoms, refuses account hacking, Wikipedia fact-box fallback when Wikidata has gaps (deputy CMs, film crew, box office, Bigg Boss), 9 new how-to guides, 21 common why/how answers, India's 2026 T20 World Cup. Tested on 50 unseen real-style questions: 34/50 before, 49/50 after; 186 code tests and a worker syntax check |
| 3.8.9 | Code Studio: write and run Python (Pyodide, self-hosted), JavaScript and HTML in the browser; nothing leaves the device |
| 3.8.8 | Weather from Open-Meteo (only the city's position is sent), films without a release date listed (announced dates from Wikipedia or a checked list in knowledge/announced.json), today's capitals only, IPL team answers, leave letters, common phrases in Hindi/Telugu/Tamil. Unseen set 4: 46/50 on first run, all 4 misses fixed; 199 code tests |
| 3.7 | Live answers (posts, people, films, sports winners, currency), follow-ups, sports and cinema knowledge, thesaurus, safety refusals |
| 3.6 | The Vault: locked, encrypted chats with picture password, safe dial, pattern, password or fingerprint |
| 3.5 | Typo fixing, chat shorthand, slang meanings, world clock, city distances |
| 3.4 | New interface: Lights out theme, four backgrounds, accent colours, rearrangeable panels, context panel, editable shortcuts |
| 3.3 | Whole memory on the device, reopen chats, online mode for latest news |
| 3.2 | Everyday tools: word problems, writing helper, rewriter, how-to guides |
| 3.1 | Longer reading run; 194/200 on the full test |
| 2.5 | Tools: unit converter, EMI, GST, interest, dates |
| 2.4 | Truth mode: answers checked against their sources |
| 2.2 | Wikipedia lookup with sources, conversation memory, voice, My documents |
| 1.0 | First model: 50M parameters, 8 layers, trained on Simple English Wikipedia and Dolly 15k |

---

Compass is small next to ChatGPT, Gemini or Claude, and it can be wrong. Treat its answers as a starting point, and ask a qualified professional for health, legal or money decisions.

**Credits:** Wikipedia contributors (CC BY-SA), SQuAD 2.0 (CC BY-SA 4.0), OpenAssistant oasst1 (Apache 2.0), Databricks Dolly 15k (CC BY-SA 3.0), Princeton WordNet (WordNet licence), country facts from mledoze/countries (ODbL), city data from GeoNames (CC BY 4.0) via all-the-cities, time zones from timezone-boundary-builder (ODbL), fonts Schibsted Grotesk and Geist Mono (SIL Open Font License), desktop app framework Tauri (MIT/Apache 2.0).

Built by **Sai Sri Manoj Kadimisetty** · [GitHub](https://github.com/ManojKadimisetty)
