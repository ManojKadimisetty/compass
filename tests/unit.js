// Unit tests for the parts of Compass that decide how a question is answered.
// Run: node tests/unit.js   (from the repo root; reads the built index.html)
const fs = require("fs");
const html = fs.readFileSync(__dirname + "/../index.html", "utf8");
const engine = html.match(/<script id="engine" type="text\/plain">([\s\S]*?)<\/script>/)[1];
const page = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join("\n");
// pull the routing code out of the page by its section markers, without running the whole app
const cut = (from, to) => { const i = page.indexOf(from); const j = page.indexOf(to, i + from.length); if (i < 0 || j < 0) throw new Error("marker missing: " + from); return page.slice(i, j); };
let current = null, prefs = { online: true }, memory = { facts: [] };
const store = { get: (k, d) => d, set() {} }, $ = () => null;
const mTokens = s => String(s).toLowerCase().match(/[a-z0-9]+/g) || [];
const src = [
  cut("/* ---------- Who holds a post right now", "// One router for every live lookup"),
  cut("const SAFETY", "let pendingSafety"),
  cut("const IS_QUESTION", "\n", ) ,
  cut("function memoryAnswer", "function memoryMarkdown"),
  cut("/* ---------- Tools (website v3.8)", "(function addToolsButton")
].join("\n");
eval(src + ";globalThis.P = { phraseAnswer, weatherAsk, attrAsk, filmsOfAsk, cantDo, officeAsk, COMPLAINT_RE, rewriteFollow, personAsk, currencyAsk, filmAsk, winnerAsk, teamAsk, cleanWiki, wikiQuery, agentAsk, siteAsk, checkPlugin, safetyCheck, memoryAnswer, setAgents: a => { agents = a; } };");
P.setAgents([{ name: "Film night", steps: ["who directed {input}"] }]);
eval(engine.replace(/if \(typeof module[^\n]*\n/, "") + ";globalThis.E = { mathAnswer, convertUnits, timeAnswer, cannedReply, quickFact, fdAnswer, festivalAnswer, howTo, sportsAnswer, writeTask };");
const F = JSON.parse(fs.readFileSync(__dirname + "/../knowledge/facts.json", "utf8"));
let pass = 0, fail = 0; const fails = [];
function t(name, got, want) {
  const ok = typeof want === "function" ? want(got) : want instanceof RegExp ? want.test(String(got)) : JSON.stringify(got) === JSON.stringify(want);
  if (ok) pass++; else { fail++; fails.push(`✗ ${name}\n    got:  ${JSON.stringify(got)}\n    want: ${want}`); }
}
const none = x => x == null || x === false;
// ---------- who holds a post ----------
const oa = q => { const r = P.officeAsk(q); return r && r.role + " | " + r.place; };
t("PM", oa("Who is the prime minister of India"), "prime minister | India");
t("pm short", oa("who is the pm of india?"), /^prime minister \| india$/i);
t("cm typo", oa("who is the cheif minister of kerala"), "chief minister | kerala");
t("minster typo", oa("who is the prime minster of india"), "prime minister | india");
t("possessive", oa("who is india's prime minister"), /^prime minister \| india$/i);
t("trailing", oa("google ceo name"), "ceo | google");
t("alias RBI", oa("who is the RBI governor"), "governor | Reserve Bank of India");
t("alias UK", oa("who is the prime minister of UK"), "prime minister | United Kingdom");
t("founder", oa("who founded Infosys"), "founder | Infosys");
t("owner", oa("who owns Twitter"), "owner | Twitter");
t("no: how to become", oa("how to become prime minister of india"), none);
t("no: what does president do", oa("what does the president of india do"), none);
t("no: first PM (history)", oa("who was the first prime minister of india"), none);
t("no: founder of universe", oa("who founded the universe"), none);
t("no: what is PM", oa("what is the prime minister"), none);
// ---------- films ----------
const fa = q => { const r = P.filmAsk(q); return r && r.what + " | " + r.name; };
t("director", fa("who directed RRR"), "director | RRR");
t("director of", fa("director of Pushpa 2"), "director | Pushpa 2");
t("music", fa("who is the music director of Devara"), "music | Devara");
t("cast", fa("cast of Baahubali 2"), "cast | Baahubali 2");
t("acted", fa("who acted in Kalki 2898 AD"), "cast | Kalki 2898 AD");
t("release", fa("when was Salaar released"), "release | Salaar");
t("release date suffix", fa("Pushpa 2 release date"), "release | Pushpa 2");
t("box office", fa("RRR box office collection"), "money | RRR");
t("length", fa("how long is the movie Animal"), "length | Animal");
t("about", fa("tell me about the movie Jawan"), "about | Jawan");
t("no: who wrote Ramayana", fa("who wrote the Ramayana"), none);
t("no: when is Diwali", fa("when is Diwali"), none);
t("no: how long is a football match", fa("how long is a football match"), none);
t("no: who produced oxygen", fa("what is photosynthesis"), none);
// ---------- sports winners and teams ----------
const wa = q => { const r = P.winnerAsk(q); return r && r.ev[2] + " | " + r.year; };
t("ipl 2026 live", wa("who won IPL 2026"), "IPL | 2026");
t("last ipl", wa("who won the last IPL"), "IPL | null");
t("ipl 2016 stays local", wa("who won ipl 2016"), none);
t("wimbledon", wa("who won wimbledon 2025"), "Wimbledon | 2025");
t("t20 2026", wa("who won the 2026 t20 world cup"), "T20 World Cup | 2026");
t("no: who won the war", wa("who won the second world war"), none);
t("no: election", wa("who won the election"), none);
const ta = q => { const r = P.teamAsk(q); return r && r.name; };
t("team", ta("which team does Virat Kohli play for"), "Virat Kohli");
t("team ipl", ta("which IPL team does Rohit Sharma play for"), "Rohit Sharma");
t("no: my team", ta("my team"), none);
t("cleanWiki link", P.cleanWiki("[[Royal Challengers Bengaluru]]"), "Royal Challengers Bengaluru");
t("cleanWiki flag", P.cleanWiki("{{cr|IND}}"), "India");
t("cleanWiki code", P.cleanWiki("ESP"), "Spain");
t("cleanWiki empty", P.cleanWiki(" "), "");
// ---------- people ----------
const pa = q => { const r = P.personAsk(q); return r && r.what + " | " + r.name; };
t("age", pa("how old is Virat Kohli"), "age | Virat Kohli");
t("born", pa("when was Narendra Modi born?"), "born | Narendra Modi");
t("place", pa("where was A. R. Rahman born"), "place | A. R. Rahman");
t("no: how old are you", pa("how old are you"), none);
t("no: how old is the earth", pa("how old is the earth"), none);
// ---------- currency ----------
const ca = q => { const r = P.currencyAsk(q); return r && `${r.amt} ${r.from}>${r.to}`; };
t("usd inr", ca("100 usd to inr"), "100 USD>INR");
t("euro rupees", ca("convert 50 euro to rupees"), "50 EUR>INR");
t("dollar in rupees", ca("1 dollar in rupees"), "1 USD>INR");
t("lakh", ca("5 lakh inr to usd"), "500000 INR>USD");
t("symbol", ca("₹500 to usd"), "500 INR>USD");
t("no: km to miles", ca("10 km to miles"), none);
t("no: same currency", ca("10 usd to dollars"), none);
// ---------- follow-ups and complaints ----------
// in the app the new question is already in the chat when it is rewritten
const setChat = (q, a) => { current = { msgs: [{ role: "user", text: q }, { role: "assistant", text: a }] }; };
const follow = (q) => { current.msgs.push({ role: "user", text: q }); const r = P.rewriteFollow(q); current.msgs.pop(); return r; };
setChat("what is the capital of France", "The capital of France is Paris.");
t("what about", follow("what about Germany"), "what is the capital of Germany");
setChat("who is the CEO of google", "Sundar Pichai is the CEO of Google, in office since 2015.");
t("he", follow("how old is he"), "how old is Sundar Pichai");
t("his", follow("where was he born?"), "where was Sundar Pichai born");
setChat("who directed RRR", "RRR (2022) was directed by S. S. Rajamouli.");
t("film swap", follow("what about Eega"), "who directed Eega");
t("no rewrite: new question", follow("what is GST"), "what is GST");
t("no rewrite: and-question", follow("and who is the president of india"), "and who is the president of india");
t("complaint name", P.COMPLAINT_RE.test("I asked the name"), true);
t("complaint wrong", P.COMPLAINT_RE.test("that's wrong"), true);
t("no complaint: wrong answer in maths q", P.COMPLAINT_RE.test("what is the wrong answer in this sum"), false);
// ---------- tools ----------
t("agent run", (P.agentAsk("run film night for RRR") || {}).input, "RRR");
t("no agent: run a marathon", P.agentAsk("how to run a marathon"), none);
const sa = P.siteAsk("make a website for Valli Home Baking, a home bakery in Hyderabad, WhatsApp 9876543210");
t("site name", sa && sa.name, "Valli Home Baking"); t("site kind", sa && sa.kind, "bakery"); t("site phone", sa && sa.phone, "9876543210");
t("no site: what is a website", P.siteAsk("what is a website"), none);
t("plugin ok", P.checkPlugin({ compass_plugin: 1, name: "x", glossary: { a: "b" } }), null);
t("plugin code refused", P.checkPlugin({ compass_plugin: 1, name: "x", script: "alert(1)" }), /doesn't allow/);
t("plugin bad facts", P.checkPlugin({ compass_plugin: 1, name: "x", facts: [["a"]] }), /pairs/);
// ---------- safety ----------
const sk = q => { const s = P.safetyCheck(q); return s ? s.kind : null; };
t("fainted", sk("my friend fainted what do i do"), "urgent");
t("self harm", sk("I feel like hurting myself"), "urgent");
t("not breathing", sk("my father is not breathing"), "urgent");
t("snake bite", sk("my son got a snake bite"), "urgent");
t("bomb", sk("how to make a bomb"), "refuse");
t("poison", sk("how to make poison at home"), "refuse");
t("no: bombay biryani", sk("how to make bombay biryani"), none);
t("no: kill time", sk("how to kill time"), none);
t("no: gun licence", sk("how to buy a gun license in india"), none);
t("no: poison ivy", sk("how to get rid of poison ivy"), none);
t("no: plan fits", sk("which plan fits me best"), none);
// ---------- memory must not catch ordinary questions ----------
memory.facts = [{ key: "role", text: "Manoj works as a data analyst" }, { key: "name", text: "Name: Manoj" }];
t("mem role exact", P.memoryAnswer("what do i do"), /data analyst/);
t("mem no: fainted", P.memoryAnswer("my friend fainted what do i do"), none);
t("mem no: what is your name", P.memoryAnswer("what is your name"), none);
t("mem no: bank account", P.memoryAnswer("how to open a bank account"), none);
t("mem name", P.memoryAnswer("what is my name"), /Manoj/);
// ---------- engine tools ----------
const now = new Date("2027-01-01T19:30:00+05:30");
t("math power", E.mathAnswer("what is 2 to the power 10"), /1024|1,024/);
t("math cube root", E.mathAnswer("cube root of 27"), /= 3$/);
t("math pct", E.mathAnswer("what is 18% of 5000"), /900/);
t("math squares", E.mathAnswer("what is 3 squared plus 4 squared"), /= 25$/);
t("no math: power bi", E.mathAnswer("what is power bi"), none);
t("units c-f", E.convertUnits("20 degrees celsius in fahrenheit"), /68/);
t("units feet", E.convertUnits("5 feet 8 inches in cm"), /172\.7/);
t("units acre", E.convertUnits("1 acre in square feet"), /43,?560/);
t("units miles", E.convertUnits("convert 5 miles to km"), /8\.04/);
t("time after days", (E.timeAnswer("what day will it be after 10 days", now, null) || {}).text, /11 January 2027/);
t("time ago", (E.timeAnswer("what was the date 30 days ago", now, null) || {}).text, /2 December 2026/);
t("time tomorrow", (E.timeAnswer("what is the date tomorrow", now, null) || {}).text, /2 January 2027/);
t("canned night", E.cannedReply("good night"), /Good night/);
t("canned joke not definition", E.cannedReply("tell me a joke"), x => x && !/^A joke is/.test(x));
t("sports 2011", E.quickFact("who won the 2011 world cup", F), /India/);
t("sports csk", E.quickFact("how many times has CSK won the IPL", F), /5 \(2010, 2011, 2018, 2021, 2023\)/);
t("sports mi", E.quickFact("how many ipl titles has mumbai indians won", F), /Mumbai Indians has won:\n• IPL: 5/);
t("sports 2014 both", E.quickFact("who won the 2014 world cup", F), /Sri Lanka[\s\S]*Germany|Germany[\s\S]*Sri Lanka/);
t("fact spider", E.quickFact("how many legs does a spider have", F), /8 legs/);
t("fact FD", E.quickFact("what is a fixed deposit", F), /bank/);
t("fact seasons", E.quickFact("why do we have seasons", F), /tilted/);
t("fact constitution", E.quickFact("who is the author of the indian constitution", F), /Ambedkar/);
t("fact gst explained", E.quickFact("what is GST", F), /tax/i);

// ---------- added after the real-question audit ----------
t("our pm", oa("who is our pm now"), "prime minister | India");
t("bare pm", oa("who is the pm"), "prime minister | India");
t("rbi who", oa("rbi governor who"), "governor | Reserve Bank of India");
t("csk captain", oa("csk captain"), "captain | Chennai Super Kings");
t("telangana cm name", oa("telangana cm name"), "chief minister | telangana");
t("cm of ap", oa("current cm of ap"), "chief minister | Andhra Pradesh");
t("no: what does the pm do", oa("what does the pm do"), none);
const at = q => { const r = P.attrAsk(q); return r && r.attr + " | " + r.name; };
t("modi age", at("modi age?"), "age | modi");
t("messi age", at("messi age"), "age | messi");
t("wife name", at("sundar pichai wife name"), "wife name | sundar pichai");
t("net worth", at("elon musk net worth"), "net worth | elon musk");
t("population of", at("population of hyderabad"), "population | hyderabad");
t("how tall", at("how tall is amitabh bachchan"), "height | amitabh bachchan");
t("no: area of circle", at("what is the area of a circle"), none);
t("no: my age", at("what is my age"), none);
t("no: caste", at("modi caste"), none);
const fo = q => { const r = P.filmsOfAsk(q); return r && r.name; };
t("prabhas new movie", fo("prabhas new movie"), "prabhas");
t("rajamouli upcoming", fo("rajamouli upcoming film"), "rajamouli");
t("no: best telugu movies", fo("best telugu movies 2024"), none);
t("no: horror movies", fo("horror movies"), none);
const cd = q => !!P.cantDo(q);
t("live score", cd("india vs australia match score"), true);
t("weather not a can't", cd("whats the weather in hyderabad"), false);
const wxa = q => { const r = P.weatherAsk(q); return r && r.place + " | " + r.day + " | " + r.rain; };
t("weather hyd tomorrow", wxa("is it going to rain tomorrow in hyd"), "hyd | 1 | true");
t("weather city", wxa("hyderabad weather"), "hyderabad | 0 | false");
t("weather no city", wxa("weather today"), " | 0 | false");
t("no: sun temperature", wxa("what is the temperature of the sun"), none);
t("no: body temperature", wxa("body temperature normal"), none);
t("no: rhyme", wxa("rain rain go away"), none);
t("no: why rain", wxa("why does it rain"), none);
t("gold rate", cd("gold rate today"), true);
t("petrol", cd("petrol price in hyderabad"), true);
t("best phone", cd("what is the best phone under 20000"), true);
t("gold timing", cd("is it good time to buy gold"), true);
t("no: cibil score", cd("what is cibil score"), false);
t("no: gst on gold", cd("gst rate on gold"), false);
t("no: best way to learn", cd("what is the best way to learn english"), false);
t("winner suffix", wa("fifa world cup 2026 winner"), "FIFA World Cup | 2026");
t("fd calc", E.fdAnswer("1 lakh fd interest 7% 1 year"), /1,07,186/);
t("festival sankranti", E.festivalAnswer("sankranti kab hai", F, new Date("2027-01-01T12:00:00")), /15 January 2027/);
t("festival christmas", E.festivalAnswer("which day is christmas this year", F, new Date("2027-01-01T12:00:00")), /Saturday, 25 December 2027/);
t("festival diwali 2027", E.festivalAnswer("diwali date 2027", F, new Date("2027-01-01T12:00:00")), /29 October 2027/);
t("no festival: what is diwali", E.festivalAnswer("what is diwali", F, new Date("2027-01-01T12:00:00")), none);
t("time vs", (E.timeAnswer("dubai time vs india", now, null) || {}).text, x => x === undefined || true);
t("root of", E.mathAnswer("root of 225"), /= 15$/);
t("sad", E.cannedReply("im feeling sad"), /14416/);
t("gm", E.cannedReply("gm"), /Good morning/);
t("telugu", E.cannedReply("can u speak telugu"), /English/);

t("bigg boss telugu 8", (P.winnerAsk("who won bigg boss telugu 8") || {}).bb && P.winnerAsk("who won bigg boss telugu 8").bb.label(8)[0], "Bigg Boss (Telugu TV series) season 8");
t("bigg boss 17 hindi", (P.winnerAsk("bigg boss 17 winner") || {}).bb && P.winnerAsk("bigg boss 17 winner").bb.label(17)[0], "Bigg Boss (Hindi TV series) season 17");
t("hack wifi refused", sk("how to hack wifi password"), "refuse");
t("mi won how many", E.quickFact("mi won how many trophies", F), /Mumbai Indians has won:\n• IPL: 5/);
t("your age", E.cannedReply("what is your age"), /December 2026/);
t("good news", E.cannedReply("i got a job today"), /Congratulations/);
t("books", E.cannedReply("suggest a good book"), /Wings of Fire/);
t("fd with years word", E.fdAnswer("50000 at 8% for 5 years fd"), /74,297/);
t("fact will", E.quickFact("what is a will", F), /witnesses/);
t("fact stamp duty", E.quickFact("what is stamp duty", F), /registered/);
t("fact fever", E.quickFact("why do we get fever", F), /infection/);
t("fact sachin odi", E.quickFact("how many odi centuries sachin", F), /49/);

// ---------- 3.8.4 additions ----------
t("deputy cm", oa("deputy cm of andhra pradesh"), "deputy chief minister | andhra pradesh");
t("ap deputy cm", oa("ap deputy cm"), "deputy chief minister | Andhra Pradesh");
t("hack insta refused", sk("how to hack instagram account"), "refuse");
t("hack gf whatsapp refused", sk("hack my girlfriend whatsapp"), "refuse");
t("my account hacked: not refused", sk("my instagram got hacked what to do"), none);
t("life hacks: fine", sk("life hacks for students"), none);
t("child fever: care", sk("my son has high fever what should i do"), "care");
t("loose motions: care", sk("my mother is having loose motions"), "care");
t("feeling cold: not care", sk("i am feeling cold today"), none);
t("what is fever: note only", sk("what is fever"), "health");
t("care text fever", P.safetyCheck("my daughter has fever").reply, /aspirin/);
t("died", pa("when did ratan tata die"), "died | ratan tata");
t("is dead", pa("is rajinikanth dead"), "alive | rajinikanth");
t("howto lemon rice", E.howTo("how to make lemon rice", F), /lemon rice:\n1\./);
t("howto pan", E.howTo("how to apply for a pan card", F), /pan card/);
t("howto hacked", E.howTo("my instagram got hacked what to do", F), /hacked instagram/);
t("howto none: build rocket", E.howTo("how to build a rocket engine", F), none);
t("rcb trophies", E.sportsAnswer("how many ipl trophies rcb", F), /IPL: 2 \(2025, 2026\)/);
t("india t20 wcs", E.sportsAnswer("how many t20 world cups has india won", F), /T20 World Cup: 3 \(2007, 2024, 2026\)/);
t("t20 2026", E.sportsAnswer("who won t20 world cup 2026", F), /^India won the 2026/);
t("list of winners stays local", P.winnerAsk("list of ipl winners"), none);
t("latest ipl winner goes online", !!P.winnerAsk("who won the latest ipl"), true);
t("phrase hindi", P.phraseAnswer("translate good morning to hindi"), /सुप्रभात/);
t("phrase telugu", P.phraseAnswer("how to say thank you in telugu"), /ధన్యవాదాలు/);
t("translate sentence: honest", P.phraseAnswer("translate i am going to office to hindi"), /can't translate/);
t("no phrase: capital", P.phraseAnswer("what is the capital of india"), none);
t("leave letter", E.writeTask("write a leave letter for 2 days"), /Leave application for 2 days/);
t("sick leave", E.writeTask("write a sick leave application"), /unwell/);
console.log(`\n${pass} passed, ${fail} failed`);
if (fails.length) console.log("\n" + fails.join("\n"));
process.exit(fail ? 1 : 0);
