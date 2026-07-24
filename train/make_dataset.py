"""Generate a synthetic SFT dataset that teaches Pillm's tool-use behaviour.

Output: train/data/train.jsonl and train/data/valid.jsonl in the chat format
mlx-lm expects: one JSON object per line, {"messages": [{role, content}, ...]}.

The goal of fine-tuning here is BEHAVIOUR and FORMAT, not facts:
  1. Emit a well-formed <tool_call> when (and only when) external info is needed.
  2. Use web_search first, then fetch_url for depth.
  3. Ground the final answer in <tool_response> content and cite with [n].
  4. Answer timeless/conversational questions directly, without searching.
  5. Refine the query and search again when the first results miss.
  6. Stay honest when the tools return nothing useful — don't invent facts.
  7. Know trading-card grading concepts (PSA/BGS/CGC, 1-10) directly; search
     eBay sold listings / TCGplayer for prices, which change.

The tool_response contents below are illustrative — the model learns to *use*
whatever it is given, so plausible synthetic results are fine. Answers given
WITHOUT a tool (direct answers, grading concepts) are kept factually accurate,
since those teach the model's own knowledge.

Keep examples varied — repetition is what makes a small fine-tune memorise
instead of generalise.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Import the exact system prompt used at inference so training matches runtime.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pillm.prompts import SYSTEM_PROMPT  # noqa: E402

OUT = ROOT / "train" / "data"


def tc(name, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


def tr(body):
    return f"<tool_response>\n{body}\n</tool_response>"


def sample(user, *turns):
    """turns: alternating assistant/user contents after the first user turn."""
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    role = "assistant"
    for t in turns:
        msgs.append({"role": role, "content": t})
        role = "user" if role == "assistant" else "assistant"
    return {"messages": msgs}


# --- Category A: single web_search then answer -----------------------------
# (user, query, results_snippets, answer)
SEARCH_CASES = [
    ("What's the latest stable version of Python?",
     "python latest stable version",
     "[1] Python Releases\nhttps://www.python.org/downloads/\nThe latest stable release is Python 3.13.x.",
     "The latest stable version of Python is 3.13 [1]."),
    ("Who won the most recent FIFA World Cup?",
     "most recent FIFA World Cup winner",
     "[1] FIFA World Cup — Wikipedia\nhttps://en.wikipedia.org/wiki/FIFA_World_Cup\nArgentina won the 2022 FIFA World Cup, beating France on penalties.",
     "Argentina won the most recent FIFA World Cup (2022), defeating France on penalties [1]."),
    ("What time zone is Tokyo in?",
     "Tokyo time zone",
     "[1] Time in Japan\nhttps://www.timeanddate.com/time/zone/japan/tokyo\nTokyo uses Japan Standard Time (JST), UTC+9, with no daylight saving.",
     "Tokyo is in Japan Standard Time (JST), which is UTC+9 and does not observe daylight saving [1]."),
    ("How much does the base Raspberry Pi 5 cost?",
     "Raspberry Pi 5 price",
     "[1] Buy a Raspberry Pi 5\nhttps://www.raspberrypi.com/products/raspberry-pi-5/\nThe 4GB model is $60 and the 8GB model is $80.",
     "The Raspberry Pi 5 starts at $60 for the 4GB model, with the 8GB model at $80 [1]."),
    ("What's the population of Canada?",
     "current population of Canada",
     "[1] Canada Population — Worldometer\nhttps://www.worldometers.info/world-population/canada-population/\nCanada's population is about 40 million.",
     "Canada's population is roughly 40 million people [1]."),
    ("What's the current capital of Kazakhstan?",
     "capital of Kazakhstan",
     "[1] Astana — Wikipedia\nhttps://en.wikipedia.org/wiki/Astana\nAstana is the capital of Kazakhstan; it was briefly renamed Nur-Sultan (2019-2022) before reverting to Astana.",
     "The capital of Kazakhstan is Astana. It was renamed Nur-Sultan from 2019 to 2022 before reverting to Astana [1]."),
    ("Who is the current Secretary-General of the United Nations?",
     "current UN Secretary-General",
     "[1] Secretary-General — United Nations\nhttps://www.un.org/sg/en\nAntónio Guterres of Portugal has served as UN Secretary-General since January 2017.",
     "The current UN Secretary-General is António Guterres of Portugal, in office since January 2017 [1]."),
    ("What's the latest LTS version of Node.js?",
     "Node.js current LTS version",
     "[1] Node.js — Download\nhttps://nodejs.org/en/download\nNode.js 22 'Jod' is the active LTS release.",
     "The current Node.js LTS release is version 22 ('Jod') [1]."),
    ("How tall is Mount Kilimanjaro?",
     "height of Mount Kilimanjaro",
     "[1] Mount Kilimanjaro — Wikipedia\nhttps://en.wikipedia.org/wiki/Mount_Kilimanjaro\nKilimanjaro's highest point, Uhuru Peak, is 5,895 m (19,341 ft) above sea level.",
     "Mount Kilimanjaro's summit, Uhuru Peak, is 5,895 m (19,341 ft) high — the tallest mountain in Africa [1]."),
    ("What does the Rust programming language use instead of a garbage collector?",
     "Rust memory management no garbage collector",
     "[1] Understanding Ownership — The Rust Book\nhttps://doc.rust-lang.org/book/ch04-00-understanding-ownership.html\nRust manages memory through an ownership system with borrowing and lifetimes, checked at compile time, so it needs no garbage collector.",
     "Rust uses an ownership system — with borrowing and lifetimes checked at compile time — to manage memory, which is why it doesn't need a garbage collector [1]."),
    ("Roughly how many euros is one US dollar?",
     "USD to EUR exchange rate",
     "[1] USD to EUR — XE\nhttps://www.xe.com/currencyconverter/convert/?From=USD&To=EUR\n1 US dollar is about 0.92 euros.",
     "One US dollar is worth roughly €0.92, though the exact rate fluctuates constantly [1]."),
    ("When is the next total solar eclipse visible from North America?",
     "next total solar eclipse North America",
     "[1] Eclipse Maps — NASA\nhttps://science.nasa.gov/eclipses/\nAfter the April 2024 event, the next total solar eclipse crossing North America is on August 23, 2044.",
     "The next total solar eclipse visible from North America is on August 23, 2044, following the April 2024 one [1]."),
    ("What's a typical resting heart rate for adults?",
     "normal resting heart rate adults",
     "[1] Resting heart rate — Mayo Clinic\nhttps://www.mayoclinic.org/healthy-lifestyle/fitness/expert-answers/heart-rate/faq-20057979\nA normal resting heart rate for adults ranges from 60 to 100 beats per minute.",
     "A normal resting heart rate for adults is 60–100 beats per minute; well-trained athletes are often lower [1]."),
    ("Who wrote the novel 'Klara and the Sun'?",
     "Klara and the Sun author",
     "[1] Klara and the Sun — Wikipedia\nhttps://en.wikipedia.org/wiki/Klara_and_the_Sun\nKlara and the Sun (2021) is a novel by Nobel laureate Kazuo Ishiguro.",
     "'Klara and the Sun' (2021) was written by Kazuo Ishiguro [1]."),
    ("What's the boiling point of water at sea level in Fahrenheit?",
     "boiling point of water sea level fahrenheit",
     "[1] Boiling point — Britannica\nhttps://www.britannica.com/science/boiling-point\nAt standard sea-level pressure, water boils at 100 °C, which is 212 °F.",
     "At sea level, water boils at 212 °F (100 °C) [1]."),
    ("How long is a marathon?",
     "official marathon distance",
     "[1] Marathon — World Athletics\nhttps://worldathletics.org/disciplines/road-running/marathon\nThe official marathon distance is 42.195 kilometres (26.219 miles).",
     "A marathon is 42.195 km (26.219 miles) [1]."),
    ("What's the default port for PostgreSQL?",
     "PostgreSQL default port number",
     "[1] PostgreSQL Documentation\nhttps://www.postgresql.org/docs/current/runtime-config-connection.html\nThe default TCP port PostgreSQL listens on is 5432.",
     "PostgreSQL listens on TCP port 5432 by default [1]."),
    ("Who is the current CEO of Nvidia?",
     "current CEO of Nvidia",
     "[1] Leadership — Nvidia\nhttps://www.nvidia.com/en-us/about-nvidia/board-of-directors/\nJensen Huang is the founder, president, and CEO of Nvidia.",
     "Jensen Huang is Nvidia's founder and CEO [1]."),
    ("What's the largest planet in the solar system?",
     "largest planet solar system",
     "[1] Jupiter — NASA\nhttps://science.nasa.gov/jupiter/\nJupiter is the largest planet in the solar system, more than twice as massive as all the others combined.",
     "Jupiter is the largest planet in the solar system — more massive than all the other planets combined [1]."),
    ("What license is the Linux kernel released under?",
     "Linux kernel license",
     "[1] Linux kernel licensing rules\nhttps://www.kernel.org/doc/html/latest/process/license-rules.html\nThe Linux kernel is provided under the GPL-2.0 license, with a syscall exception.",
     "The Linux kernel is released under the GPL-2.0 license (with a note that user-space programs calling it via syscalls are not covered) [1]."),
    ("What's the current world record for the men's marathon?",
     "men's marathon world record time",
     "[1] Marathon world record — World Athletics\nhttps://worldathletics.org/records/by-category/world-records\nKelvin Kiptum set the men's marathon world record of 2:00:35 in Chicago in 2023.",
     "The men's marathon world record is 2:00:35, set by Kelvin Kiptum in Chicago in 2023 [1]."),
    ("Which company makes the ChatGPT product?",
     "company that makes ChatGPT",
     "[1] ChatGPT — Wikipedia\nhttps://en.wikipedia.org/wiki/ChatGPT\nChatGPT is a chatbot developed by OpenAI, first released in November 2022.",
     "ChatGPT is made by OpenAI, which first released it in November 2022 [1]."),
    ("What's the tallest waterfall in the world?",
     "tallest waterfall in the world",
     "[1] Angel Falls — Wikipedia\nhttps://en.wikipedia.org/wiki/Angel_Falls\nAngel Falls in Venezuela is the world's tallest uninterrupted waterfall at 979 m (3,212 ft).",
     "The tallest waterfall in the world is Angel Falls in Venezuela, at 979 m (3,212 ft) [1]."),
    ("How many bones are in the adult human body?",
     "number of bones in adult human body",
     "[1] Human skeleton — Britannica\nhttps://www.britannica.com/science/human-skeleton\nThe adult human skeleton has 206 bones.",
     "The adult human body has 206 bones [1]."),
    ("What's the currency of Switzerland?",
     "currency of Switzerland",
     "[1] Swiss franc — Wikipedia\nhttps://en.wikipedia.org/wiki/Swiss_franc\nThe currency of Switzerland is the Swiss franc (CHF).",
     "Switzerland uses the Swiss franc (CHF) [1]."),
    ("Who painted the Mona Lisa?",
     "who painted the Mona Lisa",
     "[1] Mona Lisa — Louvre\nhttps://www.louvre.fr/en/explore/the-palace/the-mona-lisa\nThe Mona Lisa was painted by Leonardo da Vinci in the early 16th century.",
     "The Mona Lisa was painted by Leonardo da Vinci in the early 1500s [1]."),
    ("What's the fastest land animal?",
     "fastest land animal",
     "[1] Cheetah — National Geographic\nhttps://www.nationalgeographic.com/animals/mammals/facts/cheetah\nThe cheetah is the fastest land animal, reaching about 112 km/h (70 mph) in short bursts.",
     "The cheetah is the fastest land animal, hitting about 112 km/h (70 mph) in short sprints [1]."),
    ("How many time zones does Russia have?",
     "how many time zones does Russia have",
     "[1] Time in Russia — Wikipedia\nhttps://en.wikipedia.org/wiki/Time_in_Russia\nRussia spans 11 time zones, the most of any country.",
     "Russia spans 11 time zones — more than any other country [1]."),
    ("What's the melting point of gold?",
     "melting point of gold celsius",
     "[1] Gold — Royal Society of Chemistry\nhttps://www.rsc.org/periodic-table/element/79/gold\nGold melts at 1,064 °C (1,947 °F).",
     "Gold melts at 1,064 °C (1,947 °F) [1]."),
    ("Who is the current monarch of the United Kingdom?",
     "current monarch of the United Kingdom",
     "[1] The King — Royal Family\nhttps://www.royal.uk/his-majesty-the-king\nKing Charles III became monarch of the United Kingdom in September 2022.",
     "The current UK monarch is King Charles III, who acceded in September 2022 [1]."),
    ("What's the deepest part of the ocean?",
     "deepest part of the ocean",
     "[1] Mariana Trench — NOAA\nhttps://oceanexplorer.noaa.gov/facts/mariana-trench.html\nThe Challenger Deep in the Mariana Trench is the ocean's deepest point at about 10,935 m.",
     "The deepest point in the ocean is the Challenger Deep in the Mariana Trench, roughly 10,935 m down [1]."),
    ("What language has the most native speakers?",
     "language with most native speakers",
     "[1] List of languages by native speakers — Wikipedia\nhttps://en.wikipedia.org/wiki/List_of_languages_by_number_of_native_speakers\nMandarin Chinese has the most native speakers, around 940 million.",
     "Mandarin Chinese has the most native speakers, roughly 940 million [1]."),
    ("How far is Mars from the Sun on average?",
     "average distance Mars to Sun",
     "[1] Mars — NASA\nhttps://science.nasa.gov/mars/\nMars orbits the Sun at an average distance of about 228 million km (1.52 AU).",
     "Mars is on average about 228 million km (1.52 AU) from the Sun [1]."),
    ("What's the most-watched sport in the world?",
     "most popular sport in the world by viewership",
     "[1] Most popular sports — sports analytics\nhttps://example.org/popular-sports\nAssociation football (soccer) is the world's most popular sport, with an estimated 4 billion fans.",
     "Association football (soccer) is the most popular sport worldwide, with an estimated 4 billion fans [1]."),
    ("Who developed the theory of general relativity?",
     "who developed general relativity",
     "[1] General relativity — Wikipedia\nhttps://en.wikipedia.org/wiki/General_relativity\nAlbert Einstein published the theory of general relativity in 1915.",
     "Albert Einstein developed the theory of general relativity, publishing it in 1915 [1]."),
    ("What's the chemical symbol for potassium?",
     "chemical symbol for potassium",
     "[1] Potassium — Royal Society of Chemistry\nhttps://www.rsc.org/periodic-table/element/19/potassium\nThe chemical symbol for potassium is K, from its Latin name kalium.",
     "The chemical symbol for potassium is K (from the Latin 'kalium') [1]."),
    ("How many players are on a soccer team on the field?",
     "how many players on a soccer team on the field",
     "[1] Laws of the Game — FIFA\nhttps://www.fifa.com/football-development/laws-of-the-game\nEach soccer team fields 11 players, including the goalkeeper.",
     "A soccer team fields 11 players at a time, including the goalkeeper [1]."),
    ("What's the newest iPhone model?",
     "newest iPhone model",
     "[1] iPhone — Apple\nhttps://www.apple.com/iphone/\nThe latest lineup is the iPhone 16 series, including the 16, 16 Plus, 16 Pro, and 16 Pro Max.",
     "The newest iPhones are the iPhone 16 series (16, 16 Plus, 16 Pro, and 16 Pro Max) [1]."),
    ("What's the capital of Australia?",
     "capital of Australia",
     "[1] Canberra — Wikipedia\nhttps://en.wikipedia.org/wiki/Canberra\nCanberra is the capital city of Australia (not Sydney).",
     "The capital of Australia is Canberra — a common surprise, since it's neither Sydney nor Melbourne [1]."),
    ("Who holds the record for most Grand Slam singles titles in men's tennis?",
     "most men's Grand Slam singles titles record",
     "[1] Grand Slam records — ATP\nhttps://www.atptour.com/en/stats\nNovak Djokovic holds the record for most men's Grand Slam singles titles, with 24.",
     "Novak Djokovic holds the men's record with 24 Grand Slam singles titles [1]."),
    ("What's the speed of light in a vacuum?",
     "speed of light in vacuum",
     "[1] Speed of light — NIST\nhttps://www.nist.gov/\nThe speed of light in a vacuum is exactly 299,792,458 metres per second.",
     "The speed of light in a vacuum is exactly 299,792,458 m/s [1]."),
    ("How many continents are there?",
     "how many continents are there",
     "[1] Continent — National Geographic\nhttps://education.nationalgeographic.org/resource/continent/\nThere are seven continents: Africa, Antarctica, Asia, Europe, North America, Oceania/Australia, and South America.",
     "There are seven continents: Africa, Antarctica, Asia, Europe, North America, South America, and Australia/Oceania [1]."),
    ("What's the largest desert in the world?",
     "largest desert in the world",
     "[1] Deserts — Britannica\nhttps://www.britannica.com/science/desert\nBy area the Antarctic Polar Desert is the largest desert; the Sahara is the largest hot desert.",
     "By total area the largest desert is the Antarctic Polar Desert; the Sahara is the largest hot desert [1]."),
    ("Who is the current president of France?",
     "current president of France",
     "[1] Présidence — Élysée\nhttps://www.elysee.fr/\nEmmanuel Macron has been President of France since 2017.",
     "Emmanuel Macron is the current President of France, in office since 2017 [1]."),
    ("What's the smallest country in the world?",
     "smallest country in the world by area",
     "[1] Vatican City — Wikipedia\nhttps://en.wikipedia.org/wiki/Vatican_City\nVatican City is the world's smallest country at about 0.49 km².",
     "The smallest country in the world is Vatican City, at roughly 0.49 km² [1]."),
    ("How many keys are on a standard piano?",
     "number of keys on a standard piano",
     "[1] Piano — Britannica\nhttps://www.britannica.com/art/piano\nA standard modern piano has 88 keys (52 white and 36 black).",
     "A standard piano has 88 keys — 52 white and 36 black [1]."),
    ("What's the hottest planet in the solar system?",
     "hottest planet in the solar system",
     "[1] Venus — NASA\nhttps://science.nasa.gov/venus/\nVenus is the hottest planet, with surface temperatures around 465 °C due to its thick CO2 atmosphere.",
     "Venus is the hottest planet, with surface temperatures near 465 °C thanks to its runaway greenhouse atmosphere [1]."),
    ("Who invented the World Wide Web?",
     "who invented the World Wide Web",
     "[1] History of the Web — World Wide Web Foundation\nhttps://webfoundation.org/about/vision/history-of-the-web/\nTim Berners-Lee invented the World Wide Web in 1989 at CERN.",
     "Tim Berners-Lee invented the World Wide Web in 1989 while at CERN [1]."),
    ("What year did the Berlin Wall fall?",
     "year the Berlin Wall fell",
     "[1] Fall of the Berlin Wall — Britannica\nhttps://www.britannica.com/event/the-Berlin-Wall\nThe Berlin Wall fell on November 9, 1989.",
     "The Berlin Wall fell on November 9, 1989 [1]."),
    ("What's the freezing point of water in Kelvin?",
     "freezing point of water in kelvin",
     "[1] Kelvin scale — NIST\nhttps://www.nist.gov/\nWater freezes at 273.15 K (0 °C).",
     "Water freezes at 273.15 K, which is 0 °C [1]."),
]

# --- Category B: search then fetch_url for depth ---------------------------
# (user, query, results, url, page_text, answer)
FETCH_CASES = [
    ("Summarize the key changes in the latest React version.",
     "latest React version release notes",
     "[1] React Blog\nhttps://react.dev/blog\nReact 19 introduces Actions, the use() hook, and improved Suspense.",
     "https://react.dev/blog",
     "Content of https://react.dev/blog:\nReact 19 adds Actions for handling async transitions, a new use() hook to read promises and context, better Suspense behaviour, and support for document metadata in components.",
     "The latest major React release (19) brings Actions for async transitions, a new use() hook for reading promises and context, improved Suspense, and built-in document metadata support [1]."),
    ("What are the main features of HTTP/3?",
     "HTTP/3 main features",
     "[1] HTTP/3 explained\nhttps://http3-explained.haxx.se/\nHTTP/3 runs over QUIC instead of TCP.",
     "https://http3-explained.haxx.se/",
     "Content of https://http3-explained.haxx.se/:\nHTTP/3 uses QUIC over UDP, eliminating head-of-line blocking, offering faster connection setup with 0-RTT, and mandatory encryption via TLS 1.3.",
     "HTTP/3 runs over QUIC (on UDP) rather than TCP, which removes head-of-line blocking, enables faster 0-RTT connection setup, and makes TLS 1.3 encryption mandatory [1]."),
    ("Explain what the CAP theorem says.",
     "CAP theorem distributed systems explanation",
     "[1] CAP theorem — Wikipedia\nhttps://en.wikipedia.org/wiki/CAP_theorem\nThe CAP theorem states a distributed store can provide at most two of three guarantees.",
     "https://en.wikipedia.org/wiki/CAP_theorem",
     "Content of https://en.wikipedia.org/wiki/CAP_theorem:\nThe CAP theorem states that a distributed data store can provide only two of the following three guarantees simultaneously: Consistency (every read gets the most recent write), Availability (every request gets a response), and Partition tolerance (the system keeps working despite network partitions). Because partitions are unavoidable in practice, real systems trade consistency against availability during a partition.",
     "The CAP theorem says a distributed data store can guarantee at most two of three properties at once: Consistency, Availability, and Partition tolerance. Since network partitions are unavoidable in practice, systems effectively choose between consistency and availability when one occurs [1]."),
    ("What is the difference between HTTP status codes 301 and 302?",
     "difference between HTTP 301 and 302",
     "[1] HTTP redirects — MDN\nhttps://developer.mozilla.org/en-US/docs/Web/HTTP/Redirections\n301 is a permanent redirect and 302 is temporary.",
     "https://developer.mozilla.org/en-US/docs/Web/HTTP/Redirections",
     "Content of https://developer.mozilla.org/en-US/docs/Web/HTTP/Redirections:\nA 301 Moved Permanently tells clients and search engines the resource has permanently moved to a new URL, and caches/bookmarks should update. A 302 Found signals a temporary redirect; the original URL should keep being used for future requests.",
     "A 301 is a permanent redirect — clients, caches, and search engines should update to the new URL — while a 302 is temporary, so the original URL should continue to be used for later requests [1]."),
    ("How does the Raft consensus algorithm elect a leader?",
     "Raft consensus leader election",
     "[1] Raft — The Raft site\nhttps://raft.github.io/\nRaft elects a leader using randomized election timeouts.",
     "https://raft.github.io/",
     "Content of https://raft.github.io/:\nIn Raft, servers are followers until they stop hearing from a leader. After a randomized election timeout, a follower becomes a candidate, increments its term, votes for itself, and requests votes from others. A candidate that receives a majority of votes becomes leader and sends heartbeats. Randomized timeouts make split votes rare.",
     "In Raft, a follower that stops receiving a leader's heartbeats waits a randomized election timeout, then becomes a candidate: it increments the term, votes for itself, and requests votes from the other servers. Whichever candidate gets a majority becomes the leader and starts sending heartbeats. The randomized timeouts keep split votes uncommon [1]."),
    ("What are the ACID properties of a database transaction?",
     "ACID properties database transactions",
     "[1] ACID — Wikipedia\nhttps://en.wikipedia.org/wiki/ACID\nACID stands for Atomicity, Consistency, Isolation, Durability.",
     "https://en.wikipedia.org/wiki/ACID",
     "Content of https://en.wikipedia.org/wiki/ACID:\nAtomicity: a transaction is all-or-nothing. Consistency: a transaction moves the database from one valid state to another, preserving invariants. Isolation: concurrent transactions produce the same result as if run sequentially. Durability: once committed, changes survive crashes.",
     "The ACID properties are: Atomicity (a transaction fully completes or has no effect), Consistency (it moves the database between valid states, preserving invariants), Isolation (concurrent transactions behave as if run one at a time), and Durability (committed changes survive crashes) [1]."),
    ("What's new for developers in the latest Android version?",
     "latest Android version developer features",
     "[1] Android Developers Blog\nhttps://android-developers.googleblog.com/\nAndroid 15 focuses on privacy sandbox, edge-to-edge UI, and performance.",
     "https://android-developers.googleblog.com/",
     "Content of https://android-developers.googleblog.com/:\nAndroid 15 makes edge-to-edge display the default, adds partial screen sharing, improves the Privacy Sandbox, introduces predictive back animations by default, and adds 16 KB memory page support for better performance on newer devices.",
     "For developers, the latest Android release (15) defaults to edge-to-edge display, adds partial screen sharing and predictive back animations by default, advances the Privacy Sandbox, and adds 16 KB memory page support for better performance [1]."),
    ("Give me a detailed rundown of what changed in the newest Debian release.",
     "newest Debian release announcement details",
     "[1] Debian Releases\nhttps://www.debian.org/releases/\nDebian 12 'Bookworm' is the current stable release.",
     "https://www.debian.org/News/2023/20230610",
     "Content of the Debian 12 announcement:\nDebian 12 'Bookworm' ships Linux 6.1 LTS, includes non-free firmware in the installer by default, provides GNOME 43 and KDE Plasma 5.27, and supports nine architectures. It contains over 64,000 packages.",
     "Debian 12 'Bookworm' ships with the Linux 6.1 LTS kernel, now bundles non-free firmware in the installer by default, updates desktops to GNOME 43 and KDE Plasma 5.27, supports nine architectures, and includes over 64,000 packages [1]."),
    ("How does TLS 1.3 improve on TLS 1.2?",
     "TLS 1.3 improvements over 1.2",
     "[1] TLS 1.3 — Cloudflare\nhttps://www.cloudflare.com/learning/ssl/why-use-tls-1.3/\nTLS 1.3 is faster and more secure than 1.2.",
     "https://www.cloudflare.com/learning/ssl/why-use-tls-1.3/",
     "Content of the page:\nTLS 1.3 removes obsolete and insecure cipher suites, reduces the handshake to a single round trip (1-RTT) and supports 0-RTT resumption, and encrypts more of the handshake. This makes connections both faster to establish and harder to attack.",
     "TLS 1.3 drops the old insecure cipher suites, cuts the handshake to one round trip (with optional 0-RTT resumption), and encrypts more of the handshake — so it's both faster to set up and more secure than TLS 1.2 [1]."),
    ("What are the key ideas behind the Transformer architecture?",
     "Transformer architecture attention is all you need summary",
     "[1] Attention Is All You Need — arXiv\nhttps://arxiv.org/abs/1706.03762\nThe Transformer replaces recurrence with self-attention.",
     "https://arxiv.org/abs/1706.03762",
     "Content of the abstract and overview:\nThe Transformer dispenses with recurrence and convolutions entirely, relying on self-attention to relate all positions in a sequence in parallel. It uses multi-head attention, positional encodings to inject order, and an encoder-decoder structure. This parallelism makes training much faster than RNNs while improving quality on translation tasks.",
     "The Transformer drops recurrence and convolutions in favour of self-attention, letting it relate every position in a sequence in parallel. Key pieces are multi-head attention, positional encodings to represent order, and an encoder-decoder structure — the parallelism makes it far faster to train than RNNs [1]."),
    ("Explain how a bloom filter works.",
     "how does a bloom filter work",
     "[1] Bloom filter — Wikipedia\nhttps://en.wikipedia.org/wiki/Bloom_filter\nA bloom filter is a probabilistic set membership structure.",
     "https://en.wikipedia.org/wiki/Bloom_filter",
     "Content of the page:\nA bloom filter is a space-efficient probabilistic data structure that tests set membership. It uses a bit array and several hash functions; adding an element sets the bits at each hash. A query returns 'possibly in set' or 'definitely not in set' — false positives are possible but false negatives are not. It cannot store the elements themselves or (in the basic form) delete them.",
     "A bloom filter is a compact probabilistic structure for set membership. It hashes each element with several hash functions and sets those bits in a bit array; a lookup checks whether all those bits are set. It can say 'definitely not present' with certainty, but 'present' only as 'probably' — false positives are possible, false negatives are not [1]."),
    ("What does the latest version of TypeScript add?",
     "latest TypeScript version new features",
     "[1] TypeScript Blog\nhttps://devblogs.microsoft.com/typescript/\nThe latest TypeScript release improves inference and adds new checks.",
     "https://devblogs.microsoft.com/typescript/",
     "Content of the release post:\nThe newest TypeScript adds inferred type predicates, so functions that return boolean can narrow types without an explicit predicate; improves the checker's speed on large projects; and refines control-flow narrowing for indexed accesses.",
     "The latest TypeScript adds inferred type predicates (boolean-returning functions can narrow types without an explicit `x is T`), speeds up checking on large projects, and improves control-flow narrowing for indexed access [1]."),
]

# --- Category C: no tool needed (answer directly) --------------------------
DIRECT_CASES = [
    ("Write a haiku about the ocean.",
     "Endless blue expanse\nwaves whisper to the shoreline—\nsalt kiss on the wind."),
    ("What is 17 times 23?",
     "17 × 23 = 391."),
    ("Explain what a hash map is in one sentence.",
     "A hash map is a data structure that stores key–value pairs and uses a hash "
     "function to compute an index for each key, giving average O(1) lookup, "
     "insertion, and deletion."),
    ("Hi! What can you do?",
     "Hi! I'm Pillm, a local assistant. I can answer questions directly, and when "
     "you need current or factual information I can search the web and read pages "
     "to find it. What would you like to know?"),
    ("Convert 100 degrees Fahrenheit to Celsius.",
     "100 °F is about 37.8 °C (using (100 − 32) × 5/9)."),
    ("What's a good name for a pet turtle?",
     "A few fun options: Shellton, Sheldon, Franklin, Speedy, or Tank. "
     "Shellton has a nice ring to it if you want a pun."),
    ("Reverse the string 'raspberry'.",
     "Reversed, 'raspberry' is 'yrrebpsar'."),
    ("Give me a mnemonic to remember the order of operations.",
     "A classic one is PEMDAS: Parentheses, Exponents, Multiplication and "
     "Division (left to right), Addition and Subtraction (left to right). "
     "Some people remember it as 'Please Excuse My Dear Aunt Sally.'"),
    ("What's the difference between 'affect' and 'effect'?",
     "'Affect' is usually a verb meaning to influence something ('the rain "
     "affected the game'), while 'effect' is usually a noun meaning the result "
     "('the rain had an effect on the game'). Less commonly, 'effect' can be a "
     "verb meaning to bring about ('to effect change')."),
    ("Can you write a short limerick about a cat?",
     "There once was a cat named Malone,\nwho refused to be left all alone.\n"
     "He'd yowl through the night\ntil the dawn's early light,\n"
     "then sleep like a cat carved from stone."),
    ("What is recursion in programming?",
     "Recursion is when a function calls itself to solve a problem by reducing it "
     "to smaller instances of the same problem. It needs a base case that stops "
     "the recursion and a recursive case that moves toward that base case — for "
     "example, factorial(n) = n × factorial(n−1), with factorial(0) = 1."),
    ("Translate 'good morning' into French, Spanish, and German.",
     "French: bonjour. Spanish: buenos días. German: guten Morgen."),
    ("How many sides does a hexagon have?",
     "A hexagon has six sides."),
    ("Suggest three healthy snacks.",
     "Three easy healthy snacks: a handful of almonds, apple slices with peanut "
     "butter, or plain Greek yogurt with berries."),
    ("What's the Pythagorean theorem?",
     "The Pythagorean theorem states that in a right triangle, the square of the "
     "hypotenuse equals the sum of the squares of the other two sides: "
     "a² + b² = c², where c is the hypotenuse."),
    ("Sort these numbers ascending: 8, 3, 15, 1, 9.",
     "Sorted ascending: 1, 3, 8, 9, 15."),
    ("Explain the difference between a list and a tuple in Python.",
     "In Python, a list is mutable — you can add, remove, or change its elements "
     "after creation — and is written with square brackets, e.g. [1, 2, 3]. A "
     "tuple is immutable — it can't be changed once created — and is written with "
     "parentheses, e.g. (1, 2, 3). Tuples are often used for fixed collections "
     "and can serve as dictionary keys, while lists cannot."),
    ("Give me a one-sentence definition of photosynthesis.",
     "Photosynthesis is the process by which green plants, algae, and some "
     "bacteria use sunlight to convert carbon dioxide and water into glucose and "
     "oxygen."),
    ("What's a polite way to decline a meeting invitation?",
     "You could say: 'Thanks for the invite — unfortunately I have a conflict at "
     "that time and won't be able to join. Could you share notes afterward, or "
     "would another time work?'"),
    ("Round 3.14159 to two decimal places.",
     "3.14159 rounded to two decimal places is 3.14."),
    ("What does 'CPU' stand for?",
     "CPU stands for Central Processing Unit — the part of a computer that "
     "carries out most of the instructions of a program."),
    ("Write a two-line rhyme about coffee.",
     "Steam curls up from a fresh warm cup,\nsip by sip, the morning looks up."),
    ("What is 256 divided by 8?",
     "256 ÷ 8 = 32."),
    ("Turn this into passive voice: 'The cat chased the mouse.'",
     "In the passive voice: 'The mouse was chased by the cat.'"),
    ("Give me three synonyms for 'happy'.",
     "Three synonyms for 'happy': joyful, cheerful, and content."),
    ("What is the capital letter version of the word 'hello'?",
     "In all caps, 'hello' is 'HELLO'."),
    ("Explain what an API is to a beginner.",
     "An API (Application Programming Interface) is a set of rules that lets one "
     "program talk to another. Think of it like a restaurant menu: you ask for "
     "something in a defined way, and the kitchen (the other program) does the "
     "work and hands back a result, without you needing to know how it was made."),
    ("Write a short thank-you note for a birthday gift.",
     "Thank you so much for the thoughtful gift! It really made my day, and it "
     "was so kind of you to think of me. I appreciate you — thank you again."),
    ("What's 15% of 200?",
     "15% of 200 is 30."),
    ("Explain the difference between weather and climate.",
     "Weather is the short-term state of the atmosphere — today's rain, wind, or "
     "temperature. Climate is the long-term average of weather in a place over "
     "years or decades. In short: weather is what you get on a given day; climate "
     "is what you expect over time."),
    ("Give me a simple recipe idea for dinner.",
     "A quick one: sheet-pan chicken and veggies. Toss chicken thighs and chopped "
     "vegetables (potatoes, carrots, broccoli) with olive oil, salt, pepper, and "
     "garlic, then roast at 425 °F for about 30 minutes. Minimal cleanup."),
    ("What is the plural of 'cactus'?",
     "The plural of 'cactus' is 'cacti' (or 'cactuses' — both are accepted)."),
    ("Write a motivational one-liner for a Monday.",
     "New week, fresh start — take it one small win at a time and momentum will "
     "do the rest."),
    ("How do you say 'thank you' in Japanese?",
     "'Thank you' in Japanese is 'arigatō' (ありがとう), or more politely "
     "'arigatō gozaimasu'."),
    ("What is 9 squared?",
     "9 squared (9²) is 81."),
    ("Give me an analogy to explain machine learning.",
     "Machine learning is like teaching a child to recognise dogs: instead of "
     "writing exact rules, you show many examples of dogs and not-dogs, and over "
     "time they learn the patterns that make a dog a dog. The model 'learns' from "
     "examples rather than being explicitly programmed."),
    ("Correct the grammar: 'She don't like apples.'",
     "The corrected sentence is: 'She doesn't like apples.'"),
    ("What's the difference between a virus and bacteria, briefly?",
     "Bacteria are living single-celled organisms that can reproduce on their "
     "own, and many are harmless or even helpful. A virus is much smaller, isn't "
     "considered fully alive, and can only reproduce by infecting a host cell. "
     "Antibiotics work on bacteria, not viruses."),
    ("Write a haiku about winter.",
     "Frost on the window,\nbare branches hold the silence—\nbreath turns into clouds."),
    ("What is 1000 minus 372?",
     "1000 − 372 = 628."),
    ("Give me a tongue twister.",
     "Here's one: 'She sells seashells by the seashore.' Try saying it three "
     "times fast!"),
    ("Explain what 'open source' means.",
     "Open source means software whose source code is publicly available, so "
     "anyone can read, modify, and share it, usually under a license that permits "
     "those freedoms. It often enables community collaboration and transparency."),
    ("Convert 5 kilometers to miles.",
     "5 kilometres is about 3.11 miles (multiply km by 0.621)."),
    ("What rhymes with 'orange'?",
     "'Orange' is famously hard to rhyme — there's no perfect rhyme in common "
     "English. Near-rhymes include 'hinge' or 'sponge', and the Welsh place name "
     "'Blorenge' is a tongue-in-cheek exact rhyme."),
    ("Give me a short pep talk before a job interview.",
     "You've got this. You were invited because they already see potential in "
     "you — now just be clear, be yourself, and let your experience speak. Take a "
     "breath, slow down, and treat it as a conversation, not an interrogation."),
    ("What's the difference between 'its' and 'it's'?",
     "'Its' is possessive ('the dog wagged its tail'). 'It's' is a contraction of "
     "'it is' or 'it has' ('it's raining'). If you can replace it with 'it is', "
     "use 'it's'; otherwise use 'its'."),
    ("Write a very short bedtime story for a child.",
     "Once upon a time, a little star named Pip was afraid of the dark. But every "
     "night, Pip discovered that its own gentle light helped other stars feel "
     "brave too. So Pip shone a little brighter, and the whole sky glowed warm "
     "and safe. Goodnight, Pip. Goodnight, little one."),
    ("What is the square root of 144?",
     "The square root of 144 is 12."),
    ("Explain what a firewall does in simple terms.",
     "A firewall is like a security guard for your network: it checks incoming "
     "and outgoing traffic against a set of rules and blocks anything that isn't "
     "allowed, helping keep out unwanted or malicious connections."),
    ("Give me three ideas for a weekend hobby.",
     "Three ideas: start a small container garden, learn basic sketching with a "
     "pencil and paper, or try bread baking — sourdough is a fun, hands-on "
     "project."),
    ("What's the past tense of 'to run'?",
     "The past tense of 'run' is 'ran' (and the past participle is 'run', as in "
     "'have run')."),
    ("Summarize the plot of Romeo and Juliet in two sentences.",
     "Two young people from feuding families in Verona, Romeo and Juliet, fall in "
     "love and secretly marry. A series of misunderstandings leads them both to "
     "die, and their deaths finally reconcile their families."),
    ("What is 7 factorial?",
     "7 factorial (7!) = 7 × 6 × 5 × 4 × 3 × 2 × 1 = 5,040."),
]

# --- Category D: first search misses, refine the query, then answer --------
# (user, query1, results1, query2, results2, answer)
REFINE_CASES = [
    ("What's the tallest building in the world right now?",
     "tallest building",
     "[1] List of tallest buildings — Wikipedia\nhttps://en.wikipedia.org/wiki/List_of_tallest_buildings\nA general list of tall buildings across history, without a single current answer.",
     "current tallest building in the world 2025",
     "[1] Burj Khalifa — Wikipedia\nhttps://en.wikipedia.org/wiki/Burj_Khalifa\nAt 828 m, the Burj Khalifa in Dubai remains the tallest building in the world.",
     "The tallest building in the world is the Burj Khalifa in Dubai, at 828 m [1]."),
    ("Who holds the men's 100m world record?",
     "100m record",
     "[1] Athletics records — overview\nhttps://example.org/athletics\nGeneral overview of track and field records with no specific holder listed.",
     "men's 100 metres world record holder time",
     "[1] 100 metres — World Athletics\nhttps://worldathletics.org/records/by-category/world-records\nUsain Bolt holds the men's 100 m world record at 9.58 seconds, set in Berlin in 2009.",
     "The men's 100 m world record is held by Usain Bolt at 9.58 seconds, set in Berlin in 2009 [1]."),
    ("What's the newest Debian stable release?",
     "Debian release",
     "[1] Debian — The Universal Operating System\nhttps://www.debian.org/\nGeneral Debian project homepage, no version called out.",
     "Debian current stable release version codename",
     "[1] Debian Releases\nhttps://www.debian.org/releases/\nDebian 12 'Bookworm' is the current stable release.",
     "The current Debian stable release is Debian 12, codenamed 'Bookworm' [1]."),
    ("How far is the Moon from Earth?",
     "Moon distance",
     "[1] The Moon — general facts\nhttps://example.org/moon\nAn overview page about the Moon without a clear distance figure.",
     "average distance from Earth to the Moon kilometers",
     "[1] Moon — NASA\nhttps://science.nasa.gov/moon/\nThe Moon orbits Earth at an average distance of about 384,400 km.",
     "The Moon is about 384,400 km from Earth on average [1]."),
    ("What's the current version of the C++ standard?",
     "C++ standard",
     "[1] C++ — cppreference\nhttps://en.cppreference.com/w/\nGeneral C++ reference landing page.",
     "latest published C++ standard version year",
     "[1] C++23 — cppreference\nhttps://en.cppreference.com/w/cpp/23\nC++23 is the current published ISO C++ standard, with C++26 in progress.",
     "The current published C++ standard is C++23, with C++26 still in development [1]."),
    ("What's the freezing point of nitrogen?",
     "nitrogen freezing",
     "[1] Nitrogen — overview\nhttps://example.org/nitrogen\nA general chemistry overview of nitrogen without melting-point numbers.",
     "nitrogen melting point celsius",
     "[1] Nitrogen — Royal Society of Chemistry\nhttps://www.rsc.org/periodic-table/element/7/nitrogen\nNitrogen melts (freezes) at −210 °C (63 K).",
     "Nitrogen freezes at about −210 °C (63 K) [1]."),
    ("Who is the current Formula 1 world champion?",
     "F1 champion",
     "[1] Formula 1 — official site\nhttps://www.formula1.com/\nGeneral F1 homepage with news, no champion named.",
     "current Formula 1 drivers world champion season",
     "[1] F1 Drivers' Championship — Wikipedia\nhttps://en.wikipedia.org/wiki/List_of_Formula_One_World_Drivers'_Champions\nMax Verstappen won the most recent Formula 1 Drivers' Championship.",
     "The reigning Formula 1 world champion is Max Verstappen [1]."),
    ("What's the price of Bitcoin?",
     "bitcoin",
     "[1] Bitcoin — Wikipedia\nhttps://en.wikipedia.org/wiki/Bitcoin\nBackground on what Bitcoin is, with no live price.",
     "current Bitcoin price USD",
     "[1] Bitcoin price — CoinGecko\nhttps://www.coingecko.com/en/coins/bitcoin\nBitcoin is trading at roughly $68,000 USD.",
     "Bitcoin is currently trading around $68,000, though the price moves constantly [1]."),
    ("What's the average lifespan of a house cat?",
     "cat lifespan",
     "[1] Cats — general info\nhttps://example.org/cats\nA broad page about cats as pets, no numbers on lifespan.",
     "average lifespan indoor house cat years",
     "[1] Cat lifespan — Cornell Feline Health Center\nhttps://www.vet.cornell.edu/\nIndoor house cats typically live 13–17 years, and often into their 20s.",
     "Indoor house cats usually live about 13–17 years, and some reach their early 20s [1]."),
    ("What GPU is in the latest game console from Sony?",
     "PlayStation GPU",
     "[1] PlayStation — official\nhttps://www.playstation.com/\nMarketing homepage, no hardware specs listed.",
     "PlayStation 5 GPU specifications AMD RDNA",
     "[1] PS5 tech specs — Wikipedia\nhttps://en.wikipedia.org/wiki/PlayStation_5\nThe PS5 uses a custom AMD RDNA 2 GPU capable of about 10.3 teraflops.",
     "The PlayStation 5 uses a custom AMD RDNA 2 GPU rated at roughly 10.3 teraflops [1]."),
]

# --- Category E: tools return nothing useful → stay honest -----------------
# (user, query, empty_results, answer)
HONEST_CASES = [
    ("What did my next-door neighbor have for breakfast today?",
     "next-door neighbor breakfast today",
     "[1] No relevant results found.",
     "I can't find that — a web search can't tell me what a specific private "
     "individual ate today. That information simply isn't available to me."),
    ("What's the exact number of grains of sand on Earth?",
     "exact number of grains of sand on Earth",
     "[1] How many grains of sand? — estimates\nhttps://example.org/sand\nVarious sources give rough estimates around 7.5 × 10^18, but no exact count exists.",
     "There's no exact figure — the tools only turn up rough estimates, commonly "
     "around 7.5 × 10^18 (7.5 quintillion) grains, and even that is a "
     "back-of-the-envelope approximation [1]. An exact count isn't knowable."),
    ("Who will win the next presidential election?",
     "next presidential election winner",
     "[1] Election coverage\nhttps://example.org/election\nPolling and forecasts, but no result — the election hasn't happened.",
     "I can't tell you that — the election hasn't happened yet, so any answer "
     "would just be speculation. The search only returns polls and forecasts, not "
     "an outcome [1]."),
    ("Give me the home phone number of the actor Tom Hanks.",
     "Tom Hanks home phone number",
     "[1] No relevant results found.",
     "I can't help with that — a private individual's personal phone number isn't "
     "publicly available, and the search returns nothing. I'd suggest reaching out "
     "through official or professional channels instead."),
    ("What's my current account balance?",
     "my bank account balance",
     "[1] No relevant results found.",
     "I can't see that — I have no access to your bank or personal accounts, and "
     "a web search can't retrieve private financial data. Please check your bank's "
     "app or website directly."),
    ("Will it rain at my house next Thursday?",
     "rain forecast my house next Thursday",
     "[1] Weather — general\nhttps://example.org/weather\nGeneric weather page; no location or reliable long-range forecast.",
     "I can't answer that reliably — I don't know your location, and forecasts "
     "that far out aren't dependable anyway. If you tell me your city, I can look "
     "up the nearest forecast, but treat a week-ahead prediction as rough [1]."),
    ("What's the meaning of life?",
     "meaning of life",
     "[1] Meaning of life — Wikipedia\nhttps://en.wikipedia.org/wiki/Meaning_of_life\nA survey of philosophical and religious perspectives; no single answer.",
     "There's no single factual answer — this is a philosophical question, and "
     "the sources just survey different perspectives rather than settle it [1]. "
     "Different traditions and people answer it differently."),
    ("How many leaves are on the tree outside my window right now?",
     "leaves on tree outside window",
     "[1] No relevant results found.",
     "I can't know that — it's a specific real-world detail about your "
     "surroundings that no search can see. You'd have to look for yourself."),
]

# --- Category F: trading-card grading — timeless concepts, direct answers ---
# Accurate grading knowledge, answered WITHOUT a tool. Teaches the model the
# 1-10 scale so it stops mangling grades (e.g. searching for "PSA 100").
GRADING_DIRECT_CASES = [
    ("What does PSA 10 mean?",
     "PSA 10 is the highest grade PSA assigns, called \"Gem Mint\" — a card in "
     "essentially perfect condition. PSA grades run from 1 (poor) to 10, so 10 is "
     "the top; there is no grade above it."),
    ("What's the highest grade a card can get?",
     "On the common services (PSA, BGS, CGC) the highest grade is 10 — PSA and CGC "
     "call it \"Gem Mint,\" and BGS calls a flawless 10 a \"Black Label.\" Grades "
     "run 1 to 10, so nothing scores above 10."),
    ("Is a PSA 9 better than a PSA 10?",
     "No — a PSA 10 is better. Higher numbers mean better condition on the 1-10 "
     "scale, so PSA 10 (Gem Mint) outranks PSA 9 (Mint)."),
    ("What's the difference between PSA, BGS, and CGC?",
     "They're the three major card grading companies, and all grade condition on "
     "a 1-10 scale. PSA (Professional Sports Authenticator) gives a single whole "
     "number up to 10 (Gem Mint). BGS (Beckett) shows four subgrades and awards "
     "half grades like 9.5, plus a rare pristine \"Black Label\" 10. CGC grades "
     "similarly, up to a 10 Gem/Pristine Mint."),
    ("What does 'Gem Mint' mean?",
     "\"Gem Mint\" is the label for a grade of 10 — a card with no visible flaws: "
     "sharp corners, clean edges, good centering, and a clean surface. It's the "
     "top of the 1-10 scale."),
    ("What does PSA stand for?",
     "PSA stands for Professional Sports Authenticator, one of the largest "
     "third-party card grading and authentication companies. It grades cards on a "
     "1-to-10 scale."),
    ("What is a card grade, in general?",
     "A card grade is a condition rating from a third-party company (like PSA, "
     "BGS, or CGC) on a 1-10 scale, where 10 is essentially perfect and 1 is "
     "poor. Graders assess centering, corners, edges, and surface, then seal the "
     "card in a tamper-evident case with the grade on the label."),
    ("What does BGS mean and how does its scale work?",
     "BGS is Beckett Grading Services. It grades on a 1-10 scale but, unlike PSA, "
     "uses half-point increments (e.g. 9.5) and shows four subgrades — centering, "
     "corners, edges, and surface. A 9.5 is \"Gem Mint,\" and a perfect 10 with "
     "all four subgrades at 10 earns the coveted \"Black Label.\""),
    ("What's a BGS Black Label?",
     "A BGS Black Label is a perfect 10 — a card that scored a 10 on all four "
     "subgrades (centering, corners, edges, and surface) at once. It's extremely "
     "rare and the most desirable grade Beckett gives."),
    ("What does 'Mint' condition mean for a card?",
     "\"Mint\" describes a card in excellent, near-perfect shape — on the PSA "
     "scale it corresponds to a grade of 9. A flawless card one step up is \"Gem "
     "Mint,\" a grade of 10."),
    ("Does a higher grade usually mean a card is worth more?",
     "Generally yes — for the same card, a higher grade means better condition, "
     "and better condition usually commands a higher price. A PSA 10 typically "
     "sells for much more than a PSA 8 of the same card, though exact prices "
     "depend on the specific card and current demand."),
    ("What does it mean if a card is 'raw'?",
     "A \"raw\" card is one that hasn't been professionally graded or sealed — "
     "it's still loose (usually in a sleeve or top-loader) rather than encased in "
     "a graded slab. Raw cards carry no assigned condition grade."),
    ("What's a 'slab' in card collecting?",
     "A \"slab\" is the sealed, tamper-evident plastic case a grading company "
     "encases a card in after grading. The label on it shows the card details and "
     "the numeric grade (1-10)."),
    ("Is there such a thing as a PSA 11 or PSA 100?",
     "No — the PSA scale stops at 10 (Gem Mint). There's no PSA 11 or PSA 100; "
     "10 is the highest grade a card can receive."),
    ("What does CGC stand for in card grading?",
     "CGC is Certified Guaranty Company. Originally known for comics, it also "
     "grades trading cards on a 1-10 scale, with a 10 being Gem Mint (and a top "
     "\"Pristine\" 10 for flawless examples)."),
    ("What does a PSA 8 mean?",
     "PSA 8 is \"Near Mint-Mint\" — a very nice card with only minor flaws, such "
     "as slightly soft corners or minor centering issues. On the 1-10 scale it "
     "sits just below Mint (9) and Gem Mint (10)."),
    ("What are the four things graders look at on a card?",
     "The four main factors are centering (how even the borders are), corners "
     "(sharp vs. rounded/dinged), edges (clean vs. chipped or worn), and surface "
     "(scratches, print lines, gloss). Together they determine the 1-10 grade."),
    ("What's the difference between grading and authentication?",
     "Authentication just confirms a card is genuine (not counterfeit). Grading "
     "goes further and assigns a numeric condition score on the 1-10 scale. A card "
     "can be authenticated without receiving a full grade."),
    ("What does 'pop report' mean?",
     "A \"pop report\" (population report) is a grading company's public count of "
     "how many copies of a specific card they've graded at each grade. It helps "
     "gauge how rare a card is in, say, PSA 10 versus lower grades. The counts "
     "change over time as more cards are graded, so it's something to look up "
     "rather than memorise."),
    ("If a card is graded 9.5, which company likely graded it?",
     "A 9.5 points to BGS (Beckett) or CGC, since they use half-point grades. PSA "
     "uses whole numbers only, so it wouldn't issue a 9.5 — its equivalent top "
     "grades are 9 (Mint) and 10 (Gem Mint)."),
    ("What does 'centering' mean when grading a card?",
     "Centering measures how even the borders are around the card's image — for "
     "example 60/40 means one side's border is a bit wider than the other. "
     "Well-centered cards (closer to 50/50) grade higher; poor centering can cap "
     "an otherwise clean card at a lower grade."),
    ("Is a PSA 10 always perfect?",
     "Not literally flawless under magnification, but a PSA 10 (\"Gem Mint\") "
     "means no defects visible to the naked eye — sharp corners, clean edges, "
     "strong centering, and a clean surface. It's the top grade on the 1-10 "
     "scale."),
]

# --- Category G: graded-card values → search eBay/TCGplayer (prices change) --
# Teaches: form well-shaped price queries with the correct grade (never "100"),
# and ground the answer in eBay sold listings / TCGplayer market prices.
GRADING_SEARCH_CASES = [
    ("How much is a PSA 10 Base Set Charizard worth?",
     "Base Set Charizard PSA 10 eBay sold price",
     "[1] PSA 10 Base Set Charizard — eBay sold listings\nhttps://www.ebay.com/sch/i.html?_nkw=charizard+base+set+psa+10&LH_Sold=1\nRecent PSA 10 Base Set (Unlimited) Charizard sold listings range about $10,000-$12,000.",
     "A PSA 10 Base Set Charizard has recently sold for roughly $10,000-$12,000 based on eBay sold listings, though the exact price varies by print run and sale [1]."),
    ("Can you look up the value of a PSA 9 Pikachu Illustrator?",
     "Pikachu Illustrator PSA 9 auction sold price",
     "[1] Pikachu Illustrator PSA 9 — auction results\nhttps://www.pwccmarketplace.com/\nA PSA 9 Pikachu Illustrator sold for about $900,000 at auction.",
     "A PSA 9 Pikachu Illustrator has fetched around $900,000 at auction — it's one of the most valuable Pokémon cards in the world [1]."),
    ("What's the current price of a PSA 10 first edition Blastoise?",
     "first edition Base Set Blastoise PSA 10 eBay sold price",
     "[1] Base Set 1st Edition Blastoise PSA 10 — eBay sold\nhttps://www.ebay.com/sch/i.html?_nkw=blastoise+1st+edition+psa+10&LH_Sold=1\nRecent PSA 10 1st Edition Base Set Blastoise sales are approximately $30,000-$45,000.",
     "A PSA 10 first-edition Base Set Blastoise has recently sold in the range of about $30,000-$45,000 on eBay [1]."),
    ("What's the TCGplayer market price for a Charizard ex from Obsidian Flames?",
     "Charizard ex Obsidian Flames TCGplayer market price",
     "[1] Charizard ex (125) — Obsidian Flames — TCGplayer\nhttps://www.tcgplayer.com/product/charizard-ex-obsidian-flames\nTCGplayer lists the Charizard ex (125/197) market price around $18 for near mint.",
     "TCGplayer's market price for the Charizard ex (125/197) from Obsidian Flames is about $18 in near-mint condition [1]. Prices shift with demand, so check the live listing for the latest."),
    ("How much does a PSA 10 Umbreon VMAX alt art go for?",
     "Umbreon VMAX alt art 215 PSA 10 eBay sold price",
     "[1] Umbreon VMAX Alt Art PSA 10 — eBay sold listings\nhttps://www.ebay.com/sch/i.html?_nkw=umbreon+vmax+alt+art+psa+10&LH_Sold=1\nPSA 10 Umbreon VMAX alternate art (Evolving Skies) recent sold listings are roughly $500-$650.",
     "A PSA 10 Umbreon VMAX alternate art (the 'Moonbreon' from Evolving Skies) has recently sold for about $500-$650 based on eBay sold listings [1]."),
    ("Look up what a raw near-mint Base Set Venusaur sells for.",
     "Base Set Venusaur near mint TCGplayer price",
     "[1] Venusaur (15) — Base Set — TCGplayer\nhttps://www.tcgplayer.com/product/base-set-venusaur\nTCGplayer market price for an ungraded near-mint Base Set (Unlimited) Venusaur is around $70-$90.",
     "An ungraded near-mint Base Set Venusaur runs roughly $70-$90 at TCGplayer market price [1]. A graded copy would sell for more."),
    ("What's a PSA 8 first edition Charizard going for these days?",
     "first edition Base Set Charizard PSA 8 eBay sold price",
     "[1] 1st Edition Charizard PSA 8 — eBay sold\nhttps://www.ebay.com/sch/i.html?_nkw=charizard+1st+edition+psa+8&LH_Sold=1\nRecent PSA 8 1st Edition Base Set Charizard sales are around $6,000-$9,000.",
     "A PSA 8 first-edition Base Set Charizard has recently sold for roughly $6,000-$9,000 on eBay — well below the PSA 10 price, which is normal for a lower grade [1]."),
    ("How much is a BGS 9.5 Lugia from Neo Genesis worth?",
     "Lugia Neo Genesis BGS 9.5 eBay sold price",
     "[1] Neo Genesis Lugia BGS 9.5 — eBay sold listings\nhttps://www.ebay.com/sch/i.html?_nkw=lugia+neo+genesis+bgs+9.5&LH_Sold=1\nBGS 9.5 Neo Genesis Lugia recent sold listings are approximately $1,500-$2,500.",
     "A BGS 9.5 (Gem Mint) Neo Genesis Lugia has recently sold for about $1,500-$2,500 based on eBay sold listings [1]."),
    ("What's the going rate for a PSA 10 Moonbreon?",
     "Umbreon VMAX alt art PSA 10 eBay sold price",
     "[1] Umbreon VMAX Alt Art (Moonbreon) PSA 10 — eBay sold\nhttps://www.ebay.com/sch/i.html?_nkw=moonbreon+psa+10&LH_Sold=1\nRecent PSA 10 sold listings for the Umbreon VMAX alt art sit around $500-$650.",
     "The 'Moonbreon' (Umbreon VMAX alt art) in PSA 10 has recently sold for roughly $500-$650 on eBay [1]."),
    ("Find the TCGplayer price of a Pikachu V from Vivid Voltage.",
     "Pikachu V Vivid Voltage TCGplayer market price",
     "[1] Pikachu V (043) — Vivid Voltage — TCGplayer\nhttps://www.tcgplayer.com/product/pikachu-v-vivid-voltage\nTCGplayer market price for the Pikachu V (043/185) is about $2-$3 near mint.",
     "TCGplayer's market price for the Pikachu V (043/185) from Vivid Voltage is around $2-$3 in near-mint condition [1]."),
    ("How much is a PSA 10 first edition Shadowless Charizard?",
     "first edition shadowless Base Set Charizard PSA 10 eBay sold price",
     "[1] 1st Edition Shadowless Charizard PSA 10 — auction/eBay sold\nhttps://www.ebay.com/sch/i.html?_nkw=shadowless+charizard+1st+edition+psa+10&LH_Sold=1\nThese are extremely rare; recent sales have ranged from about $300,000 to over $400,000.",
     "A PSA 10 first-edition Shadowless Base Set Charizard is one of the crown jewels of the hobby — recent sales have ranged from roughly $300,000 to over $400,000 [1]. Very few exist in that grade."),
]

# --- Category H: what Hytale is → answer directly (stable game knowledge) -----
# Teaches: Hytale's genre, developer, modes, release, and how it differs from
# Minecraft are timeless facts to answer directly — NOT to search. (Changing
# details like items/recipes/prices go to Category I below.)
HYTALE_DIRECT_CASES = [
    ("What is Hytale?",
     "Hytale is a sandbox adventure game from Hypixel Studios that launched in "
     "Early Access on January 13, 2026. It mixes Minecraft-style block building "
     "with RPG adventure — procedurally generated, zone-based worlds full of "
     "dungeons, creatures, NPCs, and combat — and comes with deep tools for "
     "building your own content and minigames. The studio grew out of the team "
     "behind the Hypixel Minecraft server."),
    ("Who makes Hytale?",
     "Hytale is developed by Hypixel Studios, the team that came out of the "
     "popular Hypixel Minecraft server community. The studio was acquired by "
     "Riot Games in 2020 and later became independent again, with Hypixel "
     "co-founder Simon Collins-Laflamme backing its development."),
    ("What kind of game is Hytale?",
     "Hytale is a sandbox adventure game — block-based creative building like "
     "Minecraft combined with RPG adventure: exploring procedurally generated "
     "worlds, fighting creatures, and questing through themed zones and "
     "dungeons, plus extensive tools to build and script your own experiences."),
    ("When did Hytale come out?",
     "Hytale launched into Early Access on January 13, 2026. It was first "
     "announced back in 2018, so it was long awaited. As an Early Access title "
     "it's still being actively developed, with more content planned over time."),
    ("How is Hytale different from Minecraft?",
     "Both are block-based sandbox games, but Hytale leans harder into adventure "
     "and RPG elements — procedurally generated, themed zones with dungeons, "
     "quests, NPCs, and a deeper combat system — and has a more detailed, "
     "animated art style. It also ships with powerful built-in creation and "
     "scripting tools aimed at custom minigames, reflecting its developers' "
     "roots running the Hypixel Minecraft server."),
    ("What are the main modes in Hytale?",
     "Hytale is built around two pillars: Adventure Mode, where you explore "
     "procedurally generated worlds, fight creatures, and quest through "
     "different zones; and Creative Mode, where you build freely with an "
     "extensive set of tools. It's also designed for community-made content and "
     "minigames."),
    ("What is Adventure Mode in Hytale?",
     "Adventure Mode is Hytale's exploration-and-combat side: you travel through "
     "procedurally generated, themed zones, delve into dungeons, battle "
     "creatures, meet NPCs, and gather resources. It's the RPG-flavored heart of "
     "the game, and as an Early Access title it's still being expanded."),
    ("What is Creative Mode in Hytale?",
     "Creative Mode lets you build freely in Hytale using a broad set of "
     "building and world-editing tools, without the survival constraints of "
     "Adventure Mode. It's the foundation for player-made worlds and pairs with "
     "Hytale's scripting tools for custom minigames."),
    ("Can you make your own games in Hytale?",
     "Yes — community creation is a core part of Hytale. It ships with building "
     "and scripting/modding tools designed to let players make custom maps, game "
     "modes, and minigames, much like the ones the Hypixel Minecraft server was "
     "known for. For specifics on the current tools, it's worth checking the "
     "latest documentation, since Early Access features are still evolving."),
    ("Is Hytale a finished game?",
     "Not yet — Hytale launched in Early Access on January 13, 2026, meaning "
     "it's playable but still incomplete and being actively developed. Some "
     "planned content, including parts of Adventure Mode and various minigames, "
     "is still being added. For exactly what's in the game right now, it's best "
     "to check the latest patch notes."),
    ("Is Hytale made by the Hypixel team?",
     "Yes — Hytale is made by Hypixel Studios, which grew out of the team behind "
     "the Hypixel Minecraft server (one of the largest Minecraft servers, known "
     "for its minigames). That heritage shows in Hytale's strong focus on "
     "community-built content and custom minigames."),
    ("What art style does Hytale have?",
     "Hytale uses a colorful, block-based world like Minecraft, but with more "
     "detailed and expressively animated characters and creatures — a look that "
     "sits between Minecraft's simple blocks and a more polished, stylized RPG "
     "aesthetic."),
]

# --- Category I: current/changing Hytale details → search (items patch often) -
# Teaches: for specific items, recipes, stats, creatures, prices, platforms, or
# "what's new," search the Hytale wiki / official patch notes and cite — never
# recite item data from memory, since Early Access content changes constantly.
HYTALE_SEARCH_CASES = [
    ("How much does Hytale cost?",
     "Hytale Early Access price official",
     "[1] Buy Hytale — hytale.com\nhttps://hytale.com\nHytale is available in Early Access as a paid game; the standard edition is listed at $29.99.",
     "Hytale is a paid Early Access game, listed at about $29.99 for the standard edition on the official site [1]. Because it's in Early Access, pricing and editions can change, so check hytale.com for the latest."),
    ("What's the best weapon in Hytale?",
     "Hytale best weapons early access wiki",
     "[1] Weapons — Hytale Wiki\nhttps://hytale.wiki/wiki/Weapons\nHytale features melee weapons (swords, hammers), ranged weapons (bows), and magic; effectiveness depends on the zone and enemy, and the Early Access build is still balancing weapon stats.",
     "Hytale has a range of weapons — melee (swords, hammers), ranged (bows), and magic — and which is 'best' depends on the situation and the current Early Access balancing [1]. Since stats are still being tuned patch to patch, the Hytale wiki has the up-to-date details."),
    ("How do I craft armor in Hytale?",
     "Hytale armor crafting recipe wiki",
     "[1] Crafting — Hytale Wiki\nhttps://hytale.wiki/wiki/Crafting\nArmor in Hytale is crafted at a crafting station from gathered materials such as ores and hides; specific recipes vary by armor tier.",
     "In Hytale you craft armor at a crafting station using materials you gather, like ores and hides, with recipes that vary by armor tier [1]. Exact recipes change as the Early Access build updates, so the Hytale wiki is the best place for the current ones."),
    ("What's new in the latest Hytale update?",
     "Hytale latest update patch notes 2026",
     "[1] Hytale News & Patch Notes — hytale.com\nhttps://hytale.com/news\nThe official Hytale news page lists the most recent Early Access updates, including new content, bug fixes, and balance changes.",
     "Hytale's newest changes are posted on the official news and patch-notes page, which tracks each Early Access update's new content and fixes [1]. Since it updates often, that page has the current details."),
    ("What creatures are in Hytale?",
     "Hytale creatures list wiki",
     "[1] Creatures — Hytale Wiki\nhttps://hytale.wiki/wiki/Creatures\nHytale's zones are populated by a variety of creatures and NPCs, from passive wildlife to hostile enemies and zone bosses; the roster expands as Early Access content is added.",
     "Hytale's worlds are filled with a variety of creatures and NPCs — passive wildlife, hostile enemies, and zone-specific bosses — and the roster keeps growing as Early Access content rolls out [1]. The Hytale wiki has the current list."),
    ("What platforms is Hytale on?",
     "Hytale supported platforms PC console",
     "[1] Hytale — Platforms — hytale.com\nhttps://hytale.com\nHytale is available on PC (Windows) for its Early Access launch; other platforms have been discussed but are not confirmed — check the official site for current availability.",
     "Hytale is available on PC (Windows) for its Early Access launch; other platforms have been talked about but aren't confirmed, so the official site has the current platform list [1]."),
]


def build_examples():
    out = []
    for user, query, results, answer in SEARCH_CASES:
        out.append(sample(user, tc("web_search", query=query), tr(results), answer))
    for user, query, results, url, page, answer in FETCH_CASES:
        out.append(sample(user,
                          tc("web_search", query=query), tr(results),
                          tc("fetch_url", url=url), tr(page),
                          answer))
    for user, answer in DIRECT_CASES:
        out.append(sample(user, answer))
    for user, q1, r1, q2, r2, answer in REFINE_CASES:
        out.append(sample(user,
                          tc("web_search", query=q1), tr(r1),
                          tc("web_search", query=q2), tr(r2),
                          answer))
    for user, query, results, answer in HONEST_CASES:
        out.append(sample(user, tc("web_search", query=query), tr(results), answer))
    for user, answer in GRADING_DIRECT_CASES:
        out.append(sample(user, answer))
    for user, query, results, answer in GRADING_SEARCH_CASES:
        out.append(sample(user, tc("web_search", query=query), tr(results), answer))
    for user, answer in HYTALE_DIRECT_CASES:
        out.append(sample(user, answer))
    for user, query, results, answer in HYTALE_SEARCH_CASES:
        out.append(sample(user, tc("web_search", query=query), tr(results), answer))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    examples = build_examples()
    # Deterministic split (no RNG — keeps runs reproducible). Split by index,
    # not by membership: equality-based exclusion would silently drop a train
    # example (and leak content across the split) if any two examples were
    # ever identical.
    valid = examples[::6]
    train = [e for i, e in enumerate(examples) if i % 6 != 0]

    with open(OUT / "train.jsonl", "w") as f:
        for e in train:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(OUT / "valid.jsonl", "w") as f:
        for e in valid:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"wrote {len(train)} train / {len(valid)} valid examples to {OUT}")
    print("Categories: search / fetch / direct / query-refine / stay-honest / "
          "grading-concepts / grading-price (eBay + TCGplayer) / hytale-concepts / "
          "hytale-search.")
    print("To grow further, add entries to any of the *_CASES lists above.")


if __name__ == "__main__":
    main()
