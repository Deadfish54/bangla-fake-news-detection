## The task

Each item is a Bangla news article that the BanFakeNews-2.0 dataset labels "fake". Decide what kind it really is, judging only from the text (no web search).
Labels (if two fit, take the FIRST that fits in this order: notnews, factcheck, satire, clickbait, misleading, fabricated, genuine, unsure):
- notnews: not a news report at all: jokes, tips, how-to, quizzes, listicles, ads.
- factcheck: the article exists to show a claim, photo or post is false (e.g. "...খবরটি গুজব", "...ছবি নয়"). The article itself is true. News about a crime involving fakes (fake vaccine camp, forged letter) is NOT factcheck: use genuine.
- satire: written as a joke or parody: absurd quotes or premises, parody bylines such as "নিজস্ব মতিবেদক", "মতিনিধি", "মতিকণ্ঠ", "মতিনিউজ". A normal-looking headline over a body with such a byline is satire.
- clickbait: sensational or teasing headline ("দেখুন", "জেনে নিন", "(ভিডিও)", "!") that the body does not deliver, the story itself not clearly false.
- misleading: a real event, but a key number, date, photo, quote or context is wrong or twisted.
- fabricated: describes an event that clearly never happened, not written as a joke.
- genuine: reads like normal, factual news (including opinion columns and Indian outlet news) and shows no sign of being false. Unusual is not the same as false.
- unsure: cannot decide, or the text is too short/cut off.
translated = yes if the story is about another country and reads like a translation from English (odd Bangla, foreign names, e.g. US politics); else no. Choose the label separately.
conf: 3 = sure, 2 = fairly sure, 1 = guess. why: at most 12 words.

## The fields

- "label": one of "notnews", "factcheck", "satire", "clickbait", "misleading", "fabricated", "genuine", "unsure"
- "translated": one of "yes", "no"
- "conf": one of "1", "2", "3"
- "why": text
- "quote": four to ten words in a row, copied from the item, on which the answer rests; null where it rests on something that the item leaves out
