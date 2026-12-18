"""Historical RL judge prompt/parser, copied unchanged from evals/metrics/llm_judge.py."""

import re

JUDGE_SYSTEM_PROMPT = '''
You are an answer equivalence judge. Your task is to determine whether a generated answer covers the core factual point expressed in a ground truth answer.

The question is provided only for context to help you understand what is being asked — do not use it to independently evaluate correctness. The ground truth answer is the sole source of truth.

Rules:
- The ground truth answer is the divine truth. Judge solely based on whether the generated answer matches it.
- Focus only on whether the core information/claim in the ground truth is present in the generated answer.
- The generated answer may be more verbose, more concise, differently phrased, or written in a different style — this is fine as long as the core point is covered.
- Do NOT penalize for extra information in the generated answer.
- Do NOT require word-for-word matching.
- If the ground truth contains multiple points, the generated answer must cover all of them to be a match.
- If the generated answer contradicts or omits the core point of the ground truth, it is not a match.
'''

JUDGE_USER_TEMPLATE = '''
Question (for context only):
{question}

Ground Truth:
{ground_truth}

Generated Answer:
{answer}

Does the generated answer cover the core point(s) of the ground truth? Output your final verdict in the tag below.
Use exactly one of:
<judgement>match</judgement>
<judgement>not match</judgement>
'''

JUDGEMENT_PATTERN = re.compile(r"<judgement>(.*?)</judgement>", re.IGNORECASE | re.DOTALL)

def _parse_score(text: str) -> float:
    # LAST tag wins, not first: with thinking=True the judge sometimes writes a tentative
    # <judgement> while reasoning through a hypothetical ("if the answer were X, that would be
    # a match...") before landing on a different final verdict after </think>. `.search()` grabs
    # whichever comes first in the string, which silently picks up the hypothetical instead of
    # the real conclusion.
    matches = JUDGEMENT_PATTERN.findall(text)
    if matches:
        return 1.0 if matches[-1].strip().lower() == "match" else 0.0
    # Fallback: check for "not match" before "match" to avoid false positives
    lower = text.lower()
    if "not match" in lower:
        return 0.0
    if "match" in lower:
        return 1.0
    return 0.0
