# 0006 - Claim check by values and similarity; it flags, it does not block

**Status:** accepted (0.2)

## Context
Citations alone do not prove that a cited note says what the answer claims. A full natural language
inference (NLI) model or an LLM judge per sentence adds cost, latency and another model to evaluate.

## Decision
`check_claims` flags a sentence when it contains numbers, dates or ids that are missing from the cited note,
or when its best cosine similarity to the note's sentences is below 0.6. The coordinator returns flagged
sentences as `weak_claims`; the answer is still shown, with the flags, for a person to review.

## Consequences
- Cheap and explainable (each flag has a reason). On the labelled set it flags 9 of 12 invented statements
  and 0 of 12 correct ones.
- It misses statements that reuse the note's words but say the opposite (3 of 12). An optional LLM judge
  for sentences that pass both checks is on the roadmap.
- The threshold was chosen on the same small fictional set, so it is a starting point, not a tuned value.
