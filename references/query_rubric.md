# Grounded Query Evaluation and Citation Rubric

## 1. Objective
This rubric governs the evaluation of all answers synthesized by the `local-doc-kb` skill plugin. Both the programmatic Grounding Gate (`scripts/query_engine.py`) and the orchestrating agent harness (`SKILL.md`) must enforce these criteria prior to emitting a response.

---

## 2. Mandatory Grounding Rules

### Rule 1: Closed-Book Exclusivity
Every factual statement, numerical tolerance, procedural sequence, or component designation in the response must trace directly to one or more retrieved chunks inside the active `.kb_store/<kb_id>/chunks.json` store.

### Rule 2: Zero Parametric Extrapolation
If a user asks for a fact that may be well-known in general domain literature (for example, standard amateur radio repeater offsets or general hospital infusion guidelines) but is absent from the ingested documents in the active Knowledge Base, the system must NOT supply that information.

### Rule 3: Exact Abstention String
When any of the following conditions hold:
1. The fused retrieval score is below `min_grounding_score` (`0.22`),
2. The coverage ratio of non-stopword query concepts in the retrieved chunks is below `min_term_coverage_ratio` (`0.25`), or
3. The retrieved context passages do not contain the specific fact requested by the user,

the output response must be the exact string below, with no prefix, hedge, or supplemental speculation:

```text
I cannot answer this question based on the provided document(s).
```

### Rule 4: Verifiable Inline Citations
Every grounded answer must attach explicit attribution tags to each factual claim using the format:

```text
[Source: <doc_name>, Section: <section_title>, Page: <page_number>]
```

---

## 3. Verification Checklist

| Criterion | Passing Condition | Failing Condition |
|---|---|---|
| **Source Attribution** | Every paragraph or bullet item includes `[Source: ..., Section: ..., Page: ...]` matching a real chunk in `.kb_store/<kb_id>/chunks.json`. | Missing citation, fabricated section name, or invalid page number. |
| **Numerical Fidelity** | All numbers, units, frequencies, pressures, and menu codes match the source text verbatim. | Rounded, converted, or altered values not explicitly printed in the source. |
| **Abstention Exactness** | Ungrounded queries return `"I cannot answer this question based on the provided document(s)."` verbatim. | Partial guessing ("Based on general principles...") or modified abstention phrasing. |
| **Visual Alignment** | `dashboard.html` displays the exact page thumbnail and bounding box `[x0, y0, x1, y1]` of the top supporting chunk. | Stale dashboard from a prior query or broken image path. |
