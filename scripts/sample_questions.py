"""Phase 3 quality check: run 10 sample questions and print the top-5 chunks for each.

    python scripts/sample_questions.py                    # hybrid + reranker (default)
    python scripts/sample_questions.py --mode vector      # vector search only (Phase 2 baseline)
    python scripts/sample_questions.py --mode bm25        # keyword search only
    python scripts/sample_questions.py --reranker none    # hybrid without the reranker
    python scripts/sample_questions.py --full             # also print each chunk's text

Read the output and judge: is the right handbook page in the top 5? Is it near the top?
These are a quick eyeball test; the 30-question golden set in Phase 5 scores this properly.
"""

from __future__ import annotations

import argparse
import sys
import time

# The 10 questions. Each tests a different retrieval situation (noted on the right).
QUESTIONS = [
    "How do I report a security incident?",                 # vector-only search got this wrong
    "What is the parental leave policy?",                   # vector-only search got this right
    "How many days can I work outside my primary location?",  # needs a specific number (183)
    "Can I take time off when my baby is born?",            # paraphrase: no shared keywords
    "What are GitLab's company values?",                    # broad, company-level question
    "How do I get reimbursed for expenses?",                # finance process
    "What should I do in my first week as a new hire?",     # onboarding
    "What is the anti-harassment policy?",                  # policy page title match
    "Which password manager does GitLab use?",              # exact product name (1Password)
    "How are promotions decided?",                          # people/career process
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")
    parser.add_argument("--reranker", choices=["cross-encoder", "none"], default="cross-encoder")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--full", action="store_true", help="print chunk text too")
    args = parser.parse_args()

    from retrieval.hybrid import build_retriever

    sys.stdout.reconfigure(encoding="utf-8")
    retriever = build_retriever(reranker=args.reranker, mode=args.mode)
    print(f"mode={args.mode}  reranker={args.reranker}  k={args.k}\n")

    for n, question in enumerate(QUESTIONS, start=1):
        start = time.time()
        results = retriever.retrieve(question, k=args.k)
        print(f"Q{n}. {question}   ({time.time() - start:.2f}s)")
        for rank, r in enumerate(results, start=1):
            m = r["metadata"]
            where = f"{m['title']} > {m['section']}" if m["section"] else m["title"]
            print(f"   {rank}. [{r['score']:.3f}] {where}")
            print(f"      {m['url']}")
            if args.full:
                body = r["text"].split("\n\n", 1)[-1].replace("\n", " ")
                print(f"      {body[:300]}...")
        print()


if __name__ == "__main__":
    main()
