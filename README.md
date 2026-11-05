# CiteRepair

**Diagnose-then-repair citation verification for retrieval-augmented generation (RAG)**

Undergraduate thesis project · Department of Computer Science & Engineering, University of Asia Pacific · CSE 400, Group 03 · 2026

**Team:** Sadia Afrin Mohona, Rabea Sultana Shazia, Md. Yeamin Bhuiyan
**Supervisor:** Prof. Dr. Bilkis Jamal Ferdosi · **Co-supervisor:** Asma Mariam

> **Status: work in progress (November 2026).** The literature review, design and full pipeline implementation are done, with offline tests. Experiments are running now, and this README does not report any results yet.

<!--📄 **2-page summary for readers:** [docs/CiteRepair_project_summary.pdf](docs/CiteRepair_project_summary.pdf) -->

---

## Abstract

Retrieval-augmented generation lets a large language model answer from retrieved documents and cite them. However, a citation being present does not mean it supports the sentence it is attached to. Human audits of generative search engines found that only about half of generated sentences were fully supported by their citations (Liu et al., 2023). The ALCE benchmark shows that strong models often fail to fully support their answers (Gao et al., 2023).

We study **why** citation failures happen and whether **the fix should depend on the cause**. For each generated sentence, CiteRepair checks the cited passages with a natural-language-inference (NLI) verifier and diagnoses each failure as one of three types:

| Failure type | What it means | Fix |
| --- | --- | --- |
| **Citation-assignment error** | Another passage the model *saw* supports the sentence | Re-cite to that passage |
| **Retrieval gap** | Only a passage *outside* the model's context supports it | Add that passage and cite it |
| **Unsupported claim** | Nothing retrieved supports it | Remove the sentence |

If too little of the answer survives, the system **abstains**. The method is training-free and works with black-box LLM APIs. We evaluate it on ASQA, from the ALCE benchmark, against no repair and uniform repair strategies. The evaluation reports citation recall and precision, answer correctness, abstention and cost, using a judge model independent of the system's own verifier and validated against human labels.

## Research questions

1. **RQ1:** How are citation failures of a black-box RAG system split across citation-assignment errors, retrieval gaps and unsupported claims?
2. **RQ2:** Does error-typed repair improve citation recall and precision over no repair, uniform deletion and uniform re-citation, without a large loss in answer correctness?
3. **RQ3:** Do retrieval improvements and generation-side repair fix different error types?
4. **RQ4:** What does verification cost, and how well does the automatic judge agree with human annotators?

## Architecture

```mermaid
flowchart TD
  Q[Question] --> H["Hybrid retrieval over a fixed passage pool<br/>BM25 + dense (bge-small), RRF fusion, cross-encoder rerank"]
  H -->|top-5 shown| G["LLM generator (Gemini 2.5 Flash)<br/>answer with [n] citations bound to passage ids"]
  H -->|ranks 6-20| D
  G --> D{"Diagnose each sentence<br/>NLI verifier"}
  D -->|supported| K[Keep, prune redundant citations]
  D -->|citation error| C[Re-cite to the supporting passage]
  D -->|retrieval gap| A[Add deeper passage and cite]
  D -->|unsupported| X[Remove sentence]
  K --> T{Enough of the answer kept?}
  C --> T
  A --> T
  X --> T
  T -->|yes| O[Verified answer]
  T -->|no| AB[Abstain]
```

| Component | Choice | Reason |
| --- | --- | --- |
| Corpus | ALCE's fixed top-100 passages per ASQA question | Every run is reproducible |
| Retrieval | BM25 + dense embeddings, reciprocal rank fusion, cross-encoder rerank | Standard, cheap hybrid retrieval |
| Generator | Gemini 2.5 Flash, temperature 0, ALCE prompt | Black-box API; other LLMs are a config change |
| Citations | `[n]` mapped to exactly one passage id | Every citation can be checked; out-of-range numbers are flagged as fabricated |
| Verifier vs judge | DeBERTa-v3-base NLI inside the system; a different, larger NLI model plus about 150 human labels for evaluation | The system is never graded by its own checker |
| Secondary module | Reference checker using Crossref and Semantic Scholar | Flags non-existent or mis-attributed bibliographic references |

All repair happens after generation and needs **no extra LLM calls**. Every repair strategy is therefore compared on the same generated answers.

## How the design evolved

Our first design, *TrustRAG* (July 2026 report), was a corrective-RAG pipeline modelled on CRAG and Self-RAG:

```mermaid
flowchart LR
  U[Query] --> R[Dense retrieval] --> E{Relevance evaluator}
  E -->|low| F[Fallback: BM25, wider search, web search]
  E -->|ok| G[LLM with inline citations]
  F --> G
  G --> N[NLI check: drop or modify sentence]
  N --> V[RAGAS evaluation]
```

A literature review and design audit led to targeted changes:

- **Logit-based relevance evaluator: removed.** It needs critique-token probabilities that only a specially trained model (Self-RAG) provides. Black-box APIs do not expose them.
- **Web-search fallback: replaced** by the "retrieval gap" fix, which uses deeper passages from the same fixed pool. Live web results are not reproducible.
- **Single NLI filter: turned into a diagnosis** that chooses among re-citing, adding evidence and removing. This is the research contribution.
- **RAGAS faithfulness: demoted to secondary.** The primary metrics are ALCE citation recall and precision plus answer correctness.
- **Free-text author-year citations: replaced** by citations bound to passage ids.

## Evaluation plan

- **Data:** ASQA (Stelmakh et al., 2022) via ALCE (Gao et al., 2023), a fixed seeded subset of 200 questions.
- **Systems:** vanilla RAG · hybrid retrieval · + uniform deletion · + uniform re-citation · + CiteRepair. Ablations remove the retrieval-gap step, abstention or citation pruning, and vary the verifier threshold.
- **Metrics:** ASQA str-EM (correctness), ALCE citation recall and precision, error-type distribution, abstention rate, LLM calls, tokens, verifier calls and latency.
- **Validity:** independent judge model, 150 human-labelled sentence-citation pairs with Cohen's kappa, and paired bootstrap tests with Holm correction.

> **Scope note.** The diagnosis-and-repair framing is our proposal. We do not claim novelty until we complete a fuller comparison with closely related work, such as CiteFix (Maheshwari et al., 2025) and Generate-then-Refine (Qian et al., 2024). Results will be reported whether or not they favour the method.

## Repository layout

```
citerepair/      pipeline code (retrieval, llm, answer parsing, verify, repair, evaluate, refcheck, cli)
configs/         experiment configs (default.yaml = main run, smoke.yaml = offline test)
tests/           offline unit tests and a tiny fixture dataset
scripts/         data download
docs/            USAGE.md (how to run) and the project summary PDF
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests                                  # offline, no API key needed
python -m citerepair.cli all --config configs/smoke.yaml   # offline end-to-end run
```

The full experiment setup (data download, API key, pilot, main run, human labelling) is in [docs/USAGE.md](docs/USAGE.md).

## Key references

- P. Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
- T. Gao, H. Yen, J. Yu, D. Chen. *Enabling Large Language Models to Generate Text with Citations (ALCE).* EMNLP 2023. [arXiv:2305.14627](https://arxiv.org/abs/2305.14627)
- N. F. Liu, T. Zhang, P. Liang. *Evaluating Verifiability in Generative Search Engines.* Findings of EMNLP 2023. [ACL Anthology](https://aclanthology.org/2023.findings-emnlp.467)
- I. Stelmakh et al. *ASQA: Factoid Questions Meet Long-Form Answers.* EMNLP 2022. [ACL Anthology](https://aclanthology.org/2022.emnlp-main.566)
- H. Rashkin et al. *Measuring Attribution in Natural Language Generation Models.* Computational Linguistics, 2023. [ACL Anthology](https://aclanthology.org/2023.cl-4.2/)
- S.-Q. Yan, J.-C. Gu, Y. Zhu, Z.-H. Ling. *Corrective Retrieval Augmented Generation.* 2024. [arXiv:2401.15884](https://arxiv.org/abs/2401.15884)
- A. Asai et al. *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* ICLR 2024. [arXiv:2310.11511](https://arxiv.org/abs/2310.11511)
- H. Maheshwari, S. Tenneti, A. Nakkiran. *CiteFix: Enhancing RAG Accuracy Through Post-Processing Citation Correction.* 2025. [arXiv:2504.15629](https://arxiv.org/abs/2504.15629)
- H. Qian et al. *On the Capacity of Citation Generation by Large Language Models.* 2024. [arXiv:2410.11217](https://arxiv.org/abs/2410.11217)
- H. Joren et al. *Sufficient Context: A New Lens on Retrieval Augmented Generation Systems.* ICLR 2025. [arXiv:2411.06037](https://arxiv.org/abs/2411.06037)
- L. Tang, P. Laban, G. Durrett. *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents.* EMNLP 2024. [ACL Anthology](https://aclanthology.org/2024.emnlp-main.499)
- J. Wallat, M. Heuss, M. de Rijke et al. *Correctness is not Faithfulness in RAG Attributions.* 2024. [arXiv:2412.18004](https://arxiv.org/abs/2412.18004)

## Contact

Questions and feedback are welcome through GitHub issues.
