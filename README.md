# CiteRepair: Diagnose-then-Repair Citation Verification for Reducing Hallucinations and Citation Errors in RAG

Undergraduate thesis · Department of Computer Science & Engineering, University of Asia Pacific · CSE 400, Group 03 · 2026

**Team:** Sadia Afrin Mohona, Rabea Sultana Shazia, Md. Yeamin Bhuiyan
**Supervisor:** Prof. Dr. Bilkis Jamal Ferdosi · **Co-supervisor:** Asma Mariam

> **Status:** work in progress. The design and implementation are done; experiments are running now.

---

## Abstract

Large Language Models (LLMs) are widely used for question answering, but they often produce **hallucinations**: confident statements that are false or not grounded in any source. Retrieval-Augmented Generation (RAG) reduces this by giving the model retrieved documents and asking it to cite them. However, **a citation being present does not mean it is correct.** Human audits of generative search engines found that only about half of generated sentences were fully supported by their citations [4]. Even strong models often fail to fully support their answers [3].

**CiteRepair** is a modular RAG framework that makes citations verifiable and corrects them when they fail. Every citation is bound to a specific retrieved passage. After the answer is generated, a natural-language-inference (NLI) verifier checks each sentence against the passages it cites. When a sentence is not supported, CiteRepair diagnoses **why**:

- **Citation error:** another retrieved passage supports the sentence, so CiteRepair re-cites it.
- **Retrieval gap:** the supporting evidence was retrieved but not shown to the model, so CiteRepair adds it and cites it.
- **Unsupported claim:** no evidence exists, so CiteRepair removes the sentence (hallucination removal).

If too little of the answer is supported, CiteRepair **abstains** instead of answering. The framework needs no model training and works with black-box LLM APIs such as Gemini. A secondary module checks bibliographic references against Crossref and Semantic Scholar to detect fabricated or mis-attributed papers.

We will evaluate CiteRepair on the ASQA benchmark from ALCE [3, 5], measuring citation recall, citation precision, answer correctness, abstention and cost, with human annotation to validate the automatic judge.

---

## Architecture

```mermaid
flowchart TD
  Q[User query] --> R["1. Retrieval module<br/>BM25 + dense embeddings, fused and reranked"]
  R -->|top-5 passages| G["2. Generation module<br/>LLM answers with numbered citations [1] [2]"]
  R -->|deeper passages, rank 6-20| V
  G --> V{"3. Citation verification module<br/>NLI: does the cited passage support the sentence?"}
  V -->|supported| K[Keep sentence]
  V -->|citation error| C[Re-cite to the correct passage]
  V -->|retrieval gap| A[Add missing evidence and cite]
  V -->|unsupported claim| X[Remove sentence]
  K --> T{"4. Abstention check<br/>enough supported content?"}
  C --> T
  A --> T
  X --> T
  T -->|yes| O[Verified answer with correct citations]
  T -->|no| AB[Abstain: not enough evidence]
  O --> E["5. Evaluation module<br/>citation recall and precision, correctness, cost"]
  AB --> E
```

### Modules

| # | Module | What it does | Tools / models |
| --- | --- | --- | --- |
| 1 | **Retrieval** | Finds the passages most relevant to the query by combining keyword search (BM25) and semantic search (dense embeddings), then reranking | BM25, BAAI/bge-small-en-v1.5, cross-encoder reranker |
| 2 | **Generation** | The LLM writes the answer using only the retrieved passages and cites each claim with a passage number | Gemini 2.5 Flash (replaceable by any LLM) |
| 3 | **Citation verification and correction** | Checks every sentence against its cited passages with NLI, diagnoses the error type, and re-cites, adds evidence or removes the sentence | DeBERTa-v3 NLI |
| 4 | **Abstention** | Refuses to answer when too little of the answer is supported by evidence | Rule on share of supported sentences |
| 5 | **Evaluation and logging** | Scores citation quality, correctness and cost with an independent judge, and logs every step | ALCE metrics, separate NLI judge, human labels |
| + | **Reference checker** | Verifies that cited papers exist and that title, authors, year and DOI match | Crossref API, Semantic Scholar API |

### How a query becomes a verified answer

1. The user asks a question.
2. The **retrieval module** ranks candidate passages and passes the top 5 to the LLM, keeping the next 15 in reserve.
3. The **generation module** writes an answer in which every sentence cites passage numbers such as `[1][3]`.
4. The **verification module** checks each sentence. Correct citations are kept. A wrong citation is replaced with the passage that supports the sentence. Evidence from the reserve passages is added when needed. Claims with no support are removed.
5. The **abstention check** returns the verified answer, or abstains if most of the answer was unsupported.
6. The **evaluation module** records citation recall and precision, answer correctness, number of API calls and latency.

---

## Literature Review

### 1. Retrieval-Augmented Generation

RAG was introduced by **Lewis et al. (2020)** [1]. It combines a neural retriever with a text generator so that answers draw on an external document collection instead of only on what the model memorised. Later work shows that retrieval quality strongly affects the output. Models use evidence at the start or end of the context much better than evidence in the middle (**Liu et al.**, *Lost in the Middle*, TACL) [13]. Passages that are related but don't contain the answer can mislead the model (**Cuconasu et al., 2024**) [14]. On benchmarks such as **BEIR** [15], keyword retrieval (BM25) remains a strong baseline, which motivates our hybrid keyword + semantic retriever.

### 2. Corrective and self-reflective RAG

**CRAG** (Yan et al., 2024) [6] adds a lightweight evaluator that rates retrieved documents and triggers corrective actions, such as refining the documents or falling back to web search, when retrieval is poor. **Self-RAG** (Asai et al., ICLR 2024) [7] trains the LLM to emit special reflection tokens that decide when to retrieve and whether its output is relevant and supported. These works show that checking evidence before and after generation reduces hallucination. However, Self-RAG requires training the model, and both focus on retrieval quality rather than on whether each individual citation is correct. CiteRepair takes the corrective idea from CRAG but applies it at the level of each sentence's citation, without training.

### 3. Hallucination detection and reduction

Surveys classify hallucinations as content that contradicts the source (intrinsic) or cannot be verified from it (extrinsic) (**Ji et al., 2022**; **Huang et al.**) [16, 17]. Detection methods include sampling consistency (**SelfCheckGPT**, EMNLP 2023) [18], self-verification with planned questions (**Chain-of-Verification**, Findings of ACL 2024) [19], and checking atomic facts against a knowledge source (**FActScore**, EMNLP 2023) [20]. **RAGTruth** (ACL 2024) [21] provides word-level hallucination labels for RAG outputs. **MiniCheck** (EMNLP 2024) [11] shows that a small fact-checking model can match GPT-4 at a fraction of the cost. This supports using a lightweight NLI verifier in CiteRepair. **Sufficient Context** (Joren et al., ICLR 2025) [10] shows that models often answer instead of abstaining when the retrieved context is insufficient, which motivates our abstention module.

### 4. Citation generation and correctness

**ALCE** (Gao et al., EMNLP 2023) [3] is the standard benchmark for LLM answers with citations. It defines **citation recall** (is each sentence supported by its citations?) and **citation precision** (is each citation needed?), measured with NLI. **Liu et al. (2023)** [4] audited commercial generative search engines and found that only 51.5% of sentences were fully supported and 74.5% of citations supported their sentence. **Rashkin et al. (2023)** [2] formalised *attribution*: whether a statement can be attributed to an identified source.

Several methods fix citations after generation:

- **RARR** (Gao et al., ACL 2023) [22] retrieves evidence and revises the output.
- **CiteFix** (Maheshwari et al., 2025) [8] re-maps generated facts to the best-matching source.
- **Generate-then-Refine** (Qian et al., 2024) [9] adds missing citations and removes irrelevant ones.

**Trust-Align** (Song et al., ICLR 2025) [23] trains models to give grounded citations and to refuse when evidence is lacking. **Wallat et al. (2024)** [12] warn that a citation can be *correct*, in that the passage supports the claim, without being *faithful*, in that the model did not actually use it.

For bibliographic references, **CiteME** (Press et al., 2024) [24] shows that LLMs rarely identify the correct paper for a claim. **OpenScholar** (Asai et al., 2024) [25] reports that general LLMs frequently fabricate scientific citations. **CiteGuard** (Choi et al., 2025) [26] validates citations through retrieval.

### 5. Evaluation of RAG systems

**RAGAS** (EACL 2024) [27] and **ARES** (NAACL 2024) [28] score RAG outputs automatically for faithfulness and relevance. **RAGChecker** (NeurIPS 2024) [29] separates retrieval errors from generation errors. **AttributionBench** (Findings of ACL 2024) [30] shows that automatic attribution judges reach only about 80% F1. For that reason, CiteRepair evaluation uses a judge model separate from its own verifier and validates it against human labels.

### Comparison of key related work

| Work | Venue | Approach | Needs training? | Checks each citation? | Fixes citations? | Abstains? |
| --- | --- | --- | --- | --- | --- | --- |
| Self-RAG [7] | ICLR 2024 | Reflection tokens during generation | Yes | Partly | No | No |
| CRAG [6] | Preprint 2024 | Retrieval evaluator + corrective retrieval | Evaluator only | No | No | No |
| ALCE [3] | EMNLP 2023 | Benchmark + NLI citation metrics | No | Yes (evaluation) | No | No |
| RARR [22] | ACL 2023 | Research and revise output | No | Yes | Revises text | No |
| CiteFix [8] | Preprint 2025 | Post-hoc re-mapping of citations | No | Yes | Re-cites | No |
| Generate-then-Refine [9] | Preprint 2024 | Add and remove citations | No | Yes | Re-cites | No |
| Trust-Align [23] | ICLR 2025 | Alignment for grounded citation + refusal | Yes | Yes | No | Yes |
| **CiteRepair (ours)** | Thesis 2026 | Diagnose each failed citation, then re-cite, add evidence, or remove; abstain if needed | **No** | **Yes** | **Yes, by error type** | **Yes** |

### Research gap

Existing work either improves retrieval (CRAG), trains the model (Self-RAG, Trust-Align), or applies **one** uniform fix to every bad citation (CiteFix, Generate-then-Refine). Little prior work asks **why** a particular citation failed: a wrong passage cited, evidence missed, or a claim with no evidence at all. Few test whether matching the fix to the cause gives more reliable citations at low cost. CiteRepair addresses this gap with a training-free, model-agnostic framework, evaluated on a standard benchmark with human validation.

---

## References

1. P. Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
2. H. Rashkin et al. *Measuring Attribution in Natural Language Generation Models.* Computational Linguistics 49(4), 2023. [ACL Anthology](https://aclanthology.org/2023.cl-4.2/)
3. T. Gao, H. Yen, J. Yu, D. Chen. *Enabling Large Language Models to Generate Text with Citations.* EMNLP 2023. [arXiv:2305.14627](https://arxiv.org/abs/2305.14627)
4. N. F. Liu, T. Zhang, P. Liang. *Evaluating Verifiability in Generative Search Engines.* Findings of EMNLP 2023. [ACL Anthology](https://aclanthology.org/2023.findings-emnlp.467)
5. I. Stelmakh, Y. Luan, B. Dhingra et al. *ASQA: Factoid Questions Meet Long-Form Answers.* EMNLP 2022. [ACL Anthology](https://aclanthology.org/2022.emnlp-main.566)
6. S.-Q. Yan, J.-C. Gu, Y. Zhu, Z.-H. Ling. *Corrective Retrieval Augmented Generation.* 2024. [arXiv:2401.15884](https://arxiv.org/abs/2401.15884)
7. A. Asai, Z. Wu, Y. Wang et al. *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* ICLR 2024. [arXiv:2310.11511](https://arxiv.org/abs/2310.11511)
8. H. Maheshwari, S. Tenneti, A. Nakkiran. *CiteFix: Enhancing RAG Accuracy Through Post-Processing Citation Correction.* 2025. [arXiv:2504.15629](https://arxiv.org/abs/2504.15629)
9. H. Qian, Y. Fan, R. Zhang et al. *On the Capacity of Citation Generation by Large Language Models.* 2024. [arXiv:2410.11217](https://arxiv.org/abs/2410.11217)
10. H. Joren et al. *Sufficient Context: A New Lens on Retrieval Augmented Generation Systems.* ICLR 2025. [arXiv:2411.06037](https://arxiv.org/abs/2411.06037)
11. L. Tang, P. Laban, G. Durrett. *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents.* EMNLP 2024. [ACL Anthology](https://aclanthology.org/2024.emnlp-main.499)
12. J. Wallat, M. Heuss, M. de Rijke et al. *Correctness is not Faithfulness in RAG Attributions.* 2024. [arXiv:2412.18004](https://arxiv.org/abs/2412.18004)
13. N. F. Liu et al. *Lost in the Middle: How Language Models Use Long Contexts.* Transactions of the ACL (TACL). [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)
14. F. Cuconasu et al. *The Power of Noise: Redefining Retrieval for RAG Systems.* SIGIR 2024. [arXiv:2401.14887](https://arxiv.org/abs/2401.14887)
15. N. Thakur et al. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS 2021 Datasets and Benchmarks. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663)
16. Z. Ji et al. *Survey of Hallucination in Natural Language Generation.* ACM Computing Surveys, 2022. [arXiv:2202.03629](https://arxiv.org/abs/2202.03629)
17. L. Huang et al. *A Survey on Hallucination in Large Language Models: Principles, Taxonomy, Challenges, and Open Questions.* ACM Transactions on Information Systems. [arXiv:2311.05232](https://arxiv.org/abs/2311.05232)
18. P. Manakul, A. Liusie, M. J. F. Gales. *SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models.* EMNLP 2023. [arXiv:2303.08896](https://arxiv.org/abs/2303.08896)
19. S. Dhuliawala et al. *Chain-of-Verification Reduces Hallucination in Large Language Models.* Findings of ACL 2024. [ACL Anthology](https://aclanthology.org/2024.findings-acl.212/)
20. S. Min et al. *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.* EMNLP 2023. [arXiv:2305.14251](https://arxiv.org/abs/2305.14251)
21. C. Niu et al. *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models.* ACL 2024. [ACL Anthology](https://aclanthology.org/2024.acl-long.585)
22. L. Gao et al. *RARR: Researching and Revising What Language Models Say, Using Language Models.* ACL 2023. [ACL Anthology](https://aclanthology.org/2023.acl-long.910)
23. M. Song et al. *Measuring and Enhancing Trustworthiness of LLMs in RAG through Grounded Attributions and Learning to Refuse.* ICLR 2025. [arXiv:2409.11242](https://arxiv.org/abs/2409.11242)
24. O. Press et al. *CiteME: Can Language Models Accurately Cite Scientific Claims?* 2024. [arXiv:2407.12861](https://arxiv.org/abs/2407.12861)
25. A. Asai et al. *OpenScholar: Synthesizing Scientific Literature with Retrieval-augmented LMs.* 2024. [arXiv:2411.14199](https://arxiv.org/abs/2411.14199)
26. Y. M. Choi, X. Guo, Y. R. Fung, Q. Wang. *CiteGuard: Faithful Citation Attribution for LLMs via Retrieval-Augmented Validation.* 2025. [arXiv:2510.17853](https://arxiv.org/abs/2510.17853)
27. S. Es, J. James, L. Espinosa-Anke, S. Schockaert. *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* EACL 2024 (Demos). [ACL Anthology](https://aclanthology.org/2024.eacl-demo.16)
28. J. Saad-Falcon, O. Khattab, C. Potts et al. *ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems.* NAACL 2024. [ACL Anthology](https://aclanthology.org/2024.naacl-long.20)
29. D. Ru et al. *RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation.* NeurIPS 2024. [arXiv:2408.08067](https://arxiv.org/abs/2408.08067)
30. Y. Li, X. Yue, Z. Liao et al. *AttributionBench: How Hard is Automatic Attribution Evaluation?* Findings of ACL 2024. [ACL Anthology](https://aclanthology.org/2024.findings-acl.886)
