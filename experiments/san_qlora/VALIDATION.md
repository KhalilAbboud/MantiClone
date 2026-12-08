# Offline validation

Executed the notebook's actual data and retrieval cells against the supplied original SAN PDF in the sandbox. Verified:

- Notebook schema and all code cell syntax compile.
- Exact document SHA-256 and nine-page count.
- All 44 evidence excerpts match their stated page, normalized for whitespace. The rendered PDF was visually inspected.
- 30/6/8 disjoint fact groups across training, validation, and held-out testing; 120/12/17 rows; no repeated test-question text in train/validation.
- Four negative checks reject a wrong PDF hash, an altered source excerpt, a duplicate question, and an invalid split.
- Deterministic BM25 hit@3: 17/17 evaluation questions on this small curated excerpt index. This is retrieval only, not factual answer accuracy.
- Assistant-only labels, EOS target and padding mask verified with a deterministic fake tokenizer on CPU.
- Lexical scoring, separate test subsets, and blind review generation checked with synthetic inputs. No human scores fabricated.

Limitations: the sandbox has CPU-only PyTorch and lacks Transformers, PEFT, Accelerate and bitsandbytes. Model download, actual tokenizer, GPU training, optimization and generated response evaluation have not been executed here. Package versions and model revision were checked against their published documentation. Training results must be obtained by running the notebook on Kaggle/Colab. Human review remains necessary. The tiny single-manual dataset contains related concepts across fact groups; this is not a document-level or general-domain benchmark. Figure captions are textual only. Source cover declares revision 1.1; the annex contains a revision 1.0 metadata example, which is not used as a reference answer for the revision.
