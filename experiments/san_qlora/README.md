# Step 8A-9 | SAN-only open-weight model fine-tuning

## Quick start (Kaggle)

1. Import `step_8a_9_san_qlora.ipynb` as a new notebook.
2. Set the accelerator to GPU T4 or T4 x2 and enable Internet. The notebook uses one GPU only.
3. Attach the original `Manuel_Maintenance_SAN_Projet_Integrateur.pdf` as a private input dataset. The notebook checks the exact SHA-256 and all 44 source excerpts; it does not ingest Brocade or any other PDF.
4. Run all cells from the beginning. Set `PDF_PATH` in cell 1 only if automatic discovery fails. For Colab, choose a GPU and upload the PDF into `/content`.
5. Download `san_qlora_adapter_*.zip` after actual training, and `san_qlora_results_*.zip` after evaluation. The exports are in `/kaggle/working` (or `/content`). Keep the training artifacts private unless redistribution is authorized.

No Groq or other hosted inference API is used. The packages and approximately 6.2 GB of open model files download from the Internet. Do not install the notebook's dependencies in the Windows project environment: use the separate Kaggle/Colab runtime.

## Dataset and design

- Source: SAN-MAN-001, cover revision 1.1, SHA-256 `caec09fa5cadf68924ac1c75194498aaa9329d8c5e5cf1071939b3b50002b3f9`.
- 44 manually authored fact groups: 30 train, 6 validation, 8 held-out.
- 120 training rows: two question wordings per training fact, each with and without a verified source excerpt. 12 validation rows. 17 test questions (9 new wordings of trained facts and 8 held-out groups). No test question is used in training. This single-document split cannot establish independent-document generalization.
- Four conditions on the identical test set: original backbone or QLoRA adapter, each without or with local BM25 retrieval. The RAG index comprises 44 verified excerpts, not reference answers. This is a standalone experiment, not the production pgvector/LangGraph pipeline.
- Exact match and token F1 are lexical proxies. The notebook exports a blinded review sheet for actual human evaluation. No training loss, GPU performance, adapter, or generated answer score is supplied in advance.
- The model is `HuggingFaceTB/SmolLM3-3B` (Apache 2.0), pinned to revision `c1f9e2cb15ec2191fafba9892e1db8bf986f3104`. Three epochs of NF4 QLoRA; only the trainable adapters update. The training cell requires successful optimizer steps, finite loss and changed adapter weights before exporting.

## Files

- Notebook: self-contained, with embedded fact groups; the PDF is the only dataset input.
- `fact_groups.jsonl`: curated evidence, pages, questions, answers and split assignments.
- `train.jsonl`, `validation.jsonl`, `test.jsonl`: exact reproducible dataset rows generated from the notebook.
- `retrieval.jsonl`: measured offline BM25 selections for the 17 test questions, not LLM answers.
- `VALIDATION.md`: offline checks executed before delivery and limitations.

The PDF is not bundled because you already have the original. No production files, database records, inference settings, benchmark checkpoints or package dependencies are modified. This is LLM SFT, not the separate multilingual reranker fine-tuning requested in the original project specification.
