# Projects

## Ask Waheed: portfolio chatbot (RAG)
The chatbot on Waheed's portfolio website, which answers questions about his experience and projects.
- Retrieval-augmented generation over a markdown knowledge base, using hybrid search: BM25 keyword search plus dense embeddings (BGE-small), merged with reciprocal rank fusion.
- FastAPI backend deployed as a serverless function on Vercel (also runs in Docker); LLM calls through an OpenAI-compatible API (Groq, with Gemini as fallback).
- Guardrails: answers only from retrieved context, cites its sources, refuses off-topic requests and resists prompt injection; per-visitor rate limiting.
- Includes an evaluation script that checks retrieval hit rate, answer facts and refusal behaviour.

## PaperLens: cited question answering over AI research papers
A production retrieval-augmented generation (RAG) system that answers questions about ten AI research papers (ReAct, Chain-of-Thought, Tree of Thoughts, QLoRA, DPO, Mistral 7B, Mamba, Self-RAG, RAPTOR, GraphRAG), citing every sentence down to the PDF page.
- Ingestion: page-level PDF parsing with pypdf, removal of reference lists and running headers, repair of small-caps text, section-aware 220-word chunks (677 chunks).
- Retrieval: BM25 plus BGE-small embeddings merged with reciprocal rank fusion, then a cross-encoder reranker (MiniLM), with a per-paper cap for diverse sources.
- Answers: numbered sources, mandatory citations, automatic removal of invalid citations, and an explicit decline when the papers don't cover the question.
- Engineering: FastAPI on Vercel, answer caching, rate limiting, per-stage timings, GitHub Actions CI that runs tests and a retrieval evaluation and rebuilds the index when papers change.
- Evaluation: 30 questions (facts, comparisons, out-of-scope). The deployed pipeline (hybrid + reranker) reaches 100% paper@5, 92% evidence@5 and MRR 0.83. An ablation showed dense-only retrieval scores lower (73% evidence@5) on these technical papers and that the cross-encoder reranker gives the best ranking quality.
- Only CC BY 4.0 papers were included, after checking each paper's license.
- Live demo: https://paperlens-delta.vercel.app · Code: https://github.com/Waheediqbal-developer/paperlens

## Solar Production and Load Prediction
August 2024. Final project of the GIKI DNN Bootcamp, which won 2nd place among 53 participants.
- Time-series forecasting of solar power generation and electricity load.
- Integrated real-time weather data and engineered features such as sunrise/sunset and seasonal indicators.
- Reduced mean absolute error (MAE) by 11% through feature engineering and one-hot encoding.

## AI-Powered Age and Gender Detection (final year project)
June 2023 to June 2024. BS final year project at Virtual University of Pakistan.
- Detects faces and predicts age group and gender from images, built with OpenCV, scikit-learn, Python and Flask.
- Reached 92% test accuracy on diverse image datasets.

## Dental X-Ray Tooth Segmentation and Numbering
Computer vision project that finds, outlines and numbers every tooth (FDI 11-48) in panoramic dental X-rays. Rebuilt from scratch in December 2026 from an earlier independent research project; long-term interest is medical computer vision.
- Data: 598 panoramic radiographs (Humans in the Loop teeth dataset), 15,318 teeth, deterministic 70/15/15 split; test set 92 images, 2,403 teeth.
- Models compared with identical settings on a free Kaggle T4: YOLO26s-seg, YOLO26m-seg and YOLO11m-seg at 1024 px.
- Best small model (YOLO26s-seg, 11.5M parameters): mask mAP@50 0.940, mAP@50-95 0.601, finds 98.2% of teeth, numbering accuracy 89.5%, Dice 0.895, 72 ms per image on a T4. The medium models were within about 1 point on every metric.
- Own evaluation: Hungarian matching of predicted to true teeth, separating detection from numbering, plus a numbering confusion matrix.
- Error analysis: 96-98% of numbering errors are off by one tooth in the same arch; zero left-right mirror errors because horizontal-flip augmentation was disabled.
- Exported to ONNX and runs entirely in the browser with ONNX Runtime Web; a numpy reference of the post-processing matches Ultralytics.
- Live demo: https://waheediqbal-developer.github.io/dental-xray-segmentation/ ; code: https://github.com/Waheediqbal-developer/dental-xray-segmentation ; model: https://huggingface.co/Waheed007/dental-teeth-yolo26s-seg
