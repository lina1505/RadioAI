# RadioAI — Multi-Agent Chest X-Ray Pre-Reading System


🎥 **Demo:** [watch on LinkedIn](https://lnkd.in/p/ebUF9jbx)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![n8n](https://img.shields.io/badge/n8n-EA4B71?logo=n8n&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

> **Team project** · Advanced Deep Learning – AI Automation · ESPRIT · 2026
> ⚠️ Academic research prototype — **not a medical device, no clinical validation, no diagnosis.**

RadioAI takes a **frontal chest X-ray** and returns a **checked, structured research report**. It combines three things:

1. a **calibrated CNN** that scores four findings,
2. a **RAG** that retrieves how similar findings were described in historical radiology reports,
3. **two LLM agents** (Writer → Verifier) that turn this evidence into source-grounded questions for a specialist, without inventing diagnoses.

The whole pipeline is orchestrated by **n8n** and served by **FastAPI**, from one webhook call to the final JSON report.

---

## 🏗️ Architecture

```
 n8n Webhook (POST X-ray)
        │
        ▼
 FastAPI /prepare ──► DenseNet121 (PadChest, frozen) + linear heads + Platt calibration
        │              → LOW / UNCERTAIN / HIGH per finding
        │              → input checks: frontal view, orientation, polarity
        │
        ├─ route = FINDING_SPECIFIC ──► RAG: MPNet retrieval (top-50 reports)
        │                                    → MedCPT cross-encoder reranking (4 sentences/report)
        │                                    → source checks → ≤ 3 exact historical quotes
        └─ other routes ──────────────► ABSTAIN (no retrieval)
        │
        ▼
 FastAPI /agents ──► Writer V3 (GPT-OSS-20B via Groq)
                       → Python validator (JSON, source IDs, exact quotes)
                       → Verifier V3: APPROVE / REVISE / REJECT
                       → bounded revision or SAFE_FALLBACK
        │
        ▼
 n8n reply: report + full trace (JSON)
```

**Safety by design:** historical quotes are tagged `HISTORICAL_ONLY` and are never treated as evidence about the uploaded patient. The LLMs cannot invent sources or diagnoses, and `/prepare` → `/agents` calls are linked by a signed short-lived token.

---

## 📊 Results

**Image model** (IU Chest X-ray / OpenI, 70/15/15 split by exam, held-out test set)

| Finding | Test AUC |
|---|---|
| Global abnormality | 0.780 |
| **Cardiomegaly** | **0.887** |
| Pulmonary opacity | 0.691 |
| Atelectasis | 0.794 |

- Backbone selection: PadChest DenseNet121 had the best validation AUC (0.803) among 4 pretrained backbones (NIH, CheXpert, MIMIC-CXR).
- **Calibration** (Platt scaling): expected calibration error 0.141 → **0.017** (global abnormality) and 0.165 → **0.012** (opacity).
- Fine-tuning was tested (+0.016 AUC on global abnormality) but rejected because it fell below a pre-set +0.02 threshold. The frozen model was simpler to maintain.

**RAG** (13,206 report sentences from the TRAIN split only)

| Retrieval method (68 active proxy-positive cases) | P@3 |
|---|---|
| Random | 0.108 |
| MPNet, no reranker | 0.730 |
| MPNet + MedCPT, 1 sentence/report | 0.706 |
| **MPNet + MedCPT, 4 sentences/report + source checks (final)** | **0.814** |

Extra "smart" agents (LLM Evidence Curator, LLM gate, lexical gate) were tested and **rejected**: they scored lower (0.62–0.77) and added cost.

**Agents:** prompts iterated V1 → V2 → V3. In targeted tests, Verifier V3 correctly approved valid abstention and rejected fabricated passage IDs and invented terms. The end-to-end n8n demo ran with the agent stage in 3.6 s.

<details>
<summary>Grad-CAM examples (model explanations, not medically verified regions)</summary>

![Grad-CAM](docs/gradcam_examples.png)
</details>

---

## 🛠️ Tech stack

**Vision:** PyTorch, TorchXRayVision (DenseNet121), scikit-learn (linear heads, Platt calibration), Grad-CAM
**RAG:** sentence-transformers (all-mpnet-base-v2), MedCPT cross-encoder, BM25 / MiniLM / Qdrant (experiments)
**Agents:** Groq API, GPT-OSS-20B, structured JSON outputs, Python validation
**Orchestration & serving:** n8n, FastAPI, Docker

---

## 🚀 Run it locally (Windows)

**Prerequisites:** Python 3.11 (`py -3.11`), Docker Desktop running, a [Groq API key](https://console.groq.com/keys), ports 8000 and 5678 free.

1. **Configure the keys**
   ```powershell
   copy .env.example .env
   py -c "import secrets; print('radioai_' + secrets.token_hex(24))"   # generates RADIOAI_API_KEY
   ```
   Fill `GROQ_API_KEY` and `RADIOAI_API_KEY` in `.env`.

2. **Install and start** (creates `.venv`, installs CPU dependencies, starts n8n in Docker, then FastAPI):
   ```powershell
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\01_INSTALLER_ET_LANCER.ps1"
   ```

3. **Import the workflow** in n8n (`http://localhost:5678`): *Import from File* → `radioai_workflow.json`.
   In nodes **2** and **3**, replace `REPLACE_WITH_YOUR_RADIOAI_API_KEY` in the `X-RadioAI-Key` header with your `RADIOAI_API_KEY`. Then **Save** and **Publish**.

4. **Run the demo** (in a second terminal):
   ```powershell
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\02_TESTER_RADIOAI.ps1"
   # another image:
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\02_TESTER_RADIOAI.ps1" -Image "ImageTest\demo_03_val044_cardiomegaly_opacity.png"
   ```
   The result is saved to `resultat_demo.json`.

---

## 📁 Repository structure

```
RadioAI/
├── radioai_api.py              # FastAPI: /prepare (CNN + RAG), /agents (Writer → Verifier), /health
├── radioai_bundle/             # CNN backbone + heads, view/orientation checks, frozen RAG cache, V3 prompts, SHA-256 manifest
├── radioai_workflow.json       # n8n workflow (4 nodes)
├── docker-compose.n8n.yml      # n8n service
├── 01_INSTALLER_ET_LANCER.ps1  # install + launch
├── 02_TESTER_RADIOAI.ps1       # end-to-end test
├── ImageTest/                  # 3 demo X-rays
├── notebooks/                  # full Kaggle experiments (data, CNN, RAG, agents)
└── docs/                       # technical report (with prompt library) + figures
```

📘 Full methodology, every experiment and all prompt versions: [`docs/RadioAI_Technical_Report.pdf`](docs/RadioAI_Technical_Report.pdf)

---

## ⚠️ Limitations

- Labels are **MeSH / rule-based proxies**, not radiologist-verified diagnoses. RAG relevance uses silver labels.
- No reliable patient IDs, so a patient-independent split cannot be proven.
- 9.7% of proxy-positive test cases fell below the LOW threshold (target: 5%).
- The deployed RAG uses **7 precomputed queries** (`rag_by_query.json`). It cannot search arbitrary new topics at runtime.
- Agent comparisons use only a few selected cases. Approval by the Verifier is not a measure of medical correctness.

---

## 👥 Team

Built together by the 5DS3 team at ESPRIT:
**Lina Ben Abdallah**, Malak Zaalouni, Asma Gueza, Rania Belhassine, Eya Latiri, Eya Lajimi.

**Data & models:** IU Chest X-ray collection (Open-i, Indiana University), TorchXRayVision PadChest weights, sentence-transformers MPNet, NCBI MedCPT. Only three demo images are included. The full dataset is not redistributed.
