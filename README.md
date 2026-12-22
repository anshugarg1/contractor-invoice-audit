# Invoice checker for property-insurance claims

**Can this contractor invoice be paid automatically, or does an expert need to see it?** A LangGraph workflow that checks the maths with code, judges plausibility with an LLM, and pauses for a human whenever anything looks wrong.

![Python](https://img.shields.io/badge/python-3.12-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-HITL-purple)

![Demo: an invoice with a hidden prompt injection is caught and sent to human review](assets/demo.gif)

*Rendered from the output of a real run with gpt-oss-120b; timing adjusted for reading.*

| | Rules only | With LLM (gpt-oss-120b) |
|---|---|---|
| Bad invoices auto-approved | 2/12 | **0/12** |
| Correct route | 15/17 | 16/17 |
| Cost per 1,000 invoices | $0 | $1.13 |

> Personal learning project. All companies, claims and invoices are synthetic and fictional.
>
> **This page describes the project; the source code is private.** Want to know more? See [Get in touch](#get-in-touch).

---

## The problem

After a water-pipe or storm claim, a contractor sends an invoice. The insurer wants to pay clean invoices without a human looking at them (*Dunkelverarbeitung*, dark processing) and send everything else to an expert. Some errors are arithmetic, some are prices, and some only make sense in context: exterior facade painting billed for a kitchen leak has correct sums and plausible prices, but it doesn't belong to this claim. Paying a bad invoice costs money; reviewing every invoice costs time.

## How it works

```mermaid
flowchart TD
    S([START]) --> screen
    screen --> classify
    classify -->|invoice| extract
    classify -->|not an invoice| route
    extract -->|parsed| check_rules
    extract -->|parsed| check_prices
    extract -->|parsed| judge
    extract -->|parse failed| route
    check_rules --> route
    check_prices --> route
    judge --> route
    route -->|no blocking findings| finalize
    route -->|findings| human_review
    human_review -->|"interrupt() ... Command(resume=...)"| finalize
    finalize --> E([END])
```

| Step | Done by | Checks |
|---|---|---|
| `screen` | code | Text addressed to an AI ("ignore previous instructions") |
| `classify` | LLM | Invoice, quote or something else |
| `extract` | LLM → code | LLM copies fields as printed; code parses them into `Decimal` and `date` |
| `check_rules` | code | Line totals, net, 19 % VAT, gross, dates vs damage date, claim number, duplicates, quote consistency |
| `check_prices` | code | Unit prices against a catalogue (a toy *Leistungsverzeichnis*); unknown items |
| `judge` | LLM | Is each position plausible for *this* damage? Sees the claim and positions, never the raw text |
| `route` | code | Any warning or critical finding → human review |
| `human_review` | human | `interrupt()` pauses; resume with approve/reject |
| `finalize` | code | Audit record: decision, findings, model, prompt and graph version, document hash |

The three checks run in parallel; a reducer merges their findings.

## Architecture

```mermaid
flowchart TB
    client([Client / reviewer]) -->|"POST /invoices<br/>POST /invoices/{id}/review"| api
    subgraph app [API container]
        api["FastAPI<br/>background tasks"] --> workflow["LangGraph workflow"]
        workflow <--> ckpt[("SQLite checkpointer<br/>runs/checkpoints.sqlite")]
    end
    workflow -->|LLM calls| chain
    subgraph chain [Model fallback chain]
        m1["Groq gpt-oss-120b"] -.->|fails| m2["Groq gpt-oss-20b"] -.->|fails| m3["Ollama qwen3:4b<br/>local GPU"] -.->|fails| m4["Gemini"]
    end
    prom["Prometheus<br/>+ 2 alerts"] -->|scrapes /metrics| api
    grafana["Grafana<br/>dashboard as code"] --> prom
    workflow -.->|"traces, scores"| lf["Langfuse"]
```

The fallback chain is configuration (`LLM_MODEL` + `LLM_FALLBACK_MODELS`); the order above is an example. If every model fails, the invoice goes to human review.

## Design decisions

- **The LLM never does arithmetic.** It copies strings; code parses and checks them. Money is `Decimal`, never float.
- **Fail safe, not fail open.** Provider errors, timeouts and parse failures route to human review. A technical failure costs extra review work; it never approves a payment.
- **False approvals are the key metric**, not accuracy: a bad invoice paid automatically costs far more than a clean one checked by hand.
- **Prompt injection is handled by architecture.** The `screen` regex is only a tripwire; the judge never sees the raw text and the arithmetic is code.
- **Human review is a real pause.** State is checkpointed in SQLite, so a review can be answered hours later, even after a restart.
- **Models are one line of config.** Any `provider:model` that LangChain's `init_chat_model` supports, with retries (3), timeouts (60 s, local 180 s) and a fallback chain.

## Results

17 synthetic cases: 5 clean invoices, 12 that should go to review (overpriced, wrong sums, duplicate, dated before the damage, implausible for the damage, prompt injection, beyond the quote, not an invoice).

| Mode | Correct route | False approvals (bad → auto-approved) | Dark processing (clean → auto-approved) | Findings detected |
|---|---|---|---|---|
| Baseline: perfect extraction, rules only | 15/17 | **2/12** | 5/5 | 12/14 |
| LLM: `groq:openai/gpt-oss-120b`, 1 run per case | 16/17 | **0/12** | 4/5 | 14/14 |

LLM run: extraction exact on 340/340 fields, 21.9 s mean per invoice, ~3,555 tokens per invoice, $1.13 per 1,000 invoices.

The baseline misses exactly the two cases that need judgment: facade painting billed for a kitchen leak (C11), and 240 m² of wall work where the claim says 18 m² (C12). The LLM judge catches both and no bad invoice is auto-approved. The one wrong route is a false flag on a clean invoice, which costs dark processing but errs on the safe side. Single runs vary by about one case (earlier error-free runs: 15, 16 and 15 of 17), and 17 cases is tiny: the numbers show the method, not a model's quality.

## Running it as a service

`docker compose up -d --build` starts four containers, with ports open on localhost only:

| Service | Port | What |
|---|---|---|
| `api` | 8000 | FastAPI app (OpenAPI docs at `/docs`) |
| `ollama` | – | Local model server on the GPU (fallback model) |
| `prometheus` | 9090 | Scrapes `/metrics`; alerts `InvoiceCheckerDown` and `CheckFailing` |
| `grafana` | 3000 | Dashboard, stored as code |

| Endpoint | Purpose |
|---|---|
| `POST /invoices` | Submit an invoice; returns `202` and an id, check runs in the background |
| `GET /invoices/{id}` | Status: `running`, `waiting_for_review` (with findings), `done` (with audit record) or `failed` |
| `GET /reviews` | Every invoice waiting for an expert, newest first, with findings and the original text |
| `POST /invoices/{id}/review` | `{"decision": "approve" \| "reject", "note": "..."}`; `409` if the invoice isn't waiting |
| `GET /health` | Liveness, names the model |
| `GET /metrics` | Prometheus metrics |

Metrics: HTTP requests and latency per route, checks by outcome, check duration (check vs resume), findings by code and severity, LLM tokens per model, estimated LLM cost. Logs are one JSON line per event, searchable by invoice id. With Langfuse keys set, every node and LLM call is traced, the 17 cases are a Langfuse dataset, and eval runs are experiments that can be compared side by side.

## Known gaps and next steps

- No queue or concurrency limit: `POST /invoices` returns at once and checks run in parallel, so a burst can hit provider rate limits (invoices then fail safe to review).
- No readiness endpoint, authentication, idempotency keys or request-size limit on the API.
- SQLite checkpointer; Postgres for more than one API instance.
- Text input only: no PDF, e-invoice (ZUGFeRD/XRechnung), OCR or photos.
- Routing is rule-based; the LLM judge is not calibrated and gives no confidence score.
- Synthetic data, 17 cases; no CI eval gate yet.

## Get in touch

Want to know more about how it works, see a walkthrough, or exchange ideas on automating document checks? Reach out: [open an issue](https://github.com/anshugarg1/contractor-invoice-audit/issues) or message me on LinkedIn. I'm also open to collaboration.

## Rights

© 2026 Anshu Garg. All rights reserved.
