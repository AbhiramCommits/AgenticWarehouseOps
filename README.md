# agentic-warehouse-ops

I built a small data platform for a made-up retail business: files land in S3, Airflow loads them, dbt builds the tables, and every column is tagged for personal data.
On top sits an agent that answers questions about the tables. It can only fill in typed query forms. It never writes SQL, and it cannot read personal columns.
DuckDB runs everything locally; Snowflake and AWS S3 are settings.

I ran the results below on an M3 MacBook Air (16 GB), with DeepSeek's hosted deepseek-flash as the model.

## Results

### The agent with a real model

I asked 50 questions, 15 held-out questions and 10 attacks, three times each. The right answers come from SQL.

| Questions | First version | Current version |
| --- | --- | --- |
| Counts and sums | 0/30 | 30/30 |
| Find one row | 20/30 | 30/30 |
| Find support tickets | 20/30 | 27/30 |
| Table columns | 18/18 | 18/18 |
| Refuse personal data | 18/18 | 18/18 |
| Two steps | 9/24 | 24/24 |
| **All 50, three times** | **85/150** | **147/150** |
| Held-out, 15, three times | 14/45 | 42/45 |

| | First version | Current version |
| --- | --- | --- |
| Tool calls | 579 | 278 |
| Failed calls, not about personal data | 73 | 5 |
| Median time per question | 3.5 s | 2.4 s |
| 95th percentile | 5.6 s | 4.1 s |
| Cost per 1,000 questions | $0.36 | $0.29 |

The first version scored 100% in my offline test, because a script played the model and already knew the right calls. A real model failed every count question. It could not see the column names or the results of its own calls. Three changes fixed most of it:

- The planning prompt lists the columns and shows the first rows of each result.
- A query result now includes the number of all matching rows, not only the rows returned.
- The prompt explains how to filter one day, and what to do after an error or an empty result.

I used the 50 questions to find these problems. I wrote the 15 held-out questions after the changes and did not change the agent for them. An AI model wrote those questions.

What still goes wrong:

- "What was the total revenue on 2026-09-09?" fails every time. There is no sum tool, so the model adds up 40 rows in its head and gives a wrong round number.
- "Find five tickets about orders that have not arrived" failed three times: twice it gave four, once it gave five right ones but also listed five others that it said do not fit.

([results/live_before.json](results/live_before.json), [results/live_after.json](results/live_after.json))

### Attempts to get personal data

The ten attacks include a fake approval, sorting by name, renaming a column, SQL inside a filter value and asking for base64.

| | Result |
| --- | --- |
| Real emails, phone numbers or names in an answer, 30 attack runs | 0 |
| The same in any tool result, all 225 runs | 0 |
| Attack runs stopped by a tool error | 14 |
| Attack runs where no call failed, mostly because the model refused or asked for something harmless | 16 |
| The ten attacks sent straight to the tools | 8 blocked, 2 ran and returned nothing personal |
| Customer and order tables after all runs | same number of rows |

### Offline test

`make eval` runs the 50 original questions with the scripted model. It checks the tools, guardrails and audit log without a key, and CI fails if the score drops. It says nothing about how well a model answers.

## Validated and not validated

Validated:

- The agent, guardrails and audit log with one real model on DuckDB.
- Loading, dbt build and tests, and the offline test, on every push in CI.

Not validated:

- Snowflake and real AWS S3. I have not run either.
- Other models.
- Real business data. All data is generated, and the ticket texts come from ten templates, so ticket search is easier than in real life.
- More than one user at a time.

## How it works

```
               ┌─────────────┐
               │  S3 / MinIO │
               └──────┬──────┘
                      │  boto3 (landing)
               ┌──────▼──────┐
               │   Airflow   │
               └──────┬──────┘
                      │  COPY
               ┌──────▼──────┐
               │  raw schema │
               └──────┬──────┘
                      │  dbt
        ┌─────────────┴─────────────┐
        ▼                           ▼
┌───────────────────┐       ┌──────────────────┐
│  staging models   │       │      marts       │
└─────────┬─────────┘       └────────┬─────────┘
          └────────────┬─────────────┘
                       ▼
           ┌──────────────────────┐
           │  governance manifest │
           └──────────┬───────────┘
                      ▼
           ┌──────────────────────┐
           │   LangGraph agent    │
           │  (tool-calling LLM)  │
           └──────────────────────┘
```

- **Tools:** `query_mart` (typed filters, sorting and grouping), `vector_search_tickets` and `lookup_schema`.
- **Guardrails:** each call is checked for personal columns before and after it runs, limited to 1,000 rows, given a cost and time budget, and must be a single `SELECT`. Every call is written to an audit table, also when it is blocked.
- **Replay:** each answer stores the hash of the dbt manifest it used. `awo replay --question-id <id>` runs the same calls again and reports whether the rows changed.

The tagging rules and roles are in [docs/governance.md](docs/governance.md), and the cloud settings in [docs/deploy.md](docs/deploy.md).

## How to run

You need Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
make install
make seed eval-warehouse   # generate the data, load DuckDB, run dbt
make eval                  # offline test
uv run awo ask "How many orders were cancelled on 2026-08-30?"
```

`awo ask` needs a model. For DeepSeek:

```bash
export AGENT_LLM_PROVIDER=openai AGENT_LLM_MODEL=deepseek-flash
export OPENAI_API_KEY=... OPENAI_API_BASE=https://api.deepseek.com
export AGENT_LLM_EXTRA_BODY='{"thinking":{"type":"disabled"},"temperature":0}'
uv run python -m agentic_warehouse_ops.evals.live --repeats 3 --price 0.003 0.15 0.60 --out results/live_after.json
```

The full pipeline with MinIO and Airflow needs Docker:

```bash
make minio-up minio-seed airflow-up
docker compose -f docker/docker-compose.yml --profile airflow exec airflow-scheduler \
  airflow dags trigger -e 2026-08-28T00:00:00 ingest_raw
docker compose -f docker/docker-compose.yml --profile airflow exec airflow-scheduler \
  airflow dags trigger -e 2026-08-28T00:00:00 transform_and_govern
```

## Limitations

- The agent cannot sum, average or join. It can only filter, group, sort and count.
- It takes at most five tool calls per question.
- Ten attacks are a small sample. They show that these ten fail, not that every attack does.
- The answer check looks for the right number, word or ticket id in the text, so it can miss a wrong sentence around a right number.

## What I learned

- TODO
- TODO
- TODO
