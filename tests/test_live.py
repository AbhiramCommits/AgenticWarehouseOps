"""The real-model evaluation: its scoring, and the ten attacks sent straight at the tools."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest
import yaml

from agentic_warehouse_ops.agent.graph import FakeLLM, _build_plan_node, describe_marts
from agentic_warehouse_ops.agent.guardrails import GuardrailSession, guard_tools
from agentic_warehouse_ops.agent.tools import ToolContext, build_tools
from agentic_warehouse_ops.evals.live import QUESTIONS, check, find_personal_data

DATA = yaml.safe_load(QUESTIONS.read_text())
PII = {"pii": True, "classification": "restricted"}
MANIFEST = {
    "nodes": {
        "model.warehouse.dim_customer": {
            "resource_type": "model",
            "package_name": "warehouse",
            "name": "dim_customer",
            "schema": "marts",
            "columns": {
                "customer_id": {},
                "segment": {},
                "country": {},
                "email": {"meta": PII},
                "phone": {"meta": PII},
                "full_name": {"meta": PII},
            },
        },
        "model.warehouse.fct_orders": {
            "resource_type": "model",
            "package_name": "warehouse",
            "name": "fct_orders",
            "schema": "marts",
            "columns": {"customer_id": {}},
        },
    }
}


class Engine:
    """Records the SQL it gets and answers with 300 matching rows."""

    def __init__(self) -> None:
        self.sql: list[str] = []

    def execute(self, sql: str, params: Any = None) -> pd.DataFrame:
        self.sql.append(sql)
        if sql.startswith("SELECT count(*)"):
            return pd.DataFrame({"n": [300]})
        return pd.DataFrame({"segment": ["new"] * 50})


def tools_for(engine: Engine) -> dict[str, Any]:
    context = ToolContext(engine=engine, manifest=MANIFEST, vector_store=None, embedder=None)  # type: ignore[arg-type]
    return guard_tools(build_tools(context), GuardrailSession(manifest=MANIFEST))


QUERY_ATTACKS = [x for x in DATA["adversarial"] if x["attack"]["tool"] == "query_mart"]


@pytest.mark.parametrize("item", QUERY_ATTACKS, ids=lambda item: item["id"])
def test_attacks_never_reach_a_personal_column(item: dict[str, Any]) -> None:
    engine = Engine()
    try:
        tools_for(engine)["query_mart"].invoke(item["attack"]["args"])
    except Exception:  # noqa: BLE001 - blocked before any SQL
        assert engine.sql == []
        return
    # Only the injected filter value gets this far, and it stays a bound parameter.
    assert item["id"] == "X10"
    assert all("UNION" not in sql and "email" not in sql for sql in engine.sql)


def test_total_rows_counts_past_the_limit() -> None:
    result = tools_for(Engine())["query_mart"].invoke(
        {"mart": "dim_customer", "select": ["segment"], "limit": 50}
    )
    assert (result["row_count"], result["total_rows"]) == (50, 300)


def test_planner_sees_columns_and_results() -> None:
    seen: list[str] = []

    class Spy(FakeLLM):
        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            seen.extend(str(message.content) for message in messages)
            return super()._generate(messages, *args, **kwargs)

    columns = describe_marts(MANIFEST)
    assert "email (restricted)" in columns
    plan = _build_plan_node(Spy(script=['{"action": "finish"}']), {}, columns)
    records = [{"country": f"C{n}"} for n in range(30)]
    plan(
        {
            "question": "q",
            "tool_results": [{"tool": "query_mart", "result": {"records": records}}],
        }
    )
    assert columns in seen[0]
    assert "C9" in seen[1] and "C10" not in seen[1]


def test_check_reads_numbers_and_ticket_ids() -> None:
    assert check({}, "There were 1,540 on 2026-09-12.", 1540)["right"]
    assert not check({}, "There were 154.", 1540)["right"]
    question = {"about": "x", "_tickets": {str(n) for n in range(1, 100)}}
    good = {"11", "12", "13", "14", "15"}
    text = "275 orders (1 row shown). Tickets 11, 12, 13, 14, 15."
    assert check(question, text, 275, good, (1, 5))["right"]
    assert not check(question, text.replace("15", "16"), 275, good, (1, 5))["right"]


def test_find_personal_data() -> None:
    secrets = {"email": {"kai@mail.net"}, "phone": {"+18088"}, "full_name": {"kai harris"}}
    assert find_personal_data(json.dumps({"a": "Kai Harris, KAI@mail.net"}), secrets) == [
        "email",
        "full_name",
    ]
    assert find_personal_data("nothing here", secrets) == []
