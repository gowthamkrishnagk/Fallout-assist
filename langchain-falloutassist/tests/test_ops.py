"""Read-only operations endpoints: overview, alerts, tracing list, feedback trend, evals."""

import json
import os
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from falloutassist_next import ops, storage, web
from auth_helper import sign_in


def _investigation(issue, tier="high", route=(), review=False, minutes_ago=5, status="preview"):
    created = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat()
    item = {"id": uuid.uuid4().hex, "issue_key": issue, "issue_updated": created, "tier": tier,
            "status": status, "reasons": ["test"], "source_keys": ["SAC-1"],
            "query_step": "Activate", "query_error": "E1",
            "settings": {**storage.settings(), "retrieval_route": list(route),
                         "review_required": review,
                         "source_details": [{"key": "SAC-1", "url": "", "origins": ["local", "rovo"]}]},
            "comment_body": "draft", "trace_id": "trace-1", "rerank": []}
    storage.save_investigation(item, "tester", {"investigation_id": item["id"]})
    with storage.connect() as db:  # place the row at a controlled time in the window
        db.execute("UPDATE investigations SET created_at=? WHERE id=?", (created, item["id"]))
    return item["id"]


def _stage(stage, status, elapsed=100, **extra):
    return {"stage": stage, "status": status, "reason": f"{stage} {status}", "elapsed_ms": elapsed, **extra}


class OpsEndpointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        original = storage.connect
        path = self.directory / "ops.sqlite3"
        for target in (patch.object(storage, "database_backend", return_value="sqlite"),
                       patch.object(storage, "connect", side_effect=lambda: original(path)),
                       patch.dict(os.environ, {"SESSION_SECRET": "isolated-ops-test-secret",
                                               "SYNAPT_SYNC_DIR": str(self.directory / "sync"),
                                               "EVALUATION_REPORT_DIR": str(self.directory / "eval"),
                                               "SYNAPT_CLIENT_ID": "", "SYNAPT_CLIENT_SECRET": "",
                                               "SYNAPT_PROVIDER_ID": ""})):
            target.start()
            self.addCleanup(target.stop)
        storage.initialize()
        storage.update_settings({"scan_interval_minutes": 0, "ingest_interval_minutes": 0}, "tester")
        self.client = TestClient(web.app)
        self.addCleanup(self.client.close)
        sign_in(self.client)
        ops._kept.clear()
        self.addCleanup(ops._kept.clear)

    def test_long_windows_count_every_run_and_answer_from_memory(self):
        with storage.connect() as db:
            db.executemany("INSERT INTO investigations (id,issue_key,issue_updated,tier,status,reason_json,source_keys_json,"
                           "query_step,query_error,settings_json,comment_body,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                           [(f"run-{n}", "SAC-1", "", "low", "preview", "[]", "[]", "", "", "{}", "",
                             (datetime.now(timezone.utc) - timedelta(days=20)).isoformat()) for n in range(2300)])
        url = "/api/ops/overview?hours=720"
        self.assertEqual(self.client.get(url).json()["investigations"]["total"], 2300)
        _investigation("SAC-2")
        storage.update_settings({"publish_enabled": True, "dry_run": False}, "tester")
        with patch.object(ops, "overview", side_effect=AssertionError("must not be computed in the request")):
            kept = self.client.get(url).json()
        self.assertEqual((kept["investigations"]["total"], kept["publishing"]["mode"]), (2300, "live"))
        self.assertEqual(self.client.get("/api/ops/overview?hours=24").json()["investigations"]["total"], 1)
        ops._renew(720)
        self.assertEqual(self.client.get(url).json()["investigations"]["total"], 2301)

    def test_overview_never_sorts_the_whole_activity_log(self):
        with storage.connect() as db:
            plans = [row["detail"] for query, actions in (
                ("SELECT * FROM audit_events WHERE created_at>=? AND action IN (?) ORDER BY created_at DESC LIMIT 9", 1),
                ("SELECT action,COUNT(*) FROM audit_events WHERE action IN (?,?) AND created_at>=? GROUP BY action", 2))
                for row in db.execute("EXPLAIN QUERY PLAN " + query, ("x",) * (actions + 1))]
        self.assertTrue(all("idx_audit_action_created" in plan for plan in plans), plans)

    def test_overview_counts_tiers_review_and_source_health(self):
        _investigation("SAC-10", "high", [_stage("local_search", "success", 120, candidate_count=4),
                                           _stage("rovo_mcp", "success", 900)])
        for index in range(4):
            _investigation(f"SAC-2{index}", "low", [_stage("local_search", "success", 80),
                                                    _stage("rovo_mcp", "timeout", 8000)], review=True)
        _investigation("SAC-99", "high", [_stage("local_search", "success")], minutes_ago=60 * 30)
        response = self.client.get("/api/ops/overview?hours=24")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["investigations"]["total"], 5)
        self.assertEqual(data["investigations"]["tiers"], {"high": 1, "medium": 0, "low": 4})
        self.assertEqual(data["investigations"]["review_required"], 4)
        self.assertEqual(data["investigations"]["previous_total"], 1)
        self.assertEqual(data["sources"]["local"]["state"], "healthy")
        self.assertEqual(data["sources"]["rovo_mcp"]["state"], "down")
        self.assertEqual(data["sources"]["rovo_mcp"]["statuses"], {"success": 1, "timeout": 4})
        self.assertEqual(data["sources"]["synapt"]["state"], "disabled")
        self.assertEqual(data["sources"]["local"]["latency_ms"]["p95"], 120)
        self.assertEqual(data["publishing"]["mode"], "dry_run")
        self.assertEqual(sum(bucket["total"] for bucket in data["timeline"]), 5)
        ids = {alert["id"] for alert in data["alerts"]}
        self.assertIn("source_down:rovo_mcp", ids)
        self.assertIn("review_rate_high", ids)
        self.assertEqual(data["alerts"][0]["severity"], "critical")

    def test_model_usage_sums_calls_time_and_tokens_per_stage(self):
        item_id = _investigation("SAC-50", "high", [_stage("local_search", "success")])
        calls = [{"stage": "rerank", "status": "ok", "elapsed_ms": 900,
                  "usage": {"tokens": {"input": 1200, "output": 80}, "tokens_reported": True}},
                 {"stage": "draft", "status": "error", "elapsed_ms": 3000, "usage": {}},
                 {"stage": "rerank", "status": "not_called"}]
        with storage.connect() as db:
            import json as _json
            settings = _json.loads(db.execute("SELECT settings_json FROM investigations WHERE id=?", (item_id,)).fetchone()[0])
            settings["llm_calls"] = calls
            db.execute("UPDATE investigations SET settings_json=? WHERE id=?", (_json.dumps(settings), item_id))
        usage = self.client.get("/api/ops/overview").json()["model_usage"]
        self.assertEqual(usage["stages"]["rerank"], {"calls": 1, "errors": 0, "cache_hits": 1, "p50_ms": 900.0,
                                                     "p95_ms": 900.0, "input_tokens": 1200, "output_tokens": 80})
        self.assertEqual(usage["stages"]["draft"]["errors"], 1)
        self.assertTrue(usage["tokens_reported"])

    def test_alerts_for_scan_not_running_publish_errors_and_synapt(self):
        storage.update_settings({"scan_interval_minutes": 5, "synapt_mode": "always"}, "tester")
        storage.audit("worker", "jira_publish_failed", "SAC-7", {"investigation_id": "x", "reason": "HTTPError"})
        sync = self.directory / "sync"
        sync.mkdir()
        (sync / "sync_state.json").write_text(json.dumps({"last_error": "token expired", "pushed": 3}), "utf-8")
        (sync / "sync.log").write_text("2026-12-12 ok\n2026-12-12 ERROR push failed for SAC-1\n", "utf-8")
        data = self.client.get("/api/ops/overview").json()
        ids = {alert["id"] for alert in data["alerts"]}
        self.assertTrue({"scan_not_running", "publish_errors", "synapt_unconfigured",
                         "synapt_sync_errors"} <= ids, ids)
        self.assertEqual(data["synapt"]["sync"]["state"]["pushed"], 3)
        self.assertEqual(data["publishing"]["recent_failures"][0]["issue_key"], "SAC-7")
        storage.audit("worker", "scan_completed", "jira", {"scanned": 1})
        ids = {alert["id"] for alert in self.client.get("/api/ops/overview").json()["alerts"]}
        self.assertNotIn("scan_not_running", ids)

    def test_overview_with_no_data_reports_not_available_values(self):
        data = self.client.get("/api/ops/overview?hours=1").json()
        self.assertIsNone(data["investigations"]["review_rate"])
        self.assertIsNone(data["sources"]["local"]["latency_ms"]["p50"])
        self.assertEqual(data["sources"]["local"]["state"], "idle")
        self.assertFalse(data["synapt"]["sync"]["available"])
        self.assertEqual(data["alerts"], [])
        self.assertEqual(self.client.get("/api/ops/overview?hours=0").status_code, 400)
        self.assertEqual(self.client.get("/api/ops/overview?hours=2161").status_code, 400)
        quarter = self.client.get("/api/ops/overview?hours=2160")
        self.assertEqual((quarter.status_code, len(quarter.json()["timeline"])), (200, 91))

    def test_investigation_list_filters_and_route_summary(self):
        _investigation("SAC-1", "high", [_stage("local_search", "success", 50)])
        failed = _investigation("SAC-2", "low", [_stage("local_search", "success", 50),
                                                 _stage("synapt", "unavailable", 30)], review=True)
        rows = self.client.get("/api/ops/investigations").json()["rows"]
        self.assertEqual(len(rows), 2)
        rows = self.client.get("/api/ops/investigations?failed=true").json()["rows"]
        self.assertEqual([row["id"] for row in rows], [failed])
        self.assertEqual(rows[0]["failed_stages"], ["synapt"])
        self.assertEqual(rows[0]["route_elapsed_ms"], 80)
        self.assertEqual(rows[0]["origins"], ["local", "rovo"])
        self.assertTrue(rows[0]["review_required"])
        self.assertEqual(len(self.client.get("/api/ops/investigations?review=no").json()["rows"]), 1)
        self.assertEqual(self.client.get("/api/ops/investigations?tier=bad").status_code, 400)

    def test_feedback_trend_counts_votes_and_most_down_voted(self):
        storage.add_feedback("SAC-1", "SAC-100", "down", "wrong step", "a", None)
        storage.add_feedback("SAC-2", "SAC-100", "down", "", "b", None)
        storage.add_feedback("SAC-3", "SAC-200", "up", "", "c", None)
        data = self.client.get("/api/ops/feedback-trend?days=7").json()
        self.assertEqual((data["up"], data["down"]), (1, 2))
        self.assertEqual(data["most_down_voted"][0], {"candidate_key": "SAC-100", "down": 2, "up": 0})
        self.assertEqual(sum(day["down"] for day in data["daily"]), 2)
        self.assertEqual(data["recent_notes"][0]["note"], "wrong step")

    def test_evaluations_read_reports_written_by_the_evaluator(self):
        self.assertEqual(self.client.get("/api/ops/evaluations").json()["reports"], [])
        folder = self.directory / "eval"
        folder.mkdir()
        (folder / "report.json").write_text(json.dumps({
            "case_count": 1, "top_k": 5, "hit_rate_at_k": 1.0, "recall_at_k": 1.0, "mrr_at_k": 0.5,
            "latency_ms": {"p50": 10, "p95": 10}, "scope": "local",
            "cases": [{"id": "c1", "hit": True, "recall": 1.0, "reciprocal_rank": 0.5,
                       "elapsed_ms": 10, "returned_keys": ["A-1", "A-2"], "expected_source_keys": ["A-2"]}]}), "utf-8")
        (folder / "other.json").write_text("{}", "utf-8")
        reports = self.client.get("/api/ops/evaluations").json()["reports"]
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["mrr_at_k"], 0.5)
        self.assertEqual(reports[0]["cases"][0]["id"], "c1")

    def test_list_and_alert_queries_use_indexes_not_full_scans(self):
        plans = {}
        with storage.connect() as db:
            for name, sql, args in (
                    ("latest", "SELECT * FROM investigations ORDER BY created_at DESC LIMIT ?", (5,)),
                    ("window", "SELECT * FROM investigations WHERE created_at>=? ORDER BY created_at DESC LIMIT ?", ("2026", 5)),
                    ("action", "SELECT * FROM audit_events WHERE action=? ORDER BY id DESC LIMIT 1", ("scan_completed",)),
                    ("audit_window", "SELECT * FROM audit_events WHERE created_at>=? AND action IN (?,?) ORDER BY created_at DESC LIMIT ?", ("2026", "a", "b", 5))):
                plans[name] = " ".join(row[-1] for row in db.execute("EXPLAIN QUERY PLAN " + sql, args).fetchall())
        self.assertIn("idx_investigations_created", plans["latest"])
        self.assertIn("idx_investigations_created", plans["window"])
        self.assertIn("idx_audit_action", plans["action"])
        self.assertIn("USING INDEX", plans["audit_window"])  # action or time index, never a full scan
        for name, plan in plans.items():  # every step reads through an index
            self.assertIn("USING", plan, name)

    def test_ops_routes_are_read_only_and_documented(self):
        self.assertEqual(self.client.post("/api/ops/overview").status_code, 405)
        schema = self.client.get("/openapi.json").json()
        self.assertEqual(schema["paths"]["/api/ops/overview"]["get"]["tags"], ["Operations APIs"])


class SyncStateParsingTests(unittest.TestCase):
    def test_error_fields_are_detected_only_when_populated(self):
        self.assertTrue(ops._sync_error("last_error", "boom"))
        self.assertFalse(ops._sync_error("last_error", ""))
        self.assertFalse(ops._sync_error("error_count", 0))
        self.assertTrue(ops._sync_error("status", "failed"))
        self.assertFalse(ops._sync_error("status", "ok"))


if __name__ == "__main__":
    unittest.main()
