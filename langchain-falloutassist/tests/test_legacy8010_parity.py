"""8022's ticket index must hold exactly the records the 8010 index stores.

Compares the copied code with the repository-root 8010 sources, then runs the real
``ingest.ingest_jira`` (embedding and Chroma stubbed) and ``ticket_index`` on the same
Jira JSON and requires identical metadata, chunk by chunk."""
import ast
import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from falloutassist_next import ticket_index
from falloutassist_next.legacy8010 import ingest_rules

ROOT = Path(__file__).resolve().parents[2]
COPY = Path(ingest_rules.__file__).parent
SERVER = "https://jira.invalid"
HAS_8010 = (ROOT / "ingest.py").exists()

TABLE = ("|Cause|ReliesOn item left active after the plan change|\n"
         "|Solution applied|Disconnected the ReliesOn item and retried the failed step|\n"
         "|System modified|Salesforce|\n|MSISDN|7785551234|\n|BAN|123456789|")
SAC_BOT = ("Update from Salesforce:\n- *OrderStepId*: a1b2\n"
           "- *PR_Error_Description__c*: 14081 | Plan instance already cancelled for 7785551234\n"
           "This data was updated by the LCPR Order Fallout Tickets Bot.")
DESC = ("*Order Reason:* Change Plan\n*Order Type:* Change\n*Failed Step:* Cancel Addon in Aria\n"
        "*Error Description:* 14081 | Plan instance already cancelled")


def person(account, name):
    return {"accountId": account, "displayName": name}


def comment(cid, who, created, body):
    return {"id": cid, "author": who, "created": created, "body": body}


def resolved_at(created, who=person("lead", "Team Lead"), status="Resolved"):
    return {"histories": [{"created": created, "author": who,
                           "items": [{"field": "status", "toString": status}]}]}


ENGINEER, OTHER, BOT = person("eng", "Asha Engineer"), person("x", "Ravi Other"), person("bot", "SAC BOT")


def issue(key, comments, *, assignee=ENGINEER, changelog=None, description=DESC,
          summary="ORDER_FALLOUT: 17875550107 Failed Step: Cancel Addon in Aria", status="Resolved"):
    raw = {"key": key, "fields": {
        "summary": summary, "description": description, "status": {"name": status},
        "assignee": assignee, "updated": "2026-12-12T10:00:00.000+0530", "resolution": {"name": "Done"},
        "comment": {"comments": comments, "total": len(comments)}}}
    if changelog is not None:
        raw["changelog"] = changelog
    return raw


ISSUES = [
    # Team table by the assignee, anchored to the resolution event; SAC BOT error comment.
    issue("SAC-1001", [comment("1", BOT, "2026-12-12T09:50:00.000+0530", SAC_BOT),
                       comment("2", ENGINEER, "2026-12-12T09:59:30.000+0530", TABLE),
                       comment("3", OTHER, "2026-12-12T08:00:00.000+0530", "Looking into this one now, will update shortly.")],
          changelog=resolved_at("2026-12-12T10:00:00.000+0530")),
    # === FIX === block with chatter around it, no changelog.
    issue("SAC-1002", [comment("4", ENGINEER, "2026-12-12T09:00:00.000+0530",
                               "Hi team\n=== FIX ===\nRoot Cause: stale item\n# Open the item.\n# Retry the step.\n=== END ===\nThanks")]),
    # Pointer comment is kept; a FalloutAssist suggestion and a routing note are not.
    issue("SAC-1003", [comment("5", OTHER, "2026-12-12T09:00:00.000+0530",
                               "Suggested workaround (FalloutAssist) FA-SUGGESTION copy of another fix"),
                       comment("6", OTHER, "2026-12-12T09:01:00.000+0530", "This ticket is worked by Asha, the actual shift assignee"),
                       comment("7", OTHER, "2026-12-12T09:02:00.000+0530", "Duplicate ticket, please refer to SAC-900102 for the fix.")],
          assignee=None, changelog=resolved_at("2026-12-12T09:03:00.000+0530", who=OTHER)),
    # Two assignee comments inside the ±2 min window: two chunks.
    issue("SAC-1004", [comment("8", ENGINEER, "2026-12-12T09:59:00.000+0530", "reprocessed"),
                       comment("9", ENGINEER, "2026-12-12T10:00:30.000+0530",
                               "Cancelled the duplicate addon in Aria and re-triggered the step.")],
          changelog=resolved_at("2026-12-12T10:00:00.000+0530"), description="Error: Something failed badly in the Aria cancel addon call"),
    # Only a bare closer: no records.
    issue("SAC-1005", [comment("10", ENGINEER, "2026-12-12T09:00:00.000+0530", "done")]),
]


def _definitions(path: Path) -> dict[str, str]:
    source = path.read_text("utf-8")
    out = {}
    for node in ast.parse(source).body:
        names = ([node.name] if isinstance(node, ast.FunctionDef) else
                 [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else [])
        for name in names:
            out[name] = ast.get_source_segment(source, node)
    return out


@unittest.skipUnless(HAS_8010, "8010 sources (repository root) are not present")
class CopiedSourceTests(unittest.TestCase):
    def test_textclean_and_watable_are_byte_identical(self):
        for name in ("textclean.py", "watable.py"):
            self.assertEqual((ROOT / name).read_bytes(), (COPY / name).read_bytes(), name)

    def test_copied_ingest_definitions_are_unchanged(self):
        original = _definitions(ROOT / "ingest.py")
        copied = _definitions(COPY / "ingest_rules.py")
        names = set(copied) - {"_COMMENT_MARKERS", "_own_markers"}
        self.assertGreaterEqual(len(names), 16)
        for name in names:
            self.assertEqual(original[name], copied[name], name)

    def test_comment_markers_match_jirabot(self):
        values = {}
        for node in ast.parse((ROOT / "jirabot.py").read_text("utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        values[target.id] = node.value.value
        self.assertEqual(ingest_rules._COMMENT_MARKERS, (values["MARKER"], values["TEMPLATE_MARKER"]))


@unittest.skipUnless(HAS_8010, "8010 sources (repository root) are not present")
class RecordParityTests(unittest.TestCase):
    def _run_8010(self, raws):
        stored = []
        stubs = {
            "embedder": types.SimpleNamespace(embed=lambda texts, model: [[0.0] for _ in texts]),
            "vectordb": types.SimpleNamespace(
                add_tickets=lambda ids, s, e, d, metas, path: stored.extend(zip(ids, metas)),
                delete_ticket_by_source=lambda key, path: None,
                reset_ticket_collections=lambda path: None),
            "jirabot": types.SimpleNamespace(COMMENT_MARKERS=ingest_rules._COMMENT_MARKERS),
            "dotenv": types.SimpleNamespace(load_dotenv=lambda *a, **k: None),
        }
        saved = {name: sys.modules.get(name) for name in (*stubs, "ingest", "textclean", "watable")}
        sys.path.insert(0, str(ROOT))
        try:
            sys.modules.update(stubs)
            for name in ("ingest", "textclean", "watable"):
                sys.modules.pop(name, None)
            ingest = importlib.import_module("ingest")
            self.assertEqual(Path(ingest.__file__).resolve(), (ROOT / "ingest.py").resolve())
            jira = types.SimpleNamespace(server_url=SERVER)
            with patch.object(ingest, "_get_jira", return_value=jira), \
                 patch.object(ingest, "_search_jql", return_value=[ticket_index.as_issue(r) for r in raws]), \
                 patch.object(ingest, "_load_state", return_value={}), \
                 patch.object(ingest, "_save_state"):
                result = ingest.ingest_jira({"workaround_finder": {"ingest_jql": "project = SAC",
                                                                   "index_path": "unused",
                                                                   "selftest_after_ingest": False},
                                             "embed": {"model": "unused"}})
            self.assertTrue(result["ok"], result)
        finally:
            sys.path.remove(str(ROOT))
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
        return stored

    def test_records_match_ingest_jira_exactly(self):
        expected = self._run_8010(ISSUES)
        actual = [record for raw in ISSUES
                  for record in ticket_index.records_for_issue(ticket_index.as_issue(raw), SERVER)]
        self.assertEqual(expected, actual)
        keys = {meta["key"] for _, meta in actual}
        self.assertEqual(keys, {"SAC-1001", "SAC-1002", "SAC-1003", "SAC-1004"})
        self.assertEqual([cid for cid, _ in actual if cid.startswith("SAC-1004")], ["SAC-1004_c0", "SAC-1004_c1"])
        first = dict(actual)["SAC-1001_c0"]
        self.assertTrue(first["error"].startswith("14081 |"))
        self.assertEqual(first["wa_table"], "True")
        self.assertTrue(first["wa_solution"])


if __name__ == "__main__":
    unittest.main()
