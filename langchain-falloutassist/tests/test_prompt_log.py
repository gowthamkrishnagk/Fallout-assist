"""The prompt log is shared across stage threads and is bounded."""

import unittest

from falloutassist_next import execution, prompt_log


class PromptLogTests(unittest.TestCase):
    def test_calls_recorded_in_a_stage_thread_reach_the_investigation(self):
        def stage():
            with prompt_log.record("rerank", "v", "sys", "user"):
                return "done"
        token = prompt_log.start()
        try:
            execution.call(stage, 5)
            prompt_log.note("rerank", "v", cache="exact_hit")
            calls = prompt_log.collected()
        finally:
            prompt_log.reset(token)
        self.assertEqual([c["status"] for c in calls], ["ok", "not_called"])

    def test_each_call_keeps_its_steps_and_usage_but_not_the_live_recorder(self):
        token = prompt_log.start()
        try:
            with prompt_log.record("draft", "v", "s", "u") as call:
                self.assertIn("_recorder", call)
            saved = prompt_log.collected()[0]
        finally:
            prompt_log.reset(token)
        self.assertNotIn("_recorder", saved)
        self.assertEqual(saved["spans"], [])
        self.assertEqual(saved["usage"]["model_calls"], 0)

    def test_errors_are_recorded_and_re_raised(self):
        token = prompt_log.start()
        try:
            with self.assertRaises(RuntimeError), prompt_log.record("draft", "v", "s", "u"):
                raise RuntimeError("model down")
            self.assertEqual(prompt_log.collected()[0]["error_type"], "RuntimeError")
        finally:
            prompt_log.reset(token)

    def test_long_prompts_are_trimmed_and_nothing_is_kept_outside_a_run(self):
        token = prompt_log.start()
        try:
            with prompt_log.record("draft", "v", "s", "x" * 20000):
                pass
            self.assertLess(len(prompt_log.collected()[0]["user"]), prompt_log.PROMPT_CHARS + 100)
        finally:
            prompt_log.reset(token)
        with prompt_log.record("draft", "v", "s", "u"):
            pass
        self.assertEqual(prompt_log.collected(), [])


if __name__ == "__main__":
    unittest.main()
