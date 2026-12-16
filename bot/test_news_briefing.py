"""실행: python -m unittest discover -s bot"""

import contextlib
import datetime
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import requests

import news_briefing as nb

KST = datetime.timezone(datetime.timedelta(hours=9))
TODAY = "2026-12-16"


class FakeKakao:
    """카카오 서버 대역. down 에 든 사람은 연결이 안 된다."""

    def __init__(self):
        self.down = set()
        self.fail_first = 0
        self.send_error = None
        self.send_tries = 0
        self.received = []

    def post(self, url, data=None, headers=None, timeout=None):
        if "oauth" in url:
            name = data["refresh_token"]
            if name in self.down:
                raise requests.exceptions.ConnectTimeout("timed out")
            if self.fail_first:
                self.fail_first -= 1
                raise requests.exceptions.ConnectTimeout("timed out")
            return SimpleNamespace(ok=True, json=lambda: {"access_token": name})
        self.send_tries += 1
        if self.send_error:
            raise self.send_error
        text = json.loads(data["template_object"])["text"]
        self.received.append((headers["Authorization"].removeprefix("Bearer "), text))
        return SimpleNamespace(ok=True)

    @property
    def names(self):
        return [name for name, _ in self.received]


class BriefingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.remote, self.repo, tokens = root / "remote.git", root / "repo", root / "tokens"
        self.git(root, "init", "-q", "--bare", "-b", "main", str(self.remote))
        self.git(root, "init", "-q", "-b", "main", str(self.repo))
        for args in (
            ("config", "user.name", "test"),
            ("config", "user.email", "test@example.com"),
            ("config", "core.autocrlf", "false"),
            ("remote", "add", "origin", str(self.remote)),
            ("commit", "-q", "--allow-empty", "-m", "init"),
            ("push", "-q", "-u", "origin", "main"),
        ):
            self.git(self.repo, *args)
        tokens.mkdir()
        for name in ("alice", "bob"):
            (tokens / f"{name}.json").write_text(json.dumps({"refresh_token": name}), "utf-8")

        self.kakao = FakeKakao()
        self.summarize = mock.Mock(return_value=([], "힘내세요"))
        self.clock = datetime.datetime(2026, 12, 16, 7, 0, tzinfo=KST)
        for p in (
            mock.patch.multiple(
                nb,
                TOKEN_DIR=tokens,
                LEGACY_TOKEN_FILE=root / "none.json",
                PAGES_DIR=str(self.repo),
                PAGES_URL="https://example.com",
                KAKAO_REST_KEY="key",
                get_news=lambda: [],
                summarize_with_claude=self.summarize,
            ),
            mock.patch.object(nb, "now_kst", lambda: self.clock, create=True),
            mock.patch.object(nb.requests, "post", self.kakao.post),
            mock.patch.object(nb.time, "sleep"),
            mock.patch.dict(
                os.environ,
                {"ANTHROPIC_API_KEY": "x", "KAKAO_REST_KEY": "key", "GITHUB_EVENT_NAME": "workflow_dispatch"},
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

    def git(self, cwd, *args):
        return subprocess.run(
            ["git", "-C", str(cwd), *args], check=True, capture_output=True, encoding="utf-8"
        ).stdout

    def run_main(self, **kwargs):
        """실패 종료면 True. Actions 처럼 원격에 올라간 상태만 다음 실행에 남긴다."""
        failed = False
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                nb.main(**kwargs)
            except SystemExit:
                failed = True
        self.git(self.repo, "fetch", "-q")
        self.git(self.repo, "reset", "-q", "--hard", "origin/main")
        self.git(self.repo, "clean", "-fdq")
        return failed

    def test_retries_when_connection_times_out(self):
        self.kakao.fail_first = 2
        self.assertFalse(self.run_main())
        self.assertEqual(self.kakao.names, ["alice", "bob"])

    def test_one_unreachable_recipient_does_not_block_others(self):
        self.kakao.down = {"alice"}
        self.assertTrue(self.run_main())
        self.assertEqual(self.kakao.names, ["bob"])

    def test_next_run_sends_only_to_missed_without_new_summary(self):
        self.kakao.down = {"alice"}
        self.run_main()
        self.kakao.down = set()
        self.assertFalse(self.run_main())
        self.assertEqual(self.kakao.names, ["bob", "alice"])
        self.assertEqual(self.kakao.received[0][1], self.kakao.received[1][1])
        self.assertEqual(self.summarize.call_count, 1)

    def test_does_not_send_twice_after_success(self):
        self.run_main()
        self.assertFalse(self.run_main())
        self.assertEqual(self.kakao.names, ["alice", "bob"])

    def test_force_sends_to_everyone_again(self):
        self.run_main()
        self.run_main(force=True)
        self.assertEqual(self.kakao.names, ["alice", "bob"] * 2)

    def test_new_day_makes_new_briefing(self):
        self.run_main()
        self.clock += datetime.timedelta(days=1)
        self.run_main()
        self.assertEqual(self.kakao.names, ["alice", "bob"] * 2)
        self.assertEqual(self.summarize.call_count, 2)

    def test_page_without_record_counts_as_sent(self):
        (self.repo / "archive").mkdir()
        (self.repo / "archive" / f"{TODAY}.html").write_text("old", "utf-8")
        self.assertFalse(self.run_main())
        self.assertEqual(self.kakao.names, [])
        self.assertEqual(self.summarize.call_count, 0)

    def test_read_timeout_on_send_is_not_retried_immediately(self):
        self.kakao.send_error = requests.exceptions.ReadTimeout("slow")
        self.assertTrue(self.run_main())
        self.assertEqual(self.kakao.send_tries, 2)

    def test_delayed_schedule_before_seven_is_skipped(self):
        self.clock = self.clock.replace(hour=1)
        with mock.patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}):
            self.assertFalse(self.run_main())
        self.assertEqual(self.kakao.names, [])
        self.assertEqual(self.summarize.call_count, 0)

    def test_manual_run_before_seven_is_sent(self):
        self.clock = self.clock.replace(hour=1)
        self.run_main()
        self.assertEqual(self.kakao.names, ["alice", "bob"])

    def test_public_repo_never_contains_recipient_names(self):
        self.run_main()
        history = self.git(self.repo, "log", "-p")
        self.assertNotIn("alice", history)
        self.assertNotIn("bob", history)


if __name__ == "__main__":
    unittest.main()
