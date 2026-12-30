from __future__ import annotations

from sermonbot.cli import main
from sermonbot.doctor import CheckResult, check_js_runtime, check_python, format_report, run_checks


def test_python_check_passes_on_supported_runtime() -> None:
    result = check_python()
    assert result.status == "ok"
    assert "3." in result.detail


def test_js_runtime_fails_when_none_are_available(monkeypatch) -> None:
    monkeypatch.setattr("sermonbot.doctor.detect_js_runtimes", lambda: {})
    result = check_js_runtime()
    assert result.status == "fail"
    assert "Node.js 22+" in result.detail


def test_format_report_marks_failures() -> None:
    report = format_report(
        [
            CheckResult("Python", "ok", "3.13.14"),
            CheckResult("ffmpeg", "fail", "ffmpeg is not on PATH"),
        ]
    )
    assert "ffmpeg" in report
    assert "1 check(s) failed." in report


def test_doctor_command_runs(capsys) -> None:
    code = main(["doctor"])
    captured = capsys.readouterr()
    assert "Python" in captured.out
    assert "ffmpeg" in captured.out
    assert code in {0, 1}
    assert run_checks()
