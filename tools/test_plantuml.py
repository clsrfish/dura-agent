"""Run: uv run --with 'click>=8.1,<9' pytest tools/test_plantuml.py.

Set PLANTUML_TEST_CONTEXT=colima to include Docker/HTTP integration checks.
Integration fixtures live in a temporary directory, never in the repository.
Set TMPDIR to a Docker-shared directory if the default temp directory is not shared.
"""

import os
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from email.message import Message
from pathlib import Path
from unittest.mock import patch

import plantuml
from click.testing import CliRunner

SCRIPT = Path(__file__).with_name("plantuml.py").resolve()


class ClientTests(unittest.TestCase):
    def test_error_and_invalid_image_responses(self):
        headers = Message()
        headers["X-PlantUML-Diagram-Error"] = "Syntax Error"
        headers["X-PlantUML-Diagram-Error-Line"] = "2"
        with (
            patch.object(plantuml, "request", return_value=(headers, b"error image")),
            self.assertRaisesRegex(plantuml.ClientError, "line 2: Syntax Error"),
        ):
            plantuml.render("http://localhost", "@startuml\n@enduml", "svg", "/work")
        for content_type, body in (("text/html", b"<html>"), ("image/png", b"not an image")):
            headers = Message()
            headers["Content-Type"] = content_type
            with (
                patch.object(plantuml, "request", return_value=(headers, body)),
                self.assertRaises(plantuml.ClientError),
            ):
                plantuml.render("http://localhost", "@startuml\n@enduml", "png", "/work")

    def test_options(self):
        runner = CliRunner()
        with (
            patch.object(plantuml, "Server") as server,
            patch.object(plantuml, "jobs", return_value=[]) as jobs,
        ):
            result = runner.invoke(plantuml.main, ["render", "-f", "svg", "-o", "out", "*.puml"])
            self.assertEqual(result.exit_code, 0, result.output)
            jobs.assert_called_once_with(("*.puml",), "svg", Path("out"), server.return_value.root)
        image = b"\x89PNG\r\n\x1a\n"
        with (
            patch.object(plantuml, "Server") as server,
            patch.object(plantuml, "render", return_value=image) as render,
        ):
            server.return_value.root = Path.cwd()
            result = runner.invoke(
                plantuml.main,
                ["render", "--format", "png", "--pipe"],
                input="@startuml\nA -> B\n@enduml",
            )
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(result.stdout_bytes, image)
            self.assertEqual(render.call_args.args[2:], ("png", "/work"))

    def test_usage_errors_do_not_start_docker(self):
        runner = CliRunner()
        for args in (
            ["render", "--unknown", "a.puml"],
            ["render", "-o"],
            ["render", "--pipe", "a.puml"],
            ["render", "--pipe", "-o", "out"],
            ["render", "--format", "pdf"],
            ["render"],
            ["start", "unexpected"],
            ["--port", "0", "start"],
            ["--port", "65536", "start"],
            ["--root", str(SCRIPT), "start"],
            ["unknown"],
        ):
            with self.subTest(args=args), patch.object(plantuml, "Server") as server:
                result = runner.invoke(plantuml.main, args)
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn("Error:", result.output)
                server.assert_not_called()

    def test_help_and_completion_do_not_start_docker(self):
        runner = CliRunner()
        with patch.object(plantuml, "Server") as server:
            for args in (["--help"], ["render", "--help"], ["start", "-h"], ["cli", "--help"]):
                result = runner.invoke(plantuml.main, args)
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIn("Usage:", result.output)
            result = runner.invoke(
                plantuml.main,
                [],
                env={
                    "PLANTUML_COMPLETE": "bash_complete",
                    "COMP_WORDS": "plantuml.py st",
                    "COMP_CWORD": "1",
                },
                complete_var="PLANTUML_COMPLETE",
                prog_name="plantuml.py",
            )
            self.assertEqual(result.exit_code, 0, result.output)
            for name in ("start", "status", "stop"):
                self.assertIn(name, result.output)
            server.assert_not_called()

    def test_global_options_and_passthrough(self):
        runner = CliRunner()
        with patch.object(plantuml, "Server") as server:
            result = runner.invoke(
                plantuml.main,
                [
                    "--root",
                    str(Path.cwd()),
                    "--context",
                    "chosen",
                    "--port",
                    "18080",
                    "--image",
                    "custom:tag",
                    "--java-options=-Xmx1g",
                    "start",
                ],
                env={"PLANTUML_PORT": "18081", "PLANTUML_DOCKER_CONTEXT": "ignored"},
            )
            self.assertEqual(result.exit_code, 0, result.output)
            server.assert_called_once_with(
                root=Path.cwd(),
                context="chosen",
                port=18080,
                image="custom:tag",
                java_options="-Xmx1g",
            )
        with patch.object(plantuml, "Server") as server:
            result = runner.invoke(
                plantuml.main, ["build", "--build-arg", "HTTPS_PROXY=http://localhost:7897"]
            )
            self.assertEqual(result.exit_code, 0, result.output)
            server.return_value.build.assert_called_once_with(
                ("--build-arg", "HTTPS_PROXY=http://localhost:7897")
            )
            server.return_value.cli.return_value = 200
            result = runner.invoke(plantuml.main, ["cli", "--", "-checkonly", "*.puml"])
            self.assertEqual(result.exit_code, 200, result.output)
            server.return_value.cli.assert_called_once_with(("-checkonly", "*.puml"))
            server.return_value.cli.reset_mock()
            server.return_value.cli.return_value = 0
            result = runner.invoke(plantuml.main, ["testdot"])
            self.assertEqual(result.exit_code, 0, result.output)
            server.return_value.cli.assert_called_once_with(("-testdot",))

    def test_single_diagram_contract(self):
        self.assertEqual(plantuml.validate_source("@startuml diagram\n@enduml"), "diagram")
        for source in (
            "@startuml\n@enduml\n@startuml\n@enduml",
            "@startuml dir/name\n@enduml",
            "@startuml\nnewpage\n@enduml",
            "@startuml\npage 2x2\n@enduml",
        ):
            with self.subTest(source=source), self.assertRaises(plantuml.ClientError):
                plantuml.validate_source(source)

    def test_paths_and_named_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            folder = root / "nested"
            folder.mkdir()
            (folder / "a.puml").write_text("@startuml named_output\nA -> B\n@enduml")
            inputs = plantuml.jobs([str(folder / "*.puml")], "svg", Path("out"), root)
            self.assertEqual(inputs[0][2], "/work/nested")
            self.assertEqual(inputs[0][3], folder / "out" / "named_output.svg")
            with self.assertRaises(plantuml.ClientError):
                plantuml.container_directory(root.parent, root)
            with self.assertRaises(plantuml.ClientError):
                plantuml.jobs([str(root / "missing.puml")], "png", None, root)
            (folder / "b.puml").write_text("@startuml named_output\nA -> B\n@enduml")
            with self.assertRaises(plantuml.ClientError):
                plantuml.jobs([str(folder / "*.puml")], "svg", None, root)


@unittest.skipUnless(os.environ.get("PLANTUML_TEST_CONTEXT"), "Set PLANTUML_TEST_CONTEXT")
class HttpTests(unittest.TestCase):
    def test_render_and_lifecycle(self):
        with tempfile.TemporaryDirectory(prefix="plantuml-test-") as temp:
            root = Path(temp).resolve()
            environment = {
                "PLANTUML_ROOT": str(root),
                "PLANTUML_DOCKER_CONTEXT": os.environ["PLANTUML_TEST_CONTEXT"],
                "PLANTUML_PORT": "",
                "JAVA_TOOL_OPTIONS": "-Xmx512m",
            }
            with patch.dict(os.environ, environment):
                server = plantuml.Server()
                try:
                    nested = root / "nested"
                    nested.mkdir()
                    (root / "common.iuml").write_text(
                        'class "中文父类" as Parent\n', encoding="utf-8"
                    )
                    (nested / "part.iuml").write_text("!include ../common.iuml\n")
                    source = (
                        '@startuml\n!include part.iuml\nclass "中文子类" as Child\n'
                        "Parent <|-- Child\n@enduml\n"
                    )
                    (nested / "sample.puml").write_text(source, encoding="utf-8")
                    (nested / "named.puml").write_text(
                        source.replace("@startuml", "@startuml named_output"), encoding="utf-8"
                    )

                    def run(*args, stdin=None, cwd=root):
                        return subprocess.run(
                            [str(SCRIPT), *args],
                            input=stdin,
                            cwd=cwd,
                            capture_output=True,
                        )

                    first = run("render", "-f", "svg", "-o", "out", "nested/*.puml")
                    self.assertEqual(first.returncode, 0, first.stderr)
                    for name in ("sample", "named_output"):
                        image = nested / "out" / (name + ".svg")
                        ET.fromstring(image.read_bytes())
                        self.assertIn("中文父类", image.read_text(encoding="utf-8"))
                        self.assertEqual(image.stat().st_uid, os.getuid())
                    before = server.inspect()
                    process_before = plantuml.command(
                        [*server.docker, "top", server.name, "-eo", "pid,args"]
                    ).stdout
                    png = run("render", "nested/sample.puml")
                    self.assertEqual(png.returncode, 0, png.stderr)
                    self.assertTrue(
                        (nested / "sample.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
                    )
                    piped = run("render", "-f", "svg", "--pipe", stdin=source.encode(), cwd=nested)
                    self.assertEqual(piped.returncode, 0, piped.stderr)
                    ET.fromstring(piped.stdout)
                    self.assertIn("中文父类".encode(), piped.stdout)
                    after = server.inspect()
                    self.assertEqual(before["Id"], after["Id"])
                    self.assertEqual(before["State"]["StartedAt"], after["State"]["StartedAt"])
                    self.assertEqual(
                        process_before,
                        plantuml.command(
                            [*server.docker, "top", server.name, "-eo", "pid,args"]
                        ).stdout,
                    )
                    self.assertIn("-Xmx512m", " ".join(after["Config"]["Env"]))
                    self.assertFalse(after["Mounts"][0]["RW"])
                    self.assertEqual(
                        after["NetworkSettings"]["Ports"]["8080/tcp"][0]["HostIp"], "127.0.0.1"
                    )
                    self.assertEqual(run("status").returncode, 0)
                    with patch.dict(os.environ, {"JAVA_TOOL_OPTIONS": "-Xmx256m"}):
                        changed = run("render", "-f", "svg", "nested/named.puml")
                        self.assertNotEqual(changed.returncode, 0)
                        self.assertIn(b"configuration changed", changed.stderr)
                    with patch.dict(
                        os.environ, {"PLANTUML_DOCKER_CONTEXT": "plantuml-test-nonexistent-context"}
                    ):
                        unavailable = run("status")
                        self.assertNotEqual(unavailable.returncode, 0)
                        self.assertIn(b"Selected Docker engine is unavailable", unavailable.stderr)
                        self.assertNotIn(b"Using Docker context: colima", unavailable.stderr)

                    conflict_root = root / "port-conflict"
                    conflict_root.mkdir()
                    with patch.dict(
                        os.environ,
                        {
                            "PLANTUML_ROOT": str(conflict_root),
                            "PLANTUML_PORT": server.endpoint(after).rsplit(":", 1)[1],
                        },
                    ):
                        conflicting = plantuml.Server()
                        try:
                            with self.assertRaisesRegex(plantuml.ClientError, "port conflicts"):
                                conflicting.start()
                        finally:
                            conflicting.stop()

                    bad = run(
                        "render", "-f", "svg", "--pipe", stdin=b"@startuml\nthis is ???\n@enduml\n"
                    )
                    self.assertNotEqual(bad.returncode, 0)
                    self.assertEqual(bad.stdout, b"")
                    self.assertIn(b"PlantUML line", bad.stderr)
                    previous = (nested / "sample.png").read_bytes()
                    (nested / "sample.puml").write_text("@startuml\n!include missing.iuml\n@enduml")
                    failed = run("render", "nested/sample.puml")
                    self.assertNotEqual(failed.returncode, 0)
                    self.assertEqual((nested / "sample.png").read_bytes(), previous)
                    self.assertNotEqual(
                        run("render", "-f", "pdf", "nested/named.puml").returncode, 0
                    )
                    self.assertEqual(run("stop").returncode, 0)
                    self.assertIsNone(server.inspect())
                    self.assertNotEqual(run("status").returncode, 0)
                finally:
                    server.stop()


if __name__ == "__main__":
    unittest.main()
