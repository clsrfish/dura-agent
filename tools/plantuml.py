#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["click>=8.1,<9"]
# ///
"""Local client for PlantUML's built-in PicoWebServer."""

import glob
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import click

OWNER = "io.dura.plantuml"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ClientError(click.ClickException):
    pass


def command(args, check=True):
    result = subprocess.run(args, capture_output=True, text=True)
    if check and result.returncode:
        raise ClientError(
            result.stderr.strip() or result.stdout.strip() or f"Command failed: {args[0]}"
        )
    return result


def docker_command(context=None):
    docker = ["docker"]
    explicit = context or os.environ.get("PLANTUML_DOCKER_CONTEXT")
    if explicit:
        docker += ["--context", explicit]
    result = command([*docker, "info"], check=False)
    if result.returncode:
        if not explicit and not any(
            os.environ.get(key)
            for key in ("PLANTUML_DOCKER_CONTEXT", "DOCKER_CONTEXT", "DOCKER_HOST")
        ):
            fallback = ["docker", "--context", "colima"]
            if command([*fallback, "info"], check=False).returncode == 0:
                print("Using Docker context: colima", file=sys.stderr)
                return fallback
        raise ClientError("Selected Docker engine is unavailable:\n" + result.stderr.strip())
    return docker


def request(url, payload=None, timeout=30):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with HTTP.open(req, timeout=timeout) as response:
            return response.headers, response.read()
    except urllib.error.HTTPError as error:
        detail = error.read(2048).decode("utf-8", errors="replace")
        raise ClientError(f"HTTP {error.code} from {url}: {detail}") from error
    except (
        urllib.error.URLError,
        TimeoutError,
        ConnectionError,
        http.client.HTTPException,
    ) as error:
        raise ClientError(f"HTTP request to {url} failed: {error}") from error


class Server:
    def __init__(self, root=None, image=None, port=None, context=None, java_options=None):
        self.root = Path(root or os.environ.get("PLANTUML_ROOT", os.getcwd())).resolve(strict=True)
        if not self.root.is_dir() or self.root == Path(self.root.anchor):
            raise ClientError("PLANTUML_ROOT must be a directory, not the filesystem root.")
        self.image = image or os.environ.get("PLANTUML_IMAGE", "plantuml-graphviz:1.2026.9")
        self.port = str(port) if port is not None else os.environ.get("PLANTUML_PORT", "")
        if self.port and (not self.port.isdecimal() or not 1 <= int(self.port) <= 65535):
            raise ClientError("PLANTUML_PORT must be an integer between 1 and 65535.")
        self.jvm = (
            java_options if java_options is not None else os.environ.get("JAVA_TOOL_OPTIONS", "")
        )
        self.name = "plantuml-" + hashlib.sha256(os.fsencode(self.root)).hexdigest()[:16]
        self.config = json.dumps([str(self.root), self.image, self.port, self.jvm])
        self.docker = docker_command(context)

    def inspect(self):
        result = command([*self.docker, "container", "inspect", self.name], check=False)
        if result.returncode:
            if "No such container" in result.stderr or "No such object" in result.stderr:
                return None
            raise ClientError(result.stderr.strip())
        data = json.loads(result.stdout)[0]
        labels = data["Config"].get("Labels") or {}
        if labels.get(OWNER) != str(self.root):
            raise ClientError(f"Container name {self.name} belongs to another application.")
        return data

    def build(self, options):
        dockerfile = Path(__file__).with_name("Dockerfile.plantuml")
        with dockerfile.open("rb") as source:
            result = subprocess.run(
                [*self.docker, "build", *options, "--tag", self.image, "-"],
                stdin=source,
                stdout=sys.stderr,
            )
        if result.returncode:
            raise ClientError("Image build failed.")

    def ensure_image(self):
        if command([*self.docker, "image", "inspect", self.image], check=False).returncode:
            print(f"Building missing image: {self.image}", file=sys.stderr)
            self.build([])

    @staticmethod
    def endpoint(data):
        bindings = data["NetworkSettings"]["Ports"].get("8080/tcp")
        if not bindings or len(bindings) != 1 or bindings[0]["HostIp"] != "127.0.0.1":
            raise ClientError("Server has no exclusive 127.0.0.1 port binding.")
        return "http://127.0.0.1:" + bindings[0]["HostPort"]

    @staticmethod
    def ready(url):
        _, body = request(url + "/serverinfo", timeout=1)
        try:
            info = json.loads(body)
        except (ValueError, UnicodeError) as error:
            raise ClientError("Readiness endpoint returned invalid JSON.") from error
        if not isinstance(info, dict) or info.get("PicoWebServer") is not True:
            raise ClientError("Readiness endpoint is not a PlantUML PicoWebServer.")

    def start(self):
        data = self.inspect()
        if data is None:
            self.ensure_image()
            print(f"Starting {self.name} (workspace: {self.root})", file=sys.stderr)
            options = [
                "create",
                "--name",
                self.name,
                "--init",
                "--restart",
                "unless-stopped",
                "--label",
                f"{OWNER}={self.root}",
                "--label",
                f"{OWNER}.config={self.config}",
                "--publish",
                f"127.0.0.1:{self.port}:8080",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "--mount",
                f"type=bind,src={self.root},dst=/work,readonly",
                "--env",
                "PLANTUML_SECURITY_PROFILE=ALLOWLIST",
                "--env",
                f"JAVA_TOOL_OPTIONS={self.jvm} -Dplantuml.allowlist.path=/work",
                self.image,
                "--http-server:8080",
            ]
            created = command(self.docker + options, check=False)
            data = self.inspect()
            if data is None:
                raise ClientError("Cannot create server:\n" + created.stderr.strip())
        if data["Config"]["Labels"].get(f"{OWNER}.config") != self.config:
            raise ClientError("Server configuration changed; run stop, then retry.")
        if not data["State"]["Running"]:
            result = command([*self.docker, "start", self.name], check=False)
            if result.returncode:
                raise ClientError(
                    "Cannot start server (check port conflicts); run stop before retrying:\n"
                    + result.stderr.strip()
                )
        deadline = time.monotonic() + 30
        last_error = "Container did not start."
        while time.monotonic() < deadline:
            data = self.inspect()
            if data is None or not data["State"]["Running"]:
                break
            try:
                url = self.endpoint(data)
                self.ready(url)
                return url
            except ClientError as error:
                last_error = str(error)
                time.sleep(0.25)
        logs = command([*self.docker, "logs", "--tail", "20", self.name], check=False)
        raise ClientError(f"Server failed readiness: {last_error}\n{logs.stdout}{logs.stderr}")

    def stop(self):
        if self.inspect() is None:
            print(f"{self.name}: not created", file=sys.stderr)
        else:
            command([*self.docker, "container", "rm", "--force", self.name])
            print(f"{self.name}: removed", file=sys.stderr)

    def status(self):
        data = self.inspect()
        if data is None:
            raise ClientError(f"{self.name}: not created")
        if not data["State"]["Running"]:
            raise ClientError(f"{self.name}: {data['State']['Status']}")
        url = self.endpoint(data)
        self.ready(url)
        print(
            f"{self.name}: ready\nURL: {url}\nWorkspace: {self.root}\n"
            f"Container: {data['Id']}\nStarted: {data['State']['StartedAt']}"
        )
        print(command([*self.docker, "top", self.name, "-eo", "pid,args"]).stdout, end="")

    def cli(self, args):
        self.ensure_image()
        options = [
            "run",
            "--rm",
            "--init",
            "--interactive",
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--volume",
            f"{Path.cwd()}:/work",
        ]
        if self.jvm:
            options += ["--env", f"JAVA_TOOL_OPTIONS={self.jvm}"]
        result = subprocess.run(self.docker + options + [self.image, *args])
        return result.returncode


def validate_source(source):
    starts = re.findall(r"(?m)^\s*@start\w+([^\r\n]*)", source.lstrip("\ufeff"))
    if len(starts) > 1:
        raise ClientError("HTTP supports one diagram per input; use cli for multiple diagrams.")
    name = starts[0].strip() if starts else ""
    if name and (not re.fullmatch(r"[\w.-]+", name) or name in (".", "..")):
        raise ClientError("HTTP output names must be simple basenames; use cli for other names.")
    if re.search(r"(?mi)^\s*(newpage\b|page\s+\d+\s*x\s*\d+)", source):
        raise ClientError("HTTP supports one page per input; use cli for page splitting.")
    return re.sub(r"\.\w{3}$", "", name) if name else None


def container_directory(directory, root):
    try:
        relative = directory.resolve().relative_to(root)
    except ValueError as error:
        raise ClientError(f"Input directory {directory} is outside workspace {root}.") from error
    return str(Path("/work") / relative)


def render(url, source, fmt, directory):
    validate_source(source)
    headers, body = request(
        url + "/render",
        {
            "source": source.lstrip("\ufeff\r\n"),
            "options": [f"-t{fmt}", "-filedir", directory],
        },
    )
    error = headers.get("X-PlantUML-Diagram-Error")
    if error or headers.get("X-PlantUML-Diagram-Description") == "(Error)":
        line = headers.get("X-PlantUML-Diagram-Error-Line", "?")
        raise ClientError(f"PlantUML line {line}: {error or 'Rendering failed'}")
    expected = "image/png" if fmt == "png" else "image/svg+xml"
    if headers.get_content_type() != expected or not body:
        raise ClientError(f"Invalid render response: expected nonempty {expected}.")
    if (fmt == "png" and not body.startswith(b"\x89PNG\r\n\x1a\n")) or (
        fmt == "svg" and b"<svg" not in body[:1024]
    ):
        raise ClientError("Render response does not contain a valid image signature.")
    return body


def jobs(patterns, fmt, output, root):
    result, seen, targets = [], set(), set()
    for pattern in patterns:
        matches = sorted(glob.glob(pattern, recursive=True))
        if not matches:
            raise ClientError(f"No input files match: {pattern}")
        for match in matches:
            path = Path(match).resolve(strict=True)
            if path in seen:
                continue
            if not path.is_file():
                raise ClientError(f"Input is not a file: {path}")
            directory = container_directory(path.parent, root)
            source = path.read_text(encoding="utf-8-sig")
            name = validate_source(source) or path.name
            target_dir = path.parent if output is None else path.parent / output
            if (target_dir / name).is_dir():
                raise ClientError("Named output directories require cli.")
            filename = re.sub(r"\.\w+$", "." + fmt, name)
            if filename == name:
                filename += "." + fmt
            target = (target_dir / filename).resolve()
            if target in targets:
                raise ClientError(f"Multiple inputs would overwrite {target}.")
            result.append((path, source, directory, target))
            seen.add(path)
            targets.add(target)
    if seen & targets:
        raise ClientError("Output would overwrite an input file.")
    return result


def write_image(target, body):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(body)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--root",
    type=click.Path(exists=True, file_okay=False, resolve_path=True, path_type=Path),
    default=Path.cwd,
    show_default="current directory",
    envvar="PLANTUML_ROOT",
    show_envvar=True,
    help="Workspace mounted read-only; use the same root from subdirectories.",
)
@click.option(
    "--image",
    default="plantuml-graphviz:1.2026.9",
    show_default=True,
    envvar="PLANTUML_IMAGE",
    show_envvar=True,
    help="Local Docker image.",
)
@click.option(
    "--port",
    type=click.IntRange(1, 65535),
    envvar="PLANTUML_PORT",
    show_envvar=True,
    help="Fixed localhost port; otherwise Docker assigns one.",
)
@click.option(
    "--context",
    envvar="PLANTUML_DOCKER_CONTEXT",
    show_envvar=True,
    help="Docker context; respects Docker's environment, then falls back to running Colima.",
)
@click.option(
    "--java-options",
    envvar="JAVA_TOOL_OPTIONS",
    show_envvar=True,
    help="JVM options applied at server startup.",
)
@click.pass_context
def main(ctx, **options):
    """Render diagrams using a persistent local PlantUML server.

    Requires uv and Docker. uv installs the script's Click dependency in an isolated
    environment. Global options go BEFORE the subcommand.

    Only the workspace is mounted, read-only at /work. The server listens on
    127.0.0.1, stays running after commands exit and restarts with Docker.
    Stop before changing image, port or JVM options, or after rebuilding.
    Missing images are built automatically; build/start logs go to stderr.
    No global Docker settings are changed.

    \b
    Examples:
      tools/plantuml.py render -f svg -o output '*.puml'
      tools/plantuml.py render -f svg --pipe < in.puml > out.svg
      tools/plantuml.py --root /path/to/project status

    Completion: set PLANTUML_COMPLETE to bash_source, zsh_source or fish_source
    when running this script to generate shell completion setup.
    """
    ctx.obj = options


@main.command()
@click.pass_obj
def start(options):
    """Start the server and wait up to 30 seconds for HTTP readiness."""
    click.echo(f"Ready: {Server(**options).start()}", err=True)


@main.command()
@click.pass_obj
def stop(options):
    """Stop and remove this workspace's server."""
    Server(**options).stop()


@main.command()
@click.pass_obj
def status(options):
    """Check readiness and show the URL, container and JVM PID."""
    Server(**options).status()


@main.command("render")
@click.argument("files", nargs=-1, type=click.Path(dir_okay=False))
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(["png", "svg"]),
    default="png",
    show_default=True,
    help="Output image format.",
)
@click.option(
    "-o",
    "--output-dir",
    "output",
    type=click.Path(file_okay=False, path_type=Path),
    help="Relative to each input file's directory, or an absolute host path.",
)
@click.option("--pipe", is_flag=True, help="Read UTF-8 stdin and write only image bytes to stdout.")
@click.pass_obj
def render_command(options, files, fmt, output, pipe):
    """Render FILES or quoted glob patterns, automatically starting/reusing the server.

    Input and included files must stay inside the workspace. Relative !include
    paths resolve against each input file's directory, or the current directory
    for --pipe. URL includes are disabled.

    One diagram/page per input, including expansions from includes/macros.
    Simple @startuml output basenames are honored; use cli for multiple diagrams,
    page splitting, output names containing paths/spaces or other advanced options.
    Explicit multi-block/newpage inputs are rejected.

    Files are written by your user only after a successful response.
    """
    if pipe and (files or output is not None):
        raise click.UsageError("--pipe cannot be combined with files or --output-dir.")
    if not pipe and not files:
        raise click.UsageError("Provide input files or use --pipe.")
    server = Server(**options)
    if pipe:
        directory = container_directory(Path.cwd(), server.root)
        source = sys.stdin.buffer.read().decode("utf-8")
        validate_source(source)
        sys.stdout.buffer.write(render(server.start(), source, fmt, directory))
    else:
        inputs = jobs(files, fmt, output, server.root)
        url = server.start()
        for path, source, directory, target in inputs:
            try:
                write_image(target, render(url, source, fmt, directory))
            except ClientError as error:
                raise ClientError(f"{path}: {error}") from error


@main.command(context_settings={"ignore_unknown_options": True})
@click.argument("docker_options", nargs=-1, type=click.UNPROCESSED)
@click.pass_obj
def build(options, docker_options):
    """Build/refresh the image, forwarding DOCKER_OPTIONS to docker build.

    Example: build --build-arg HTTPS_PROXY=http://host.docker.internal:7897
    """
    Server(**options).build(docker_options)


@main.command("cli", context_settings={"ignore_unknown_options": True})
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
@click.pass_context
def cli_command(ctx, arguments):
    """Run the full one-shot PlantUML CLI in a fresh JVM.

    Use -- to separate native arguments: cli -- -checkonly 'docs/specs/**/*.puml'
    The current directory is mounted writable at /work, without networking.
    """
    ctx.exit(Server(**ctx.obj).cli(arguments))


@main.command()
@click.pass_context
def version(ctx):
    """Show PlantUML/Java versions using the one-shot CLI."""
    ctx.invoke(cli_command, arguments=("-version",))


@main.command()
@click.pass_context
def testdot(ctx):
    """Check Graphviz using the one-shot CLI."""
    ctx.invoke(cli_command, arguments=("-testdot",))


if __name__ == "__main__":
    try:
        main(complete_var="PLANTUML_COMPLETE")
    except (OSError, UnicodeError) as error:
        click.ClickException(str(error)).show()
        sys.exit(1)
