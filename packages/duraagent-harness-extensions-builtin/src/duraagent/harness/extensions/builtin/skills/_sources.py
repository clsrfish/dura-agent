"""Bounded, descriptor-relative local reads and deterministic source identities."""

import hashlib
import json
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from ._document import parse_document

MAX_ROOTS = 16
MAX_SKILLS = 128
MAX_ENTRIES = 4096
MAX_DEPTH = 8
MAX_FILE_BYTES = 1024 * 1024
MAX_TOTAL_BYTES = 16 * 1024 * 1024


class SkillSourceError(ValueError):
    """An explicitly configured local source is unavailable, invalid or changed."""


def text_content(data: bytes) -> str:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("Unsupported skill resource: only UTF-8 text can be read") from error
    if any(
        (ord(character) < 32 and character not in "\t\r\n") or character == "\x7f"
        for character in text
    ):
        raise ValueError("Unsupported skill resource: binary/control-character content")
    return text


def resource_path(value: str) -> tuple[str, ...]:
    parts = tuple(value.split("/"))
    if (
        not value
        or "\\" in value
        or "\0" in value
        or any(part in ("", ".", "..") for part in parts)
        or len(parts) > MAX_DEPTH
    ):
        raise ValueError("Resource path must be a bounded relative path inside the skill")
    return parts


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid, info.st_nlink)


def _version(info: os.stat_result) -> tuple[int, ...]:
    return (*_identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _open(name: str, *, parent: int | None = None, directory: bool = False) -> Iterator[int]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if directory:
        flags |= os.O_DIRECTORY
    descriptor = os.open(name, flags, dir_fd=parent)
    try:
        info = os.fstat(descriptor)
        if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
            raise SkillSourceError("Skill sources must be regular files and directories")
        yield descriptor
    finally:
        os.close(descriptor)


@contextmanager
def _root(path: str) -> Iterator[int]:
    # Anchor every component, not just the leaf: replaced ancestors cannot redirect reads.
    with _open("/", directory=True) as anchor:
        descriptor = os.dup(anchor)
        try:
            for component in Path(path).parts[1:]:
                with _open(component, parent=descriptor, directory=True) as child:
                    following = os.dup(child)
                os.close(descriptor)
                descriptor = following
            yield descriptor
        finally:
            os.close(descriptor)


def _unchanged(descriptor: int, before: os.stat_result) -> None:
    if _version(os.fstat(descriptor)) != _version(before):
        raise SkillSourceError("Skill source changed while it was being read")


def _attached(parent: int, name: str, before: os.stat_result) -> None:
    if _version(os.stat(name, dir_fd=parent, follow_symlinks=False)) != _version(before):
        raise SkillSourceError("Skill source was replaced while it was being read")


@dataclass(frozen=True)
class Entry:
    path: str
    kind: str
    identity: tuple[int, ...]
    size: int = 0
    digest: str = ""
    text: bool = False


@dataclass(frozen=True)
class Skill:
    root: str
    root_identity: tuple[int, ...]
    directory: str
    identity: tuple[int, ...]
    name: str
    description: str
    entries: tuple[Entry, ...]


@dataclass(frozen=True)
class Catalog:
    skills: tuple[Skill, ...]

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class _Budget:
    entries: int = 0
    size: int = 0
    skills: int = 0

    def names(self, descriptor: int) -> list[str]:
        names = []
        with os.scandir(descriptor) as children:
            for child in children:
                self.entries += 1
                if self.entries > MAX_ENTRIES:
                    raise SkillSourceError(f"Skill collections exceed {MAX_ENTRIES} entries")
                resource_path(child.name)
                try:
                    child.name.encode("utf-8")
                except UnicodeEncodeError as error:
                    raise SkillSourceError("Skill paths must be UTF-8") from error
                names.append(child.name)
        return sorted(names)

    def read(self, parent: int, name: str, expected: os.stat_result) -> tuple[Entry, bytes]:
        with _open(name, parent=parent) as descriptor:
            before = os.fstat(descriptor)
            if _version(before) != _version(expected):
                raise SkillSourceError("Skill file was replaced before reading")
            if before.st_size > MAX_FILE_BYTES:
                raise SkillSourceError(f"Skill file exceeds {MAX_FILE_BYTES} bytes")
            if self.size + before.st_size > MAX_TOTAL_BYTES:
                raise SkillSourceError(f"Skill collections exceed {MAX_TOTAL_BYTES} bytes")
            chunks = []
            size = 0
            while data := os.read(descriptor, min(65536, MAX_FILE_BYTES + 1 - size)):
                size += len(data)
                if size > MAX_FILE_BYTES:
                    raise SkillSourceError(f"Skill file exceeds {MAX_FILE_BYTES} bytes")
                chunks.append(data)
            _unchanged(descriptor, before)
            _attached(parent, name, before)
        data = b"".join(chunks)
        self.size += size
        if size != before.st_size or self.size > MAX_TOTAL_BYTES:
            raise SkillSourceError("Skill sources changed or exceeded the total byte limit")
        try:
            text_content(data)
            text = True
        except ValueError:
            text = False
        return Entry(
            name, "file", _identity(before), size, hashlib.sha256(data).hexdigest(), text
        ), data

    def tree(
        self, descriptor: int, *, prefix: str = "", capture: str | None = None
    ) -> tuple[tuple[Entry, ...], bytes | None, bytes | None]:
        before = os.fstat(descriptor)
        entries = []
        document = captured = None
        for name in self.names(descriptor):
            relative = f"{prefix}{name}"
            resource_path(relative)
            info = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                with _open(name, parent=descriptor, directory=True) as child:
                    if _version(os.fstat(child)) != _version(info):
                        raise SkillSourceError("Skill directory was replaced before traversal")
                    nested, _, content = self.tree(child, prefix=f"{relative}/", capture=capture)
                    entries.append(Entry(relative, "directory", _identity(info)))
                    entries.extend(nested)
                    if content is not None:
                        captured = content
                    _attached(descriptor, name, info)
            elif stat.S_ISREG(info.st_mode):
                entry, data = self.read(descriptor, name, info)
                entries.append(
                    Entry(
                        relative, entry.kind, entry.identity, entry.size, entry.digest, entry.text
                    )
                )
                if relative == "SKILL.md":
                    document = data
                if relative == capture:
                    captured = data
            else:
                raise SkillSourceError("Skill sources cannot contain symlinks or nonregular files")
        _unchanged(descriptor, before)
        return tuple(entries), document, captured


def discover(
    roots: list[str],
    selected: list[str] | None,
    *,
    capture: tuple[str, str] | None = None,
) -> tuple[Catalog, bytes | None]:
    budget = _Budget()
    skills = []
    names: set[str] = set()
    captured = None
    try:
        for path in roots:
            with _root(path) as root:
                root_info = os.fstat(root)
                for directory in budget.names(root):
                    budget.skills += 1
                    if budget.skills > MAX_SKILLS:
                        raise SkillSourceError(f"Skill collections exceed {MAX_SKILLS} skills")
                    with _open(directory, parent=root, directory=True) as child:
                        info = os.fstat(child)
                        entries, document, content = budget.tree(
                            child, capture=capture[1] if capture is not None else None
                        )
                        if document is None:
                            raise SkillSourceError("Every skill directory requires SKILL.md")
                        parsed = parse_document(text_content(document), directory)
                        if parsed.name in names:
                            raise SkillSourceError(f"Duplicate canonical skill name: {parsed.name}")
                        names.add(parsed.name)
                        if selected is None or parsed.name in selected:
                            skills.append(
                                Skill(
                                    path,
                                    _identity(root_info),
                                    directory,
                                    _identity(info),
                                    parsed.name,
                                    parsed.description,
                                    entries,
                                )
                            )
                            if capture is not None and parsed.name == capture[0]:
                                captured = content
                        _unchanged(child, info)
                        _attached(root, directory, info)
                _unchanged(root, root_info)
                with _root(path) as current:
                    if _version(os.fstat(current)) != _version(root_info):
                        raise SkillSourceError("Skill collection was replaced during discovery")
        if selected is not None and not set(selected) <= names:
            raise SkillSourceError("Selected skill names are not available in configured roots")
    except OSError as error:
        raise SkillSourceError("Skill source is unavailable or unsafe to open") from error
    except ValueError as error:
        if isinstance(error, SkillSourceError):
            raise
        raise SkillSourceError(str(error)) from error
    return Catalog(tuple(sorted(skills, key=lambda skill: skill.name))), captured
