FULLWIDTH_SAMPLE = "\uff53\uff41\uff4d\uff50\uff4c\uff45"


def write_skill(root, name="sample", *, header="", body="Original instructions.\n"):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Use for the sample task.\n{header}---\n{body}",
        encoding="utf-8",
    )
    return directory
