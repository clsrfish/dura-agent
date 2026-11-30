from duraagent.harness.extensions.api import ToolContext, typed_value

FULLWIDTH_SAMPLE = "\uff53\uff41\uff4d\uff50\uff4c\uff45"


def write_skill(root, name="sample", *, header="", body="Original instructions.\n"):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Use for the sample task.\n{header}---\n{body}",
        encoding="utf-8",
    )
    return directory


async def invoke(extension, tool_name, **arguments):
    tool = next(tool for tool in extension.tools if tool.definition.name == tool_name)
    return await tool.handler(
        typed_value(tool.arguments_type, arguments), ToolContext(session_id="s", call_id="c")
    )
