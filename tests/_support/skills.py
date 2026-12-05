import json

from tests._support.otlp import collector as collector

BODY = "SKILL_PRIVATE_INSTRUCTIONS: inspect references/note.txt before answering.\n"

INVALID_FRONTMATTER_CASES = (
    "surrogate-name",
    "surrogate-description",
    "surrogate-license",
    "surrogate-compatibility",
    "surrogate-allowed-tools",
    "surrogate-metadata-key",
    "surrogate-metadata-value",
    "length-leading",
    "length-trailing",
    "length-block",
)


def invalid_frontmatter(case):
    fields: dict[str, object] = {"name": "sample", "description": "Sample"}
    if case.startswith("length-"):
        if case == "length-block":
            return "---\nname: sample\ndescription: |\n  " + "x" * 1024 + "\n---\n" + BODY
        fields["description"] = " " + "x" * 1024 if case == "length-leading" else "x" * 1024 + " "
    elif case == "surrogate-metadata-key":
        fields["metadata"] = {"\ud800": "valid"}
    elif case == "surrogate-metadata-value":
        fields["metadata"] = {"valid": "\ud800"}
    else:
        fields[case.removeprefix("surrogate-")] = "\ud800"
    return "---\n" + json.dumps(fields) + "\n---\n" + BODY
