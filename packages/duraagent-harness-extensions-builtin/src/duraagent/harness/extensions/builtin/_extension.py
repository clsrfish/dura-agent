from duraagent.harness.extensions.api import CallContributions, Extension

from .hooks.tool_approval import ToolApproval
from .tools.inquire import inquire


def builtin(*, require_approval: tuple[str, ...] = ()) -> Extension:
    """Expose external inquiry and require approval for the selected tool names."""
    if isinstance(require_approval, str) or any(
        not isinstance(name, str) or not name.strip() for name in require_approval
    ):
        raise ValueError("Approval selection requires nonblank tool names")
    require_approval = tuple(require_approval)
    if "inquire" in require_approval:
        raise ValueError("Inquiry cannot require its own approval")
    return Extension(
        id="builtin",
        version="1",
        config={"require_approval": list(require_approval)},
        tools=(inquire(),),
        tool_call=CallContributions(interceptors=(ToolApproval(require_approval),)),
    )
