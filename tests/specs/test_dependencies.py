import pytest

from duraagent.harness.domain import (
    Answer,
    ModelCallRequest,
    OutcomeUnresolved,
    PrerequisitesRequired,
    Question,
    Session,
    ToolAssignment,
    ToolCallRequest,
    ToolReceipt,
    UserInput,
)
from duraagent.harness.extensions.api import InterceptorBinding, SessionBinding
from duraagent.harness.runtime import AssignmentTerms


def question(parent, *, name="permission"):
    return Question(
        session_id=parent.session_id,
        call_id=parent.call_id,
        origin_id="policy",
        origin_version="1",
        hook="model_call",
        phase="before",
        name=name,
        value={"prompt": "Continue?"},
        answer_kind="answered",
        answer_version=1,
        correlation_id=parent.correlation_id,
    )


def waiting(parent, dependencies, *, origin_id=None):
    return PrerequisitesRequired(
        session_id=parent.session_id,
        call_id=parent.call_id,
        origin_id=origin_id,
        dependencies=dependencies,
    )


@pytest.mark.spec("DEP-001")
@pytest.mark.parametrize("dependencies", [("",), (" \t",), ("x", "x"), ("input",), "other"])
def test_prerequisite_ids_cannot_be_empty_duplicate_or_self_referential(dependencies):
    """Given a new fact, when its dependency list is malformed, then construction fails."""
    with pytest.raises(ValueError):
        UserInput(session_id="session", fact_id="input", content="work", dependencies=dependencies)


@pytest.mark.spec("DEP-001")
@pytest.mark.terms("Dependency")
@pytest.mark.diagram("domain:prerequisites")
@pytest.mark.parametrize("prerequisite", ["unknown", "foreign", "unfinished"])
def test_ordinary_facts_require_already_completed_same_session_prerequisites(
    make_session, prerequisite
):
    """Given an ordinary fact, when its prerequisite is unavailable, then no fact commits."""
    root = ModelCallRequest(session_id="session")
    session = make_session(root)
    foreign = make_session(session_id="other").history[0]
    dependency = {"unknown": "missing", "foreign": foreign.fact_id, "unfinished": root.fact_id}[
        prerequisite
    ]
    with pytest.raises(ValueError):
        session.accept(UserInput(session_id="session", content="work", dependencies=(dependency,)))
    valid = UserInput(
        session_id="session", content="work", dependencies=(session.history[0].fact_id,)
    )
    assert session.accept(valid).history[-1] == valid


@pytest.mark.spec("DEP-002", "CAL-002")
@pytest.mark.terms("Child Call")
@pytest.mark.diagram("domain:children")
def test_child_assignment_preserves_input_and_uses_parent_and_creator_scoped_keys(
    policy_session, finish_model, altered
):
    """Given a parent, when child work is assigned, then input is retained and keys stay scoped."""
    session, parent = policy_session
    proposal = ModelCallRequest(session_id="session", prompt="Prepare")
    child = session.calls[parent.call_id].request_child(proposal, key="prepare", origin_id="policy")
    assert child.fact_id == proposal.fact_id and child.call_id == proposal.call_id
    assert child.prompt == proposal.prompt
    assert child.parent_request_id == parent.fact_id
    assert child.correlation_id == parent.correlation_id
    assert proposal.parent_request_id is None
    session = session.accept(child, waiting(parent, (child.fact_id,)))
    session = session.accept(finish_model(child))
    duplicate = ModelCallRequest(
        session_id="session",
        parent_request_id=parent.fact_id,
        child_key="prepare",
        origin_id="policy",
        prompt="Again",
    )
    with pytest.raises(ValueError):
        session.accept(duplicate)
    other_creator = altered(duplicate, {"origin_id": None})
    assert session.accept(other_creator).calls[other_creator.call_id].parent.request == parent


@pytest.mark.spec("DEP-002")
@pytest.mark.parametrize(
    "fields",
    [
        {"parent_request_id": "parent"},
        {"child_key": "site"},
        {"origin_id": "policy"},
        {"parent_request_id": "child", "child_key": "site"},
        {"parent_request_id": "parent", "child_key": " "},
    ],
)
def test_child_origin_requires_a_valid_parent_and_call_site(fields):
    """Given proposed child work, when ownership is incomplete, then it cannot be requested."""
    with pytest.raises(ValueError):
        ModelCallRequest(session_id="session", fact_id="child", **fields)


@pytest.mark.spec("DEP-002")
@pytest.mark.parametrize("fault", ["foreign-session", "unknown-parent", "wrong-hook", "after-only"])
def test_child_requires_a_same_session_runnable_parent_and_bound_creator(make_session, fault):
    """Given an interceptor child, when its owner or creator is invalid, then reject it."""
    parent = ModelCallRequest(session_id="session")
    binding = SessionBinding(
        interceptors=(
            InterceptorBinding(
                hook="tool_call" if fault == "wrong-hook" else "model_call",
                id="policy",
                version="1",
                phases=("after",) if fault == "after-only" else ("before",),
            ),
        )
    )
    session = make_session(parent, binding=binding)
    child = ModelCallRequest(
        session_id="other" if fault == "foreign-session" else "session",
        parent_request_id="missing" if fault == "unknown-parent" else parent.fact_id,
        child_key="check",
        origin_id="policy",
    )
    with pytest.raises(ValueError):
        session.accept(child)
    assert session.calls[parent.call_id].children == ()


@pytest.mark.spec("DEP-003", "SES-004")
@pytest.mark.terms("Dependency", "Waiting for prerequisites", "Final result")
@pytest.mark.diagram(
    "domain:prerequisites",
    "call-lifecycle:wait",
    "call-lifecycle:model-success",
    "call-progress:prerequisites",
    "session-progress:suspend",
)
@pytest.mark.parametrize("reply_first", [False, True])
@pytest.mark.parametrize("child_outcome", ["succeeded", "failed"])
def test_all_prerequisites_must_finish_and_child_failure_does_not_decide_parent_outcome(
    policy_session, finish_model, reply_first, child_outcome
):
    """Given mixed prerequisites, when both finish in either order, then the parent resumes."""
    session, parent = policy_session
    inquiry = question(parent)
    child = ModelCallRequest(
        session_id="session", parent_request_id=parent.fact_id, child_key="check", prompt="Check"
    )
    session = session.accept(
        inquiry, child, waiting(parent, (inquiry.fact_id, child.fact_id), origin_id="policy")
    )
    reply = inquiry.answer("answered", {"approved": False})
    completion = finish_model(child, outcome=child_outcome)
    events = (reply, completion) if reply_first else (completion, reply)
    for index, event in enumerate(events):
        with pytest.raises(ValueError):
            session.accept(finish_model(parent))
        session = session.accept(event)
        session = Session.replay(session.history)
        if index == 0:
            assert session.calls[parent.call_id].dependency_wait is not None
    assert session.active_call.request == parent
    assert session.calls[parent.call_id].result is None
    assert session.calls[child.call_id].outcome == child_outcome
    assert session.calls[parent.call_id].dependencies == ()
    session = session.accept(finish_model(parent, content="Parent decides independently"))
    assert session.calls[parent.call_id].outcome == "succeeded"


@pytest.mark.spec("DEP-004")
@pytest.mark.parametrize("dependency", ["parent", "future"])
def test_child_cannot_depend_on_parent_or_future_sibling(policy_session, dependency):
    """Given a parent, when a child introduces a backward cycle or future edge, then reject."""
    session, parent = policy_session
    child = ModelCallRequest(
        session_id="session",
        parent_request_id=parent.fact_id,
        child_key="prepare",
        dependencies=(parent.fact_id if dependency == "parent" else "future",),
    )
    with pytest.raises(ValueError):
        session.accept(child)
    assert len(session.calls) == 1


@pytest.mark.spec("DEP-004")
@pytest.mark.diagram("domain:prerequisites", "call-lifecycle:dependent-request")
def test_earlier_sibling_dependency_runs_before_its_dependent_child(policy_session, finish_model):
    """Given siblings with an explicit edge, when the parent waits, then prerequisite runs first."""
    session, parent = policy_session
    first = ModelCallRequest(
        session_id="session", parent_request_id=parent.fact_id, child_key="first"
    )
    second = ModelCallRequest(
        session_id="session",
        parent_request_id=parent.fact_id,
        child_key="second",
        dependencies=(first.fact_id,),
    )
    session = session.accept(first, second, waiting(parent, (second.fact_id,)))
    assert session.active_call.request == first
    session = session.accept(finish_model(first))
    assert session.active_call.request == second
    session = session.accept(finish_model(second))
    assert session.active_call.request == parent


@pytest.mark.spec("DEP-004")
def test_recursive_interceptor_call_site_is_rejected(policy_session):
    """Given a policy-created child, when the same hook and site recurse, then reject the cycle."""
    session, parent = policy_session
    child = ModelCallRequest(
        session_id="session",
        parent_request_id=parent.fact_id,
        child_key="check",
        origin_id="policy",
    )
    session = session.accept(child, waiting(parent, (child.fact_id,)))
    grandchild = ModelCallRequest(
        session_id="session", parent_request_id=child.fact_id, child_key="check", origin_id="policy"
    )
    with pytest.raises(ValueError):
        session.accept(grandchild)
    assert session.calls[child.call_id].children == ()


@pytest.mark.spec("DEP-004", "DEP-005")
@pytest.mark.terms("Question", "Answer")
@pytest.mark.diagram(
    "domain:questions",
    "question-lifecycle:invalid",
    "question-lifecycle:answer",
    "question-lifecycle:final",
)
@pytest.mark.parametrize(
    "field",
    [
        "session_id",
        "call_id",
        "origin_id",
        "origin_version",
        "hook",
        "name",
        "data_version",
        "question_id",
        "causation_id",
        "correlation_id",
    ],
)
def test_extension_reply_cannot_answer_a_different_request(policy_session, field, altered):
    """Given a pending extension request, when reply identity differs, then waiting is preserved."""
    session, parent = policy_session
    inquiry = question(parent)
    session = session.accept(inquiry, waiting(parent, (inquiry.fact_id,), origin_id="policy"))
    reply = inquiry.answer("answered", True)
    assert isinstance(inquiry, Question) and isinstance(reply, Answer)
    assert not isinstance(reply, Question)
    value = 2 if field == "data_version" else "tool_call" if field == "hook" else "other"
    with pytest.raises(ValueError):
        session.accept(altered(reply, {field: value}))
    assert session.required_questions == (inquiry,)
    answered = session.accept(reply)
    assert answered.calls[parent.call_id].dependency_wait is None
    with pytest.raises(ValueError):
        answered.accept(inquiry.answer("answered", True))


@pytest.mark.spec("DEP-006")
@pytest.mark.diagram("call-lifecycle:abandonment")
@pytest.mark.parametrize("dependent", [False, True])
def test_abandoned_child_failure_must_be_caused_by_its_failed_parent(
    policy_session, finish_model, dependent, altered
):
    """Given queued work, when its parent fails, then only a linked failure can close it."""
    session, parent = policy_session
    first = ModelCallRequest(
        session_id="session", parent_request_id=parent.fact_id, child_key="first"
    )
    child = ModelCallRequest(
        session_id="session",
        parent_request_id=parent.fact_id,
        child_key="unused",
        dependencies=(first.fact_id,) if dependent else (),
    )
    session = session.accept(first, child) if dependent else session.accept(child)
    assert bool(session.calls[child.call_id].dependency_wait) == dependent
    parent_failure = finish_model(parent, outcome="failed", content="Policy denied")
    child_failure = finish_model(
        child, outcome="failed", content="Parent failed", causation_id=parent_failure.fact_id
    )
    with pytest.raises(ValueError):
        session.accept(child_failure)
    with pytest.raises(ValueError):
        session.accept(parent_failure, finish_model(child))
    with pytest.raises(ValueError):
        session.accept(parent_failure, altered(child_failure, {"causation_id": "wrong"}))
    results = (parent_failure, child_failure)
    if dependent:
        results += (finish_model(first, outcome="failed", causation_id=parent_failure.fact_id),)
    completed = session.accept(*results)
    assert all(call.outcome == "failed" for call in completed.calls.values())
    assert completed.active_call is None


@pytest.mark.spec("DEP-003", "SES-004")
@pytest.mark.diagram(
    "domain:children", "call-progress:final", "session-progress:select", "session-progress:return"
)
def test_nested_completion_returns_to_the_immediate_parent(policy_session, finish_model):
    """Given three levels of Calls, when the leaf finishes, then each parent resumes separately."""
    session, root = policy_session
    child = ModelCallRequest(
        session_id="session", parent_request_id=root.fact_id, child_key="child"
    )
    leaf = ModelCallRequest(session_id="session", parent_request_id=child.fact_id, child_key="leaf")
    session = session.accept(child, waiting(root, (child.fact_id,)))
    session = session.accept(leaf, waiting(child, (leaf.fact_id,)))
    assert session.active_call.request == leaf
    session = Session.replay(session.accept(finish_model(leaf)).history)
    assert session.active_call.request == child
    assert session.calls[root.call_id].dependency_wait is not None
    assert session.calls[child.call_id].result is None
    session = Session.replay(session.accept(finish_model(child)).history)
    assert session.active_call.request == root
    assert session.calls[root.call_id].result is None


@pytest.mark.spec("DEP-002")
@pytest.mark.parametrize("parent_state", ["finished", "blocked", "waiting"])
def test_child_cannot_be_added_to_a_nonrunnable_parent(policy_session, finish_model, parent_state):
    """Given an unavailable parent, when more child work is proposed, then no child is added."""
    session, parent = policy_session
    if parent_state == "finished":
        session = session.accept(finish_model(parent))
    elif parent_state == "blocked":
        session = session.accept(
            OutcomeUnresolved(
                session_id="session",
                call_id=parent.call_id,
                reason="Confirm",
            )
        )
    else:
        inquiry = question(parent)
        session = session.accept(inquiry, waiting(parent, (inquiry.fact_id,), origin_id="policy"))
    child = ModelCallRequest(
        session_id="session", parent_request_id=parent.fact_id, child_key="late"
    )
    with pytest.raises(ValueError):
        session.accept(child)
    assert session.calls[parent.call_id].children == ()


@pytest.mark.spec("DEP-004")
@pytest.mark.parametrize("fault", ["source", "version"])
def test_parent_wait_cannot_capture_another_extension_request(policy_session, fault, altered):
    """Given an extension-owned request, when a different creator waits on it, then reject."""
    session, parent = policy_session
    inquiry = altered(
        question(parent), {"origin_id": "other"} if fault == "source" else {"origin_version": "2"}
    )
    session = session.accept(inquiry)
    with pytest.raises(ValueError):
        session.accept(waiting(parent, (inquiry.fact_id,), origin_id="policy"))
    assert session.calls[parent.call_id].dependency_wait is None


@pytest.mark.spec("DEP-005", "POL-001", "CAL-001")
@pytest.mark.terms("Question", "Answer")
@pytest.mark.diagram(
    "question-lifecycle:ask", "question-lifecycle:close", "question-lifecycle:final"
)
@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_optional_question_does_not_block_its_call_and_closes_with_that_call(
    policy_session, finish_model, outcome
):
    """Given an optional Question, when its Call finishes, then no Answer can arrive afterward."""
    session, parent = policy_session
    inquiry = question(parent)
    session = session.accept(inquiry)
    assert inquiry in session.open_questions
    assert session.calls[parent.call_id].dependency_wait is None
    assert session.active_call.request == parent
    with pytest.raises(ValueError):
        session.accept(inquiry.answer("answered", True))
    finished = session.accept(finish_model(parent, outcome=outcome))
    assert inquiry not in finished.open_questions
    assert finished.calls[parent.call_id].outcome == outcome
    before = finished.history
    with pytest.raises(ValueError):
        finished.accept(inquiry.answer("answered", True))
    assert finished.history == before


@pytest.mark.spec("CAL-003", "DEP-003", "DEP-006")
def test_queued_child_tool_cannot_be_assigned_before_its_parent_waits(policy_session, receipt_time):
    """Given queued tool work, when assigning it, then the owning continuation must require it."""
    session, parent = policy_session
    child = ToolCallRequest(
        session_id="session",
        parent_request_id=parent.fact_id,
        child_key="inspect",
        name="read",
        arguments={},
    )
    session = session.accept(child)
    assignment = ToolAssignment(
        session_id="session",
        call_id=child.call_id,
        tool_name="read",
        tool_version="1",
        terms=AssignmentTerms(arguments={}),
    )
    with pytest.raises(ValueError):
        session.accept(assignment)
    session = session.accept(waiting(parent, (child.fact_id,)), assignment)
    completed = session.accept_receipt(
        ToolReceipt(
            session_id="session",
            call_id=child.call_id,
            assignment_id=assignment.fact_id,
            received_at=receipt_time,
            result=7,
        )
    )
    assert completed.calls[child.call_id].outcome == "succeeded"
    assert completed.active_call.request == parent
