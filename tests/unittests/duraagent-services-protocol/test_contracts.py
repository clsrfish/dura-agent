"""Transport-independent Service protocol input, output, and error contracts."""

from duraagent.services.protocol import RequestError
from tests._support.spec import spec


@spec(
    given="a RequestError",
    when="its dict view is mutated",
    then="the error stays unchanged",
)
def test_error_data_is_detached_and_has_a_stable_code():
    error = RequestError(code="invalid_request", message="Invalid value")
    view = error.as_dict()
    view["message"] = "Changed by caller"
    assert error.message == "Invalid value"
    assert str(error) == "[invalid_request] Invalid value"
