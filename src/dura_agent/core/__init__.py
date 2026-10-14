"""Core domain models and contracts, without resource assembly or scheduling.

Profiles define reusable configuration; sessions retain effective configuration
and rebuild execution state from events. Model and tool contracts define call
boundaries; execution defines extension points; storage defines atomic persistence.
Execution, file loading and database implementations stay outside Core so domain
models do not depend on their implementations.
"""

from dura_agent.core.operations import Operation

__all__ = ["Operation"]
