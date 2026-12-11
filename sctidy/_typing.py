"""Type variables for annotations read by IDEs and type checkers; no runtime role."""
from typing import Any, Callable, TypeVar

#: The type of a function's data argument, returned unchanged: an AnnData input gives an
#: AnnData result, a sctidy_object input a sctidy_object, a mapping of samples a mapping.
Data = TypeVar('Data')

#: A function wrapped by a decorator that keeps its signature and result type.
Function = TypeVar('Function', bound=Callable[..., Any])
