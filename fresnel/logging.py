"""Public logging API. What `logging.*` nodes target.

Note this shadows the stdlib `logging` *as an attribute of the `fresnel`
package* only. Absolute imports are the default in Python 3, so `import logging`
inside any FRESNEL module still resolves to the standard library.
"""

from __future__ import annotations

from fresnel.lib.logging import DuckDBLogger, WandBLogger

__all__ = ["DuckDBLogger", "WandBLogger"]
