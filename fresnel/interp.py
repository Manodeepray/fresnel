"""Public interpretability API. What `interp.*` nodes target.

v1 ships one tool, taken all the way through storage, the API and the canvas.
A second arrives only once the first has proved the path.
"""

from __future__ import annotations

from fresnel.lib.logit_lens import LogitLens

__all__ = ["LogitLens"]
