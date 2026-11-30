"""Display-only colour-fringe removal for ROI crops ("Fix colour fringes").

Bright animals often show rainbow edges: red displaced one way, blue the
other. On the Coral Observatory camera the lens itself accounts for little --
measured over 1,485 textured 256 px patches of 6 frames, red and blue sit only
~1-1.5 px off green at the corners of a 6720x4480 frame -- but individual
crops are off by 2-7 px, which is a lot once a 150 px crop is enlarged to fill
a tile. Two steps, both on the crop itself:

  1. Shift red and blue back onto green. The offset is found by ECC
     (OpenCV's findTransformECC, translation only) on each channel's
     normalised gradient magnitude, so it locks onto edges rather than onto
     the seafloor's brightness, and a weak, noisy red channel still aligns.
     The shift is kept only if it lowers the fringe measure (fringe_energy)
     by at least ACCEPT_GAIN; otherwise the crop is left as it was.
  2. Median-filter the colour (Lab a/b), not the brightness, near edges. What
     remains of a rainbow after alignment is chroma changing over a few
     pixels along an edge; an animal's own colour is broad and survives a
     CHROMA_MEDIAN_PX median.

Measured with fringe_energy on 291 crops whose channels were >= 2 px apart
(median, relative to the original; lower is better): phase correlation on the
raw channels -- this module's first version -- 0.975, i.e. it did almost
nothing; ECC on gradients 0.80 (a brute-force search for the best shift, the
limit for any translation, 0.785); this module (ECC, the guard, then the
edge chroma median) 0.66, with 3 of 291 worse by > 2%, ~24 ms a crop. On 132
random crops: 0.83, none worse, ~10 ms.

The code is in ``mbariml.gui.display_adjust`` (shared verbatim with
vars-gridview); this module keeps the measurements above and the old import
path.
"""

from __future__ import annotations

from mbariml.gui.display_adjust import (
    CHROMA_MEDIAN_PX,
    FRINGE_ACCEPT_GAIN,
    FRINGE_MAX_SHIFT_FRACTION,
    FRINGE_MAX_SHIFT_PX,
    FRINGE_MIN_SIDE_PX,
    fix_fringes,
    fringe_energy,
)

# The names this module had before the code moved.
ACCEPT_GAIN = FRINGE_ACCEPT_GAIN
MAX_SHIFT_FRACTION = FRINGE_MAX_SHIFT_FRACTION
MAX_SHIFT_PX = FRINGE_MAX_SHIFT_PX
MIN_SIDE_PX = FRINGE_MIN_SIDE_PX

__all__ = [
    "ACCEPT_GAIN",
    "CHROMA_MEDIAN_PX",
    "MAX_SHIFT_FRACTION",
    "MAX_SHIFT_PX",
    "MIN_SIDE_PX",
    "fix_fringes",
    "fringe_energy",
]
