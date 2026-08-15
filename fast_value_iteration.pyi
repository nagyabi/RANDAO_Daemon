from typing import Any
import numpy as np
from numpy.typing import NDArray

def value_function(
    vec_slots: NDArray[np.uint32],
    vec_printer_slots: NDArray[np.uint32],
    vec_to_start: NDArray[np.uint32],
    connection_offset: NDArray[np.uint32],
    edge_printer_lens: NDArray[np.uint32],
    edge_printers: NDArray[np.uint32],
    distribution: NDArray[np.float32],
    use_sac: bool,
) -> float: ...