from typing import Optional, Callable, Tuple, Iterable, Union
import numba
import numpy as np

to_log_space = np.log
from_log_space = np.exp
to_log_space_1p = lambda x: np.log1p
log_space_adder = np.logaddexp

float_like = Union[float, np.ndarray]


def gaussian_formula(
    prior_x: float_like,
    x: float_like,
    prior_y: float_like,
    y: float_like,
    std: float,
    amplitude: float,
    lowest_value: float = 0,
    in_log_space: bool = False,
) -> float_like:
    """
    Compute a value on a 2D Gaussian curve.

    :param prior_x: The prior x value. Center of the gaussian bell.
    :param x: The current x value. Value to evaluate on the curve.
    :param prior_y: The prior y value. Center of the gaussian bell.
    :param y: The current y value. Value to evaluate on the curve.
    :param std: The standard deviation of the 2D gaussian, in both dimensions.
    :param amplitude: The amplitude, or height of the gaussian curve.
    :param lowest_value: The lowest value the gaussian curve can reach (achieved by clipping the curve). Defaults to 0.
    :param in_log_space: Boolean, if true returns the log-probability instead of the probability (in log base 2 space).

    :returns: A float, the 2D gaussian evaluated with the above parameters.
    """
    inner_x_delta = ((prior_x - x) ** 2) / (2 * std * std)
    inner_y_delta = ((prior_y - y) ** 2) / (2 * std * std)
    if not in_log_space:
        return np.maximum(
            amplitude * np.exp(-(inner_x_delta + inner_y_delta)), lowest_value
        )
    else:
        return np.maximum(
            to_log_space(amplitude)
            - (inner_x_delta + inner_y_delta) * to_log_space(np.e),
            to_log_space(lowest_value),
        )


def skeleton_formula(
    x: float_like,
    y: float_like,
    peak_dist_out: float,
    peak_std: float,
    peak_amplitude: float,
    trough_amplitude: float,
    in_log_space: bool = False,
) -> float_like:
    """
    Compute a location on the 2D skeletal transition curve with given parameters. The equation takes the form:

    S(x) = {
        max(trough_amp, peak_amplitude * G(x: peak_dist_out, peak_std))  if x < dist_out
        peak_amplitude * G(x: dist_out, peak_std)                        otherwise
    }

    Where G(x: mu, sigma) is a normal distribution without normalization, or a peak of 1 (gaussian curve), centered at
    mu with a standard deviation of sigma. This is in 1 dimension, to generalize to two dimensions, the Euclidean
    distance to x, y from 0, 0 is used as the input to the 1D version of the function.

    :param x: The x location to evaluate the skeletal transition function at.
    :param y: The y location to evaluate the skeletal transition function at.
    :param peak_dist_out: The location of the peak or max value of the curve on all sides from 0, 0.
    :param peak_std: The standard deviation of the gaussian centered at the peak.
    :param peak_amplitude: The amplitude of the peek.
    :param trough_amplitude: The amplitude of the trough, or the curve value at 0, 0.
    :param in_log_space: Boolean, if True (defaults to False) return log-probabilities (base 2) instead of regular
                         probabilities.

    :returns: A float, the skeletal transition function evaluated at the provided location.
    """
    d0 = np.sqrt(x * x + y * y)
    if not in_log_space:
        g = peak_amplitude * np.exp(-((d0 - peak_dist_out) ** 2) / (2 * peak_std**2))
        return np.where(d0 < peak_dist_out, np.maximum(g, trough_amplitude), g)
    else:
        g = to_log_space(peak_amplitude) + to_log_space(np.e) * (
            -((d0 - peak_dist_out) ** 2) / (2 * peak_std**2)
        )
        return np.where(
            d0 < peak_dist_out, np.maximum(g, to_log_space(trough_amplitude)), g
        )


def old_skeleton_formula(
    x: float_like,
    y: float_like,
    peak_dist_out: float,
    peak_amplitude: float,
    trough_amplitude: float,
    in_log_space: bool = False,
) -> float_like:
    """
    Compute a location on the 2D skeletal transition curve with given parameters. The equation takes the form:

    S(x) = c * e ^ (ax^2 - bx^4)

    In 1 dimension. To generalize to two dimensions, the euclidean distance to x, y from 0, 0 is used as the
    input to the 1D version of the function.

    :param x: The x location to evaluate the skeletal transition function at.
    :param y: The y location to evaluate the skeletal transition function at.
    :param peak_dist_out: The location of the peak or max value of the curve on all sides from 0, 0.
    :param peak_amplitude: The amplitude of the peek.
    :param trough_amplitude: The amplitude of the trough, or the curve value at 0, 0.
    :param in_log_space: Boolean, if True (defaults to False) return log-probabilities (base 2) instead of regular
                         probabilities.

    :returns: A float, the skeletal transition function evaluated at the provided location.
    """
    # Compute a, b, and c.
    a = (2 / (peak_dist_out**2)) * np.log(peak_amplitude / trough_amplitude)
    b = (1 / (peak_dist_out**4)) * np.log(peak_amplitude / trough_amplitude)
    c = trough_amplitude

    # To use 1D formula...
    x_y_out = x**2 + y**2

    if not in_log_space:
        return c * np.exp((a * x_y_out) - (b * x_y_out**2))
    else:
        return to_log_space(c) + ((a * x_y_out) - (b * x_y_out**2)) * to_log_space(np.e)


def get_func_table(
    width: int,
    height: int,
    fill_func: Callable[[float_like, float_like], float_like],
    flatten_radius: Optional[float] = None,
) -> np.ndarray:
    """
    Create a precomputed table of values for a given 2D function.

    :param width: The width of the 2D array or table.
    :param height: The height of the 2D array or table.
    :param fill_func: A function that accepts two argument (x and y) and returns a values for the given locations.
    :param flatten_radius: Optional. The radius in which to average the values and then replace all the values with
                           the average. Has the effect of flattening the values within the radius from 0, 0.

    :returns: A 2D numpy array of floats, with the function evaluated at each index. (Indexing is x then y).
    """
    x, y = np.ogrid[0:width, 0:height]
    table = fill_func(x, y)

    if flatten_radius is not None:
        flat_locs = (width * width + height * height) < flatten_radius**2

        if np.sum(flat_locs) > 0:
            table[flat_locs] = np.mean(table[flat_locs])

    return table


def gaussian_table(
    width: int,
    height: int,
    std: float,
    amplitude: float,
    lowest_value: float = 0,
    flatten_radius: Optional[float] = None,
    square_dists: bool = False,
    in_log_space: bool = False,
) -> np.ndarray:
    """
    Creates a pre-computed 2D gaussian table.

    :param width: The width of the table, or 2D numpy array.
    :param height: The height of the table, or 2D numpy array.
    :param std: The standard deviation of the gaussian curve used.
    :param amplitude: The amplitude of the gaussian table.
    :param lowest_value: The lowest value the gaussian curve can get down to.
    :param flatten_radius: The radius out from the peak the gaussian curve to flatten.
    :param square_dists: Boolean, if true square the distance values before putting them through the Gaussian curve.
    :param in_log_space: Boolean, if true return log-probs (base 2) instead of probabilities

    :return: A 2D numpy array of floats, containing a 2D gaussian curve. (Indexing is x then y).
    """
    dist_func = (lambda v: v) if (not square_dists) else (lambda v: v * v)
    g = lambda x, y: gaussian_formula(
        0, dist_func(x), 0, dist_func(y), std, amplitude, lowest_value, in_log_space
    )
    return get_func_table(width, height, g, flatten_radius)


def normalize_all(arrays: Iterable[np.ndarray]) -> Tuple[np.ndarray, ...]:
    """
    Normalize a collection of numpy arrays all together. The sums of all the values in all the arrays will equal 1.

    :param arrays: An iterable of numpy arrays to normalize together.

    :returns: A tuple of numpy arrays the same length as the ones passed in, that have all been normalized together.
    """
    if not isinstance(arrays, (tuple, list)):
        # To be able to iterate it twice...
        arrays = list(arrays)
    total = sum(np.sum(array) for array in arrays)
    return tuple(array / total for array in arrays)


# Type for a transition function....
Probs = np.ndarray
Coords = Tuple[np.ndarray, np.ndarray]
TransitionFunction = Callable[
    [int, Probs, Coords, float, int, Probs, Coords, float], np.ndarray
]


def table_transition(
    prior_coords: Coords, current_coords: Coords, lookup_table: np.ndarray
) -> np.ndarray:
    """
    Compute transition probabilities from a transition probability table.

    :param prior_coords: The prior frame coordinates, 2xN numpy array (x, y).
    :param current_coords: The current frame coordinates, 2xN numpy array (x, y).
    :param lookup_table: The 2D probability lookup table ([delta x, delta y] -> prob). A numpy array.

    :return: A 2D array containing all the transition probabilities for going from any pixel in prior to
             any pixel in current.
    """
    px, py = prior_coords
    cx, cy = current_coords

    cx, cy, px, py = [
        v.astype(np.int64) if not np.issubdtype(cx.dtype, np.integer) else v
        for v in (cx, cy, px, py)
    ]

    delta_x = np.abs(np.expand_dims(cx, 1) - np.expand_dims(px, 0))
    delta_y = np.abs(np.expand_dims(cy, 1) - np.expand_dims(py, 0))

    return lookup_table[delta_y.flatten(), delta_x.flatten()].reshape(delta_y.shape)


def __trans(tbl, x, y):
    return tbl[y.flatten(), x.flatten()].reshape(y.shape)


def __rescale(coords, input_scale, dest_scale):
    mult = input_scale / dest_scale
    return [v * mult for v in coords]


_FLOATS = (np.float32, np.float64)
_TABLE_TYPES = (np.float32, np.float64, np.int32, np.int64)


def table_transition_interpolate(
    prior_coords: Coords,
    prior_scale: float,
    current_coords: Coords,
    current_scale: float,
    lookup_table: np.ndarray,
    lookup_scale: float,
):
    """
    Compute transition probabilities from a transition probability table. Unlike table_transition, this method
    supports floats (in-between) coordinated, which it resolves using bi-linear interpolation.

    :param prior_coords: The prior frame coordinates, 2xN numpy array (x, y).
    :param prior_scale: Downscaling factor for the prior data coordinates.
    :param current_coords: The current frame coordinates, 2xN numpy array (x, y).
    :param current_scale: Downscaling factor for the current data coordinates.
    :param lookup_table: The 2D probability lookup table ([delta x, delta y] -> prob). A numpy array.
    :param lookup_scale: Size of each cell in the lookup table...

    :return: A 2D array containing all the transition probabilities for going from any pixel in prior to
             any pixel in current, indexed by current first, prior second...
    """
    px, py = __rescale(prior_coords, prior_scale, lookup_scale)
    cx, cy = __rescale(current_coords, current_scale, lookup_scale)

    # The interpolation builds some thirty arrays the size of the result. A
    # kernel writes the result in one pass instead, with the same arithmetic;
    # inputs it cannot reproduce exactly fall through to the arrays below.
    # Whatever the table holds, the row fractions are float64, so every
    # multiplication and the result are float64, as they are below.
    if (
        isinstance(lookup_table, np.ndarray)
        and lookup_table.ndim == 2
        and lookup_table.dtype.type in _TABLE_TYPES
        and all(isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype.type in _FLOATS
                for v in (px, py, cx, cy))
        and px.dtype == py.dtype
        and cx.dtype == cy.dtype
        and len(px) > 0
        and len(cx) > 0
    ):
        out = np.empty((len(cx), len(px)), dtype=np.float64)
        if _interpolate_table(cx, cy, px, py, lookup_table, out):
            return out

    return _interpolate_with_arrays(px, py, cx, cy, lookup_table)


@numba.njit(nogil=True, boundscheck=False)
def _interpolate_table(cx, cy, px, py, table, out):
    """
    The bi-linear table lookup of table_transition_interpolate, written straight
    into out. Same operations, order and precisions, so the values are identical.
    Returns False without finishing if a lookup would leave the table, where the
    array version raises.
    """
    height, width = table.shape
    for i in range(cx.shape[0]):
        for j in range(px.shape[0]):
            dx = np.abs(cx[i] - px[j])
            dy = np.abs(cy[i] - py[j])
            if not (dx < width and dy < height):
                return False
            lx = np.int64(dx)
            ly = np.int64(dy)
            rx = np.float64(dx) - np.float64(lx)
            ry = np.float64(dy) - np.float64(ly)
            lxp1 = min(lx + 1, width - 1)
            lyp1 = min(ly + 1, height - 1)
            top = table[ly, lx] * (1.0 - rx) + table[ly, lxp1] * rx
            bottom = table[lyp1, lx] * (1.0 - rx) + table[lyp1, lxp1] * rx
            out[i, j] = top * (1.0 - ry) + bottom * ry
    return True


def _interpolate_with_arrays(px, py, cx, cy, lookup_table):
    delta_x = np.abs(np.expand_dims(cx, 1) - np.expand_dims(px, 0))
    delta_y = np.abs(np.expand_dims(cy, 1) - np.expand_dims(py, 0))

    lx = delta_x.astype(np.int64)
    ly = delta_y.astype(np.int64)
    rx = delta_x - lx
    ry = delta_y - ly

    lyp1 = np.clip(ly + 1, 0, lookup_table.shape[0] - 1)
    lxp1 = np.clip(lx + 1, 0, lookup_table.shape[1] - 1)

    top_interp = (
        __trans(lookup_table, lx, ly) * (1 - rx) + __trans(lookup_table, lxp1, ly) * rx
    )
    bottom_interp = (
        __trans(lookup_table, lx, lyp1) * (1 - rx)
        + __trans(lookup_table, lxp1, lyp1) * rx
    )
    return top_interp * (1 - ry) + bottom_interp * ry


@numba.njit(nogil=True, boundscheck=False)
def _best_table_transitions(
    current_probs, cx, cy, prior_probs, px, py, table, penalty, ignore_nan, out
):
    """
    For each current cell i, the best over prior cells j of
    ``(current_probs[i] + (interpolated table value + penalty)) + prior_probs[j]``.

    The same operations, in the same order and at the same precisions, as the
    numpy expression built from table_transition_interpolate, so the results are
    bit-identical; but no (current x prior) matrices are allocated. Returns False
    without finishing if a lookup would leave the table (numpy raises there).
    """
    height, width = table.shape
    for i in range(cx.shape[0]):
        best = np.nan
        found = False
        nan_seen = False
        cur = current_probs[i]
        for j in range(px.shape[0]):
            dx = np.abs(cx[i] - px[j])
            dy = np.abs(cy[i] - py[j])
            if not (dx < width and dy < height):
                return False
            lx = np.int64(dx)
            ly = np.int64(dy)
            rx = np.float64(dx) - np.float64(lx)
            ry = np.float64(dy) - np.float64(ly)
            lxp1 = min(lx + 1, width - 1)
            lyp1 = min(ly + 1, height - 1)
            top = table[ly, lx] * (1.0 - rx) + table[ly, lxp1] * rx
            bottom = table[lyp1, lx] * (1.0 - rx) + table[lyp1, lxp1] * rx
            value = (cur + ((top * (1.0 - ry) + bottom * ry) + penalty)) + prior_probs[j]
            if value != value:
                nan_seen = True
            elif not found or value > best:
                best = value
                found = True
        out[i] = np.nan if (nan_seen and not ignore_nan) else best
    return True


def best_table_transitions(
    prior_probs: Probs,
    prior_coords: Coords,
    prior_scale: float,
    current_probs: Probs,
    current_coords: Coords,
    current_scale: float,
    lookup_table: np.ndarray,
    lookup_scale: float,
    penalty: float,
    merge_internal: Callable,
) -> Optional[np.ndarray]:
    """
    Compute ``merge_internal(current_probs[:, None] + (table_transition_interpolate(...) + penalty)
    + prior_probs[None, :], 1)`` without building the transition matrix, for merge_internal
    np.max or np.nanmax. The result is identical to the numpy expression.

    :returns: The merged array, or None if these inputs are not ones this can reproduce exactly (other
              dtypes or merges, empty states, a lookup leaving the table), in which case the caller
              should evaluate the numpy expression.
    """
    if merge_internal is np.nanmax:
        ignore_nan = True
    elif merge_internal is np.max:
        ignore_nan = False
    else:
        return None

    px, py = __rescale(prior_coords, prior_scale, lookup_scale)
    cx, cy = __rescale(current_coords, current_scale, lookup_scale)
    prior_probs = np.asarray(prior_probs)
    current_probs = np.asarray(current_probs)
    # The float32 coordinate arithmetic must stay float32, as it is in numpy, so
    # the kernel is compiled per dtype rather than handed float64 copies.
    arrays = (px, py, cx, cy, prior_probs, current_probs)
    if (
        any(
            not isinstance(a, np.ndarray) or a.ndim != 1 or a.dtype.type not in _FLOATS
            for a in arrays
        )
        or px.dtype != py.dtype
        or cx.dtype != cy.dtype
        or lookup_table.dtype != np.float64
        or lookup_table.ndim != 2
        or len(px) == 0
        or len(cx) == 0
        or len(px) != len(prior_probs)
        or len(cx) != len(current_probs)
    ):
        return None

    result_type = np.result_type(current_probs, prior_probs, lookup_table, penalty)
    if result_type != np.float64:
        return None

    out = np.empty(len(cx), dtype=np.float64)
    if not _best_table_transitions(
        current_probs,
        cx,
        cy,
        prior_probs,
        px,
        py,
        lookup_table,
        np.float64(penalty),
        ignore_nan,
        out,
    ):
        return None
    return out
