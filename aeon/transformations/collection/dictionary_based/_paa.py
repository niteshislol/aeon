"""Piecewise Aggregate Approximation Transformer (PAA)."""

__maintainer__ = []

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

from aeon.transformations.collection import BaseCollectionTransformer
from aeon.utils.validation import check_n_jobs


class PAA(BaseCollectionTransformer):
    """
    Piecewise Aggregate Approximation Transformer (PAA).

    (PAA) Piecewise Aggregate Approximation Transformer, as described in [1]. For
    each series reduce the dimensionality to n_segments, where each value is the
    mean of values in the interval.

    Parameters
    ----------
    n_segments : int, default = 8
        Dimension of the transformed data.

    References
    ----------
    [1]  Eamonn Keogh, Kaushik Chakrabarti, Michael Pazzani, and Sharad Mehrotra.
    Dimensionality reduction for fast similarity search in large time series
    databases. Knowledge and information Systems, 3(3), 263-286, 2001.

    Examples
    --------
    >>> from aeon.transformations.collection.dictionary_based import PAA
    >>> from aeon.datasets import load_unit_test
    >>> X_train, y_train = load_unit_test(split="train")
    >>> X_test, y_test = load_unit_test(split="test")
    >>> paa = PAA(n_segments=10)
    >>> X_train_paa = paa.fit_transform(X_train)
    >>> X_test_paa = paa.transform(X_test)
    """

    _tags = {
        "capability:multivariate": True,
        "capability:multithreading": True,
        "fit_is_empty": True,
        "algorithm_type": "dictionary",
    }

    def __init__(self, n_segments=8, n_jobs=1):
        self.n_segments = n_segments
        self.n_jobs = n_jobs

        super().__init__()

    def _transform(self, X, y=None):
        """Transform the input time series to PAA segments.

        Parameters
        ----------
        X : np.ndarray of shape = (n_cases, n_channels, n_timepoints)
            The input time series
        y : np.ndarray of shape = (n_cases,), default = None
            The labels are not used

        Returns
        -------
        X_paa : np.ndarray of shape = (n_cases, n_channels, n_segments)
            The output of the PAA transformation
        """
        length_TS = int(X.shape[-1])
        all_indices = np.arange(length_TS)

        # The following will include the left out indices
        # For instance if the length of the TS is 10 and the number
        # of segments is 3, the indices will be [0:3], [3:6] and [6:10]
        # so 3 segments, two of length 3 and one of length 4
        split_segments = np.array_split(all_indices, self.n_segments)
        # If the series length is divisible by the number of segments
        # then the transformation can be done in one line
        # If not, a for loop is needed only on the segments while
        # parallelizing the transformation

        if length_TS % self.n_segments == 0:
            X_paa = X[:, :, split_segments].mean(axis=-1)
            return X_paa

        else:
            segment_starts, segment_ends = _segment_bounds(length_TS, self.n_segments)
            prev_threads = get_num_threads()
            _n_jobs = check_n_jobs(self.n_jobs)
            set_num_threads(_n_jobs)
            X_paa = _parallel_paa_transform(
                X,
                n_segments=self.n_segments,
                segment_starts=segment_starts,
                segment_ends=segment_ends,
            )
            set_num_threads(prev_threads)
            return X_paa

    def inverse_paa(self, X, original_length):
        """Produce the inverse PAA transformation.

        Parameters
        ----------
        X : np.ndarray of shape = (n_cases, n_channels, n_segments)
            The output of the PAA transformation
        original_length : int
            The original length of the series.

        Returns
        -------
        np.ndarray
            (n_cases, n_channels, n_timepoints) the inverse of paa transform.
        """
        if original_length % self.n_segments == 0:
            return np.repeat(X, repeats=int(original_length / self.n_segments), axis=-1)

        else:
            segment_starts, segment_ends = _segment_bounds(
                original_length, self.n_segments
            )
            prev_threads = get_num_threads()
            _n_jobs = check_n_jobs(self.n_jobs)
            set_num_threads(_n_jobs)
            X_inverse_paa = _parallel_inverse_paa_transform(
                X,
                original_length=original_length,
                n_segments=self.n_segments,
                segment_starts=segment_starts,
                segment_ends=segment_ends,
            )
            set_num_threads(prev_threads)
            return X_inverse_paa

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.


        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
        """
        params = {"n_segments": 10}
        return params


def _segment_bounds(length, n_segments):
    """Return start/end indices matching ``np.array_split`` segment sizes.

    Passing segment bounds as arrays avoids passing a Python list of arrays
    (a Numba reflected list, pending deprecation) to the JIT-compiled
    functions below. The first ``length % n_segments`` segments are one
    timepoint longer, exactly as with ``np.array_split``; when there are
    more segments than timepoints the trailing segments are empty
    (start == end == length).
    """
    base, remainder = divmod(length, n_segments)
    sizes = np.full(n_segments, base, dtype=np.int64)
    sizes[:remainder] += 1
    segment_ends = np.cumsum(sizes)
    segment_starts = segment_ends - sizes
    return segment_starts, segment_ends


@njit(parallel=True, cache=True, fastmath=True)
def _parallel_paa_transform(X, n_segments, segment_starts, segment_ends):
    """Parallelized PAA for uneven segment splits using Numba."""
    n_samples, n_channels, _ = X.shape
    X_paa = np.zeros((n_samples, n_channels, n_segments), dtype=X.dtype)

    for _s in prange(n_segments):  # Parallel over segments
        start = segment_starts[_s]
        end = segment_ends[_s]

        if end == start:
            continue  # skip empty segment

        for i in range(n_samples):
            for j in range(n_channels):
                X_paa[i, j, _s] = X[i, j, start:end].mean()

    return X_paa


@njit(parallel=True, cache=True, fastmath=True)
def _parallel_inverse_paa_transform(
    X, original_length, n_segments, segment_starts, segment_ends
):
    """Parallelize inverse PAA when series len % segments ≠ 0."""
    n_samples, n_channels, _ = X.shape
    X_inverse_paa = np.zeros(shape=(n_samples, n_channels, original_length))

    for _s in prange(n_segments):
        for t in prange(segment_starts[_s], segment_ends[_s]):
            for i in prange(n_samples):
                for j in prange(n_channels):
                    X_inverse_paa[i, j, t] = X[i, j, _s]

    return X_inverse_paa
