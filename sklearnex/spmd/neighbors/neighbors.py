# ==============================================================================
# Copyright contributors to the oneDAL project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from collections.abc import Callable

import numpy as np
from sklearn.utils._array_api import get_namespace

from onedal._device_offload import _transfer_to_host
from onedal.spmd.neighbors import KNeighborsClassifier as onedal_KNeighborsClassifier
from onedal.spmd.neighbors import KNeighborsRegressor as onedal_KNeighborsRegressor
from onedal.spmd.neighbors import NearestNeighbors as onedal_NearestNeighbors
from onedal.utils._array_api import _is_numpy_namespace

from ...neighbors import KNeighborsClassifier as base_KNeighborsClassifier
from ...neighbors import KNeighborsRegressor as base_KNeighborsRegressor
from ...neighbors import NearestNeighbors as base_NearestNeighbors
from .._global_classes import GlobalClassesMixin


def _fetch_labels_from_owners(
    global_indices: np.ndarray,
    n_local: int,
    take_local: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Fetch labels of training rows from the ranks that hold them.

    Global row indices follow rank order, like the neighbor indices that
    oneDAL returns in distributed mode. All ranks must call this function.

    Parameters
    ----------
    global_indices : numpy.ndarray of shape (n_requested,), dtype int64
        Sorted global indices of the rows requested by this rank.

    n_local : int
        Number of training rows held by this rank.

    take_local : callable
        Takes local row indices as an int64 numpy array, and returns
        the labels of those rows as a numpy array.

    Returns
    -------
    labels : numpy.ndarray of shape (n_requested,), dtype int64
        Labels of the rows in ``global_indices``.
    """
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    # Rank 'r' holds global rows [bounds[r], bounds[r + 1])
    bounds = np.cumsum([0] + comm.allgather(n_local), dtype=np.int64)

    # Requests for each owner are contiguous, as indices are sorted
    splits = np.searchsorted(global_indices, bounds)
    request_counts = np.diff(splits)
    request = [request_counts.tolist(), splits[:-1].tolist(), MPI.INT64_T]

    serve_counts = np.empty_like(request_counts)
    comm.Alltoall([request_counts, MPI.INT64_T], [serve_counts, MPI.INT64_T])
    serve_displs = np.cumsum(serve_counts) - serve_counts
    serve = [serve_counts.tolist(), serve_displs.tolist(), MPI.INT64_T]

    serve_indices = np.empty(serve_counts.sum(), dtype=np.int64)
    comm.Alltoallv([global_indices, *request], [serve_indices, *serve])

    serve_labels = np.ascontiguousarray(
        take_local(serve_indices - bounds[comm.Get_rank()]), dtype=np.int64
    )
    labels = np.empty_like(global_indices)
    comm.Alltoallv([serve_labels, *serve], [labels, *request])
    return labels


class BaseSPMDKNN:
    def __sklearn_array_api_convert__(self, converter):
        raise ValueError("Cannot move SPMD estimators in the KNN family")


class KNeighborsClassifier(GlobalClassesMixin, BaseSPMDKNN, base_KNeighborsClassifier):
    _onedal_estimator = onedal_KNeighborsClassifier

    def _onedal_predict(self, X, queue=None):
        """Override to call SPMD estimator predict directly."""
        return self._onedal_estimator.predict(X, queue=queue)

    def _compute_class_probabilities(
        self, neigh_dist, neigh_ind, weights_param, y_train, classes, outputs_2d
    ):
        """Override to take labels of neighbors from the ranks that hold them."""
        xp, _ = get_namespace(y_train)

        def to_device(array):
            if _is_numpy_namespace(xp):
                return array
            return xp.asarray(array, device=y_train.device)

        # Only neighbor indices and the requested labels go through host, for MPI
        _, (neigh_ind,) = _transfer_to_host(neigh_ind)
        global_rows, positions = np.unique(
            np.asarray(neigh_ind, dtype=np.int64), return_inverse=True
        )
        y_neighbors = _fetch_labels_from_owners(
            global_rows,
            y_train.shape[0],
            lambda idx: _transfer_to_host(xp.take(y_train, to_device(idx)))[1][0],
        )

        return super()._compute_class_probabilities(
            neigh_dist,
            to_device(np.reshape(positions, neigh_ind.shape)),
            weights_param,
            to_device(y_neighbors),
            classes,
            outputs_2d,
        )


class KNeighborsRegressor(BaseSPMDKNN, base_KNeighborsRegressor):
    _onedal_estimator = onedal_KNeighborsRegressor

    def _onedal_fit(self, X, y, queue=None):
        # SPMD is always GPU; extract queue from data when not provided
        if queue is None:
            xp, is_array_api = get_namespace(X)
            if is_array_api and not _is_numpy_namespace(xp):
                queue = X.sycl_queue
        return super()._onedal_fit(X, y, queue=queue)

    def _onedal_predict(self, X, queue=None):
        """Override to call SPMD estimator predict directly."""
        return self._onedal_estimator.predict(X, queue=queue)


class NearestNeighbors(BaseSPMDKNN, base_NearestNeighbors):
    _onedal_estimator = onedal_NearestNeighbors
