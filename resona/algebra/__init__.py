"""resona.algebra — matrix factorisations and subspace geometry with self-certificates.

    polar(X, denoise=..., solver=...) → PolarResult     joint_diag(ops)
    cross_similarity                                   hermitian_dilation
    procrustes, subspace_angles, orthogonal_projector, streaming_svd
"""
from __future__ import annotations

from ._api import (polar, joint_diag, hermitian_dilation, procrustes, subspace_angles, orthogonal_projector,
                   streaming_svd)
from ._order import order_matrix as cross_similarity
from ._records import PolarResult, JointDiagResult, ProcrustesResult, StreamingSVDResult

__all__ = ["polar", "PolarResult", "joint_diag", "JointDiagResult", "cross_similarity",
           "hermitian_dilation", "procrustes", "subspace_angles", "orthogonal_projector",
           "streaming_svd", "ProcrustesResult", "StreamingSVDResult"]
