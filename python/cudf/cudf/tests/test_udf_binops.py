# Copyright (c) 2018-2022, NVIDIA CORPORATION.

import numpy as np
import pytest
from numbax.cuda import compile_ptx
from numbax.np import numpy_support

import rmmx

import cudf
from cudf import Series, _lib as libcudf
from cudf.utils import dtypes as dtypeutils

_driver_version = rmmx._cuda.gpu.driverGetVersion()
_runtime_version = rmmx._cuda.gpu.runtimeGetVersion()
_CUDA_JIT128INT_SUPPORTED = (_driver_version >= 11050) and (
    _runtime_version >= 11050
)


@pytest.mark.skip("numba.cuda.compile_ptx not supported on mgpu")
@pytest.mark.skipif(not _CUDA_JIT128INT_SUPPORTED, reason="requires CUDA 11.5")
@pytest.mark.parametrize(
    "dtype", sorted(list(dtypeutils.NUMERIC_TYPES - {"int8"}))
)
def test_generic_ptx(dtype):

    size = 500

    lhs_arr = np.random.random(size).astype(dtype)
    lhs_col = Series(lhs_arr)._column

    rhs_arr = np.random.random(size).astype(dtype)
    rhs_col = Series(rhs_arr)._column

    def generic_function(a, b):
        return a**3 + b

    nb_type = numpy_support.from_dtype(cudf.dtype(dtype))
    type_signature = (nb_type, nb_type)

    ptx_code, output_type = compile_ptx(
        generic_function, type_signature, device=True
    )

    dtype = numpy_support.as_dtype(output_type).type

    out_col = libcudf.binaryop.binaryop_udf(lhs_col, rhs_col, ptx_code, dtype)

    result = lhs_arr**3 + rhs_arr

    np.testing.assert_almost_equal(result, out_col.values_host)
