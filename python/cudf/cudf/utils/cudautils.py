# 2025 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

# Copyright (c) 2018-2022, NVIDIA CORPORATION.

import ctypes
import string

from pickle import dumps

import cachetools
import numpy as np
from numbax import cuda
from numbax.np import numpy_support
from numbax.cuda.cudadrv import jit_program
from numbax.cuda.cudadrv.rtc import CUresult, CUstream, CUdeviceptr

import cudf

#
# Misc kernels
#


# Find segments

def py_type_to_c_type(dtype_l):

    '''  these dtypes not supported 
    np.dtype('float16'): types.float16,
    np.dtype('complex64'): types.complex64,
    np.dtype('complex128'): types.complex128,
    np.dtype(object)
    '''
    if dtype_l == np.dtype('bool'):
        return ctypes.c_bool
    elif dtype_l == np.dtype('int8'):
        return ctypes.c_byte
    elif dtype_l == np.dtype('int16'):
        return ctypes.c_short
    elif dtype_l == np.dtype('int32'):
        return ctypes.c_int
    elif dtype_l == np.dtype('int64'):
        return ctypes.c_long
    elif dtype_l == np.dtype('uint8'):
        return ctypes.c_ubyte
    elif dtype_l == np.dtype('uint16'):
        return ctypes.c_ushort
    elif dtype_l == np.dtype('uint32'):
        return ctypes.c_uint
    elif dtype_l == np.dtype('uint64'):
        return ctypes.c_ulong
    elif dtype_l == np.dtype('float32'):
        return ctypes.c_float
    elif dtype_l == np.dtype('float64'):
        return ctypes.c_double
    elif dtype_l == np.dtype('float16'):
        return ctypes.c_float
    else:
        raise RuntimeError('unsupported dtype : {}'.format(dtype_l.str))

'''
output(code_str of type def)
'''
def choose_out_dtype(dtype_l, dtype_r):

    '''  these dtypes not supported 
    np.dtype('float16'): types.float16,
    np.dtype('complex64'): types.complex64,
    np.dtype('complex128'): types.complex128,
    np.dtype(object)
    '''
    if dtype_l == np.dtype('bool'):
        typedef_str = "typedef bool T1; "
    elif dtype_l == np.dtype('int8'):
        typedef_str = "typedef int8_t T1; "
    elif dtype_l == np.dtype('int16'):
        typedef_str = "typedef int16_t T1; "
    elif dtype_l == np.dtype('int32'):
        typedef_str = "typedef int32_t T1; "
    elif dtype_l == np.dtype('int64'):
        typedef_str = "typedef int64_t T1; "
    elif dtype_l == np.dtype('uint8'):
        typedef_str = "typedef uint8_t T1; "
    elif dtype_l == np.dtype('uint16'):
        typedef_str = "typedef uint16_t T1; "
    elif dtype_l == np.dtype('uint32'):
        typedef_str = "typedef uint32_t T1; "
    elif dtype_l == np.dtype('uint64'):
        typedef_str = "typedef uint64_t T1; "
    elif dtype_l == np.dtype('float32'):
        typedef_str = "typedef float T1; "
    elif dtype_l == np.dtype('float64'):
        typedef_str = "typedef double T1; "
    elif dtype_l == np.dtype('float16'):
        typedef_str = "typedef half T1; "
    elif dtype_l == np.dtype('<m8[ns]'):
        typedef_str = "typedef int64_t T1; "
    elif dtype_l == np.dtype('<M8[ns]'):
        typedef_str = "typedef int64_t T1; "
    else:
        raise RuntimeError('unsupported dtype : {}'.format(dtype_l.str))

    if dtype_r == np.dtype('bool'):
        typedef_str += "typedef bool T2; "
    elif dtype_r == np.dtype('int8'):
        typedef_str += "typedef int8_t T2; "
    elif dtype_r == np.dtype('int16'):
        typedef_str += "typedef int16_t T2; "
    elif dtype_r == np.dtype('int32'):
        typedef_str += "typedef int32_t T2; "
    elif dtype_r == np.dtype('int64'):
        typedef_str += "typedef int64_t T2; "
    elif dtype_r == np.dtype('uint8'):
        typedef_str += "typedef uint8_t T2; "
    elif dtype_r == np.dtype('uint16'):
        typedef_str += "typedef uint16_t T2; "
    elif dtype_r == np.dtype('uint32'):
        typedef_str += "typedef uint32_t T2; "
    elif dtype_r == np.dtype('uint64'):
        typedef_str += "typedef uint64_t T2; "
    elif dtype_r == np.dtype('float32'):
        typedef_str += "typedef float T2; "
    elif dtype_r == np.dtype('float64'):
        typedef_str += "typedef double T2; "
    elif dtype_r == np.dtype('float16'):
        typedef_str += "typedef half T2; "
    elif dtype_r == np.dtype('<m8[ns]'):
        typedef_str += "typedef int64_t T2; "
    elif dtype_r == np.dtype('<M8[ns]'):
        typedef_str += "typedef int64_t T2; "
    else:
        raise RuntimeError('unsupported dtype : {}'.format(dtype_r.str))
    return typedef_str


def get_mark_found_int_code(typedef_str):
    # No loop unrolling due to avoid 64-bit division
    src_code = string.Template('''
    #include <cstdint>
    #include <cuda_fp16.h>
    #include <cfloat>
    #include <stdio.h>
    ${typedef_preamble}
    extern "C" __global__ void deep_copy(T1 *arr, int* out, T2 val, size_t n, int not_found) {
        for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < (n);
            tid += blockDim.x * gridDim.x) {
            if (arr[tid] == (T1)val) {
                out[tid] = (int)tid;
            } else {
                out[tid] = not_found;
            }
        }
        __syncthreads();
    }
    ''').substitute(
        typedef_preamble=typedef_str)
    return src_code

def get_mark_found_float_code(typedef_str):
    # No loop unrolling due to avoid 64-bit division
    # NaN-aware equality comparison.
    src_code = string.Template('''
    #include <cstdint>
    #include <cuda_fp16.h>
    #include <cfloat>
    #include <stdio.h>
    #define EPSINON 0.00000001
    ${typedef_preamble}
    extern "C" __global__ void deep_copy(T1 *arr, int* out, T2 val, size_t n, int not_found) {
        for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < (n);
            tid += blockDim.x * gridDim.x) {
            T1 delta = arr[tid] - (T1)val;
            if ((delta >= -1*EPSINON && delta <= EPSINON) ||
                (arr[tid] != arr[tid] && val != val)) {
                out[tid] = (int)tid;
            } else {
                out[tid] = not_found;
            }
        }
        __syncthreads();
    }
    ''').substitute(
        typedef_preamble=typedef_str)
    return src_code


def get_mark_gt_code(typedef_str):
    # No loop unrolling due to avoid 64-bit division
    src_code = string.Template('''
    #include <cstdint>
    #include <cuda_fp16.h>
    #include <cfloat>
    #include <stdio.h>
    ${typedef_preamble}
    extern "C" __global__ void deep_copy(T1 *arr, int* out, T2 val, size_t n, int not_found) {
        for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < (n);
            tid += blockDim.x * gridDim.x) {
            if (arr[tid] > (T1)val) {
                out[tid] = (int)tid;
            } else {
                out[tid] = not_found;
            }
        }
        __syncthreads();
    }
    ''').substitute(
        typedef_preamble=typedef_str)
    return src_code

def get_mark_lt_code(typedef_str):
    # No loop unrolling due to avoid 64-bit division
    src_code = string.Template('''
    #include <cstdint>
    #include <cuda_fp16.h>
    #include <cfloat>
    #include <stdio.h>
    ${typedef_preamble}
    extern "C" __global__ void deep_copy(T1 *arr, int* out, T2 val, size_t n, int not_found) {
        for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < (n);
            tid += blockDim.x * gridDim.x) {
            if (arr[tid] < (T1)val) {
                out[tid] = (int)tid;
            } else {
                out[tid] = not_found;
            }
        }
        __syncthreads();
    }
    ''').substitute(
        typedef_preamble=typedef_str)
    return src_code

def mark_and_found(arr, val, out, not_found, code_gen):
    dtype_l =  arr.dtype
    layout_l = arr._numba_type_.layout
    # ndim_l =  lhs._numba_type_.ndim

    dtype_r = val.dtype

    if layout_l == 'A':
        raise RuntimeError('unsupported layout : {}'.layout_l)

    typedef_str = choose_out_dtype(dtype_l, dtype_r)
    src_code = code_gen(typedef_str)
    n = arr.size

    num_thread = 256
    num_blocks = (n + num_thread -1) / num_thread

    arr_input = CUdeviceptr(arr.device_ctypes_pointer.value)
    out_input = CUdeviceptr(out.device_ctypes_pointer.value)

    arg_values = (arr_input, out_input, val, n, not_found)
    arg_types = (None, None, py_type_to_c_type(val.dtype), ctypes.c_size_t, ctypes.c_int)
    stream = 0

    jit_program.run_c_kernel(src_code, num_thread, num_blocks, arg_values, arg_types, stream)


# @cuda.jit
# def gpu_mark_found_int(arr, val, out, not_found):
#     i = cuda.grid(1)
#     if i < arr.size:
#         if arr[i] == val:
#             out[i] = i
#         else:
#             out[i] = not_found


# @cuda.jit
# def gpu_mark_found_float(arr, val, out, not_found):
#     i = cuda.grid(1)
#     if i < arr.size:
#         # TODO: Remove val typecast to float(val)
#         # once numba minimum version is pinned
#         # at 0.51.1, this will have a very slight
#         # performance improvement. Related
#         # discussion in : https://github.com/rapidsai/cudf/pull/6073
#         val = float(val)

#         # NaN-aware equality comparison.
#         if (arr[i] == val) or (arr[i] != arr[i] and val != val):
#             out[i] = i
#         else:
#             out[i] = not_found


# @cuda.jit
# def gpu_mark_gt(arr, val, out, not_found):
#     i = cuda.grid(1)
#     if i < arr.size:
#         if arr[i] > val:
#             out[i] = i
#         else:
#             out[i] = not_found


# @cuda.jit
# def gpu_mark_lt(arr, val, out, not_found):
#     i = cuda.grid(1)
#     if i < arr.size:
#         if arr[i] < val:
#             out[i] = i
#         else:
#             out[i] = not_found


def find_index_of_val(arr, val, mask=None, compare="eq"):
    """
    Returns the indices of the occurrence of *val* in *arr*
    as per *compare*, if not found it will be filled with
    size of *arr*

    Parameters
    ----------
    arr : device array
    val : scalar
    mask : mask of the array
    compare: str ('gt', 'lt', or 'eq' (default))
    """
    found = cuda.device_array(shape=(arr.shape), dtype="int32")
    if found.size > 0:
        if compare == "gt":
            #gpu_mark_gt.forall(found.size)(arr, val, found, arr.size)
            mark_and_found(arr, val, found, arr.size, get_mark_gt_code)
        elif compare == "lt":
            # gpu_mark_lt.forall(found.size)(arr, val, found, arr.size)
            mark_and_found(arr, val, found, arr.size, get_mark_lt_code)
        else:
            if arr.dtype in ("float32", "float64"):
                mark_and_found(arr, val, found, arr.size, get_mark_found_float_code)
                # gpu_mark_found_float.forall(found.size)(
                #     arr, val, found, arr.size
                # )
            else:
                mark_and_found(arr, val, found, arr.size, get_mark_found_int_code)
                # gpu_mark_found_int.forall(found.size)(
                #     arr, val, found, arr.size
                # )

    return cudf.core.column.column.as_column(found).set_mask(mask)


def find_first(arr, val, mask=None, compare="eq"):
    """
    Returns the index of the first occurrence of *val* in *arr*..
    Or the first occurrence of *arr* *compare* *val*, if *compare* is not eq
    Otherwise, returns -1.

    Parameters
    ----------
    arr : device array
    val : scalar
    mask : mask of the array
    compare: str ('gt', 'lt', or 'eq' (default))
    """

    found_col = find_index_of_val(arr, val, mask=mask, compare=compare)
    found_col = found_col.find_and_replace([arr.size], [None], True)

    min_index = found_col.min()
    return -1 if min_index is None or np.isnan(min_index) else min_index


def find_last(arr, val, mask=None, compare="eq"):
    """
    Returns the index of the last occurrence of *val* in *arr*.
    Or the last occurrence of *arr* *compare* *val*, if *compare* is not eq
    Otherwise, returns -1.

    Parameters
    ----------
    arr : device array
    val : scalar
    mask : mask of the array
    compare: str ('gt', 'lt', or 'eq' (default))
    """

    found_col = find_index_of_val(arr, val, mask=mask, compare=compare)
    found_col = found_col.find_and_replace([arr.size], [None], True)

    max_index = found_col.max()
    return -1 if max_index is None or np.isnan(max_index) else max_index


@cuda.jit
def gpu_window_sizes_from_offset(arr, window_sizes, offset):
    i = cuda.grid(1)
    j = i
    if i < arr.size:
        while j > -1:
            if (arr[i] - arr[j]) >= offset:
                break
            j -= 1
        window_sizes[i] = i - j


def window_sizes_from_offset(arr, offset):
    window_sizes = cuda.device_array(shape=(arr.shape), dtype="int32")
    if arr.size > 0:
        gpu_window_sizes_from_offset.forall(arr.size)(
            arr, window_sizes, offset
        )
    return window_sizes


def get_grouped_window_sizes_from_offset_code(typedef_str):
    # No loop unrolling due to avoid 64-bit division
    src_code = string.Template('''
    #include <cstdint>
    #include <cuda_fp16.h>
    #include <cfloat>
    #include <stdio.h>
    ${typedef_preamble}
    extern "C" __global__ void deep_copy(T1 *arr, int* window_sizes, T2* group_starts, size_t n, int64_t offset) {
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < (n);
            i += blockDim.x * gridDim.x) {
            int j = (int)i;
            while (j > (group_starts[i] - 1)) {
                printf(\"%d,%d,%ld,%ld,%ld\\n\", i, j , arr[i], arr[j], offset);
                if ((arr[i] - arr[j]) >= (T1)offset) {
                    break;
                }

                j -= 1;
            }
            window_sizes[i] = i - j;
        }
        __syncthreads();
    }
    ''').substitute(
        typedef_preamble=typedef_str)
    return src_code

def jit_grouped_window_sizes_from_offset(
    arr, window_sizes, group_starts, offset
):
    dtype_1 =  arr.dtype
    dtype_2 = group_starts.dtype
    typedef_str = choose_out_dtype(dtype_1, dtype_2)

    src_code = get_grouped_window_sizes_from_offset_code(typedef_str)
    n = arr.size

    num_thread = 256
    num_blocks = (n + num_thread -1) / num_thread

    arr_input = CUdeviceptr(arr.device_ctypes_pointer.value)
    window_sizes_input = CUdeviceptr(window_sizes.device_ctypes_pointer.value)
    group_starts_input = CUdeviceptr(group_starts._column.data_ptr)

    arg_values = (arr_input, window_sizes_input, group_starts_input, n, offset)
    arg_types = (None, None, None, ctypes.c_size_t, ctypes.c_long)
    stream = 0

    jit_program.run_c_kernel(src_code, num_thread, num_blocks, arg_values, arg_types, stream)



# @cuda.jit
# def gpu_grouped_window_sizes_from_offset(
#     arr, window_sizes, group_starts, offset
# ):
#     i = cuda.grid(1)
#     j = i
#     if i < arr.size:
#         while j > (group_starts[i] - 1):
#             if (arr[i] - arr[j]) >= offset:
#                 break
#             j -= 1
#         window_sizes[i] = i - j


def grouped_window_sizes_from_offset(arr, group_starts, offset):
    window_sizes = cuda.device_array(shape=(arr.shape), dtype="int32")
    if arr.size > 0:
        jit_grouped_window_sizes_from_offset(
            arr, window_sizes, group_starts, offset
        )

        # gpu_grouped_window_sizes_from_offset.forall(arr.size)(
        #     arr, window_sizes, group_starts, offset
        # )
    return window_sizes


# This cache is keyed on the (signature, code, closure variables) of UDFs, so
# it can hit for distinct functions that are similar. The lru_cache wrapping
# compile_udf misses for these similar functions, but doesn't need to serialize
# closure variables to check for a hit.
_udf_code_cache: cachetools.LRUCache = cachetools.LRUCache(maxsize=32)


def make_cache_key(udf, sig):
    """
    Build a cache key for a user defined function. Used to avoid
    recompiling the same function for the same set of types
    """
    codebytes = udf.__code__.co_code
    constants = udf.__code__.co_consts
    names = udf.__code__.co_names

    if udf.__closure__ is not None:
        cvars = tuple(x.cell_contents for x in udf.__closure__)
        cvarbytes = dumps(cvars)
    else:
        cvarbytes = b""

    return names, constants, codebytes, cvarbytes, sig


def compile_udf(udf, type_signature):
    """Compile ``udf`` with `numba`

    Compile a python callable function ``udf`` with
    `numba.cuda.compile_ptx_for_current_device(device=True)` using
    ``type_signature`` into CUDA PTX together with the generated output type.

    The output is expected to be passed to the PTX parser in `libcudf`
    to generate a CUDA device function to be inlined into CUDA kernels,
    compiled at runtime and launched.

    Parameters
    ----------
    udf:
      a python callable function

    type_signature:
      a tuple that specifies types of each of the input parameters of ``udf``.
      The types should be one in `numba.types` and could be converted from
      numpy types with `numba.numpy_support.from_dtype(...)`.

    Returns
    -------
    ptx_code:
      The compiled CUDA PTX

    output_type:
      An numpy type

    """
    import cudf.core.udf

    key = make_cache_key(udf, type_signature)
    res = _udf_code_cache.get(key)
    if res:
        return res

    # We haven't compiled a function like this before, so need to fall back to
    # compilation with Numba
    ptx_code, return_type = cuda.compile_ptx_for_current_device(
        udf, type_signature, device=True
    )
    if not isinstance(return_type, cudf.core.udf.masked_typing.MaskedType):
        output_type = numpy_support.as_dtype(return_type).type
    else:
        output_type = return_type

    # Populate the cache for this function
    res = (ptx_code, output_type)
    _udf_code_cache[key] = res

    return res
