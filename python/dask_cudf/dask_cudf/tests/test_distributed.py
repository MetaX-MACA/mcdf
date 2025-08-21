# Copyright (c) 2020-2022, NVIDIA CORPORATION.

import numbax.cuda
import pytest
import random
import cupy as cp
import numpy as np
import pandas as pd
from functools import partial

import dask
from dask import dataframe as dd
from dask.distributed import Client
from dask.delayed import delayed
from distributed.utils_test import cleanup, loop, loop_in_thread  # noqa: F401

import cudf
from cudf.testing._utils import assert_eq

import dask_cudf

dask_cuda = pytest.importorskip("dask_cuda")

_reducers = ["sum", "count", "mean", "var", "std", "min", "max"]


def _get_reduce_fn(name):
    def wrapped(series):
        fn = getattr(series, name)
        return fn()

    return wrapped


def get_gpus_count():
    return len(numbax.cuda.gpus)


def more_than_two_gpus():
    ngpus = len(numbax.cuda.gpus)
    return ngpus >= 2


def assert_frame_equal_by_index_group(expect, got):
    assert sorted(expect.columns) == sorted(got.columns)
    assert sorted(set(got.index)) == sorted(set(expect.index))
    # Note the set_index sort is not stable,
    unique_values = sorted(set(got.index))
    for iv in unique_values:
        sr_expect = expect.loc[[iv]]
        sr_got = got.loc[[iv]]

        for k in expect.columns:
            # Sort each column before we compare them
            sorted_expect = sr_expect.sort_values(k)[k]
            sorted_got = sr_got.sort_values(k)[k]
            np.testing.assert_array_equal(sorted_expect, sorted_got)


@delayed
def load_data(nelem, ident):
    df = cudf.DataFrame()
    df["x"] = np.arange(nelem)
    df["ident"] = np.asarray([ident] * nelem)
    return df


@pytest.mark.parametrize("delayed", [True, False])
def test_basic(loop, delayed):  # noqa: F811
    with dask_cuda.LocalCUDACluster(loop=loop) as cluster:
        with Client(cluster):
            pdf = dask.datasets.timeseries(dtypes={"x": int}).reset_index()
            gdf = pdf.map_partitions(cudf.DataFrame.from_pandas)
            if delayed:
                gdf = dd.from_delayed(gdf.to_delayed())
            assert_eq(pdf.head(), gdf.head())


def test_merge():
    # Repro Issue#3366
    with dask_cuda.LocalCUDACluster(n_workers=1) as cluster:
        with Client(cluster):
            r1 = cudf.DataFrame()
            r1["a1"] = range(4)
            r1["a2"] = range(4, 8)
            r1["a3"] = range(4)

            r2 = cudf.DataFrame()
            r2["b0"] = range(4)
            r2["b1"] = range(4)
            r2["b1"] = r2.b1.astype("str")

            d1 = dask_cudf.from_cudf(r1, 2)
            d2 = dask_cudf.from_cudf(r2, 2)

            res = d1.merge(d2, left_on=["a3"], right_on=["b0"])
            assert len(res) == 4


@pytest.mark.skipif(
    not more_than_two_gpus(), reason="Machine does not have more than two GPUs"
)
def test_ucx_seriesgroupby():
    pytest.importorskip("ucp")

    # Repro Issue#3913
    with dask_cuda.LocalCUDACluster(n_workers=2, protocol="ucx") as cluster:
        with Client(cluster):
            df = cudf.DataFrame({"a": [1, 2, 3, 4], "b": [5, 1, 2, 5]})
            dask_df = dask_cudf.from_cudf(df, npartitions=2)
            dask_df_g = dask_df.groupby(["a"]).b.sum().compute()

            assert dask_df_g.name == "b"


def test_str_series_roundtrip():
    with dask_cuda.LocalCUDACluster(n_workers=1) as cluster:
        with Client(cluster):
            expected = cudf.Series(["hi", "hello", None])
            dask_series = dask_cudf.from_cudf(expected, npartitions=2)

            actual = dask_series.compute()
            assert_eq(actual, expected)


def test_head_on_localCUDAcluster():
    with dask_cuda.LocalCUDACluster(n_workers=get_gpus_count()) as cluster:
        with Client(cluster):
            np.random.seed(0)
            df = pd.DataFrame(
                {
                    "x": np.random.randint(0, 5, size=100),
                    "y": np.random.normal(size=100),
                }
            )
            gdf = cudf.DataFrame.from_pandas(df)
            dgf = dd.from_pandas(gdf, npartitions=2)

            dd.assert_eq(dgf.head(), df.head())


@pytest.mark.parametrize("nelem", [10, 200, 1333])
def test_setindex_on_localCUDAcluster(nelem):
    with dask_cuda.LocalCUDACluster(n_workers=get_gpus_count()) as cluster:
        with Client(cluster):
            np.random.seed(0)
            df = pd.DataFrame(
                {
                    "x": 100 + np.random.randint(0, nelem // 2, size=nelem),
                    "y": np.random.normal(size=nelem),
                }
            )
            expect = df.set_index("x").sort_index()

            dgf = dd.from_pandas(cudf.DataFrame.from_pandas(df), npartitions=4)
            res = dgf.set_index("x")  # sort by default
            got = res.compute().to_pandas()

            assert_frame_equal_by_index_group(expect, got)


def test_drop_on_localCUDAcluster():
    with dask_cuda.LocalCUDACluster(n_workers=get_gpus_count()) as cluster:
        with Client(cluster):
            pdf = pd.DataFrame(
                {"x": [1, 2, 3, 4, 5, 6], "y": [11.0, 12.0, 13.0, 14.0, 15.0, 16.0]}
            )
            gdf = cudf.from_pandas(pdf)
            gddf = dd.from_pandas(gdf, npartitions=3)
            gdf2 = gdf.drop(columns="x")
            gddf2 = gddf.drop(columns="x").compute()

            dd.assert_eq(gdf2, gddf2)


def test_groupby_on_localCUDAcluster():
    with dask_cuda.LocalCUDACluster(n_workers=get_gpus_count()) as cluster:
        with Client(cluster):
            df = cudf.DataFrame(
                {
                    "a": [1, 2, 3, 4] * (1024 * 1024 * 10), 
                    "b": [5, 1, 2, 5] * (1024 * 1024 * 10)
                }
            )
            dask_df = dask_cudf.from_cudf(df, npartitions=4)
            dask_df_g = dask_df.groupby(["a"]).b.sum().compute()

            assert dask_df_g[1] == 52428800
            assert dask_df_g[2] == 10485760
            assert dask_df_g[3] == 20971520
            assert dask_df_g[4] == 52428800


@pytest.mark.parametrize("left_nrows", [100])
@pytest.mark.parametrize("right_nrows", [100])
@pytest.mark.parametrize("left_nkeys", [4, 5])
@pytest.mark.parametrize("right_nkeys", [4, 5])
def test_join_on_localCUDAcluster(left_nrows, right_nrows, left_nkeys, right_nkeys):
    with dask_cuda.LocalCUDACluster(n_workers=get_gpus_count()) as cluster:
        with Client(cluster):
            chunksize = 50
            np.random.seed(0)

            # cuDF
            left = cudf.DataFrame(
                {
                    "x": np.random.randint(0, left_nkeys, size=left_nrows),
                    "a": np.arange(left_nrows),
                }
            )
            right = cudf.DataFrame(
                {
                    "x": np.random.randint(0, right_nkeys, size=right_nrows),
                    "a": 1000 * np.arange(right_nrows),
                }
            )

            expect = left.set_index("x").join(
                right.set_index("x"), how="inner", sort=True, lsuffix="l", rsuffix="r"
            )
            expect = expect.to_pandas()

            # dask_cudf
            left = dask_cudf.from_cudf(left, chunksize=chunksize)
            right = dask_cudf.from_cudf(right, chunksize=chunksize)

            joined = left.set_index("x").join(
                right.set_index("x"), how="inner", lsuffix="l", rsuffix="r"
            )
            got = joined.compute().to_pandas()

            if len(got.columns):
                got = got.sort_values(list(got.columns))
                expect = expect.sort_values(list(expect.columns))
            # Check index
            np.testing.assert_array_equal(expect.index.values, got.index.values)
            # Check rows in each groups
            expect_rows = {}
            got_rows = {}

            def gather(df, grows):
                grows[df["x"].values[0]] = (set(df.al), set(df.ar))

            expect.reset_index().groupby("x").apply(partial(gather, grows=expect_rows))
            expect.reset_index().groupby("x").apply(partial(gather, grows=got_rows))

            assert got_rows == expect_rows


@pytest.mark.parametrize("reducer", _reducers)
def test_reduce_on_localCUDAcluster(reducer):
    with dask_cuda.LocalCUDACluster(n_workers=get_gpus_count()) as cluster:
        with Client(cluster):
            reducer = _get_reduce_fn(reducer)
            np.random.seed(0)
            df = pd.DataFrame(
                {
                    "x": np.random.randint(0, 5, size=10),
                    "y": np.random.normal(size=10) + 1,
                }
            )
            gdf = dask_cudf.from_cudf(cudf.DataFrame.from_pandas(df), npartitions=2)
        
            got = reducer(gdf.x)
            exp = reducer(df.x)
            dd.assert_eq(got, exp)


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("by", ["a", "b", "c", "d", ["a", "b"], ["c", "d"]])
@pytest.mark.parametrize("nelem", [500])
@pytest.mark.parametrize("nparts", [10])
def test_sort_on_localCUDAcluster(nelem, nparts, by, ascending):
    with dask_cuda.LocalCUDACluster(n_workers=get_gpus_count()) as cluster:
        with Client(cluster):
            np.random.seed(0)
            df = cudf.DataFrame()

            df["a"] = np.ascontiguousarray(np.arange(nelem)[::-1])
            df["b"] = np.arange(100, nelem + 100)
            df["c"] = df["b"].astype("str")
            df["d"] = df["a"].astype("category")
            ddf = dd.from_pandas(df, npartitions=nparts)

            got = ddf.sort_values(by=by, ascending=ascending)
            expect = df.sort_values(by=by, ascending=ascending)
            dd.assert_eq(got, expect, check_index=False)


def test_delayed_on_localCUDAcluster():
    with dask_cuda.LocalCUDACluster(n_workers=get_gpus_count()) as cluster:
        with Client(cluster):
            delays = [load_data(10 * i, i) for i in range(1, 3)]
            out = dask_cudf.from_delayed(delays)
            res = out.compute()
            assert isinstance(res, cudf.DataFrame)
