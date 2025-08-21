# Copyright (c) 2018-2023, NVIDIA CORPORATION.

import os

import versioneer
from setuptools import find_packages
from skbuild import setup
from skbuild.command.install import install as _install

mgpu_suffix = os.getenv("MXMAP_PY_WHEEL_SUFFIX", default="")

install_requires = [
    "cachetools",
    "fsspec>=0.6.0",
    "numbax",
    "numpy",
    # "nvtx>=0.2.1",
    "packaging",
    "pandas>=1.0,<1.6.0dev0",
    "protobuf==4.21.*",
    "typing_extensions",
    # Allow floating minor versions for Arrow.
    "pyarrow==10.0.*",
    "rmmx",
    "mcpy",
]

extras_require = {
    "test": [
        "pytest",
        "pytest-benchmark",
        "pytest-xdist",
        "hypothesis",
        "mimesis>=4.1.0",
        "fastavro>=0.22.9",
        "python-snappy>=0.6.0",
        "pyorc",
        "msgpack",
        "transformers==4.24.0",
        "tzdata",
    ]
}

if "MXMAP_PY_WHEEL_VERSIONEER_OVERRIDE" in os.environ:
    orig_get_versions = versioneer.get_versions

    version_override = os.environ["MXMAP_PY_WHEEL_VERSIONEER_OVERRIDE"]

    def get_versions():
        data = orig_get_versions()
        data["version"] = version_override
        return data

    versioneer.get_versions = get_versions


class install(_install):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        parent_sub_commands, self.sub_commands = self.sub_commands[:], []

        for sub_command in parent_sub_commands:
            if sub_command[0] == 'install_data':
                self.sub_commands.append(('install_data', lambda self:False))
            else:
                self.sub_commands.append(sub_command)

cmd_class = {'install': install}
cmd_class.update(versioneer.get_cmdclass())

setup(
    name=f"mcdf{mgpu_suffix}",
    version=versioneer.get_version(),
    # version=23.02,
    description="mcdf - GPU Dataframe",
    # url="xxx",
    author="MGPU Corporation",
    license="Apache 2.0",
    classifiers=[
        "Intended Audience :: Developers",
        "Topic :: Database",
        "Topic :: Scientific/Engineering",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    cmdclass=cmd_class,
    include_package_data=True,
    packages=find_packages(include=["cudf", "cudf.*"]),
    package_data={
        key: ["*.pxd"] for key in find_packages(include=["cudf._lib*"])
    },
    install_requires=install_requires,
    extras_require=extras_require,
    zip_safe=False,
)
