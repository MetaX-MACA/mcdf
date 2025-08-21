# build ut with mcdf deb package.  

This folder is used to build ut testcase. Instead of build from source, this folder use mcdf deb package to build. 

## prepare base enviromment for mcdf

You have to prepare the base environment for your runtime. same with mcdf test environment. 
Some addition step after mcdf test environment is ok
1. install libarrow version 10.0 and config right so and include dir
2. get rmmx source code. and copy "cp -r rmmx/include/rmm ./src" 
3. install spdlog to the folder your compiler will find, or copy to ./src
4. you need cxx-compiler=1.3.0 workaround for a spdlog bug.

For some os such as centos, the libstdc++ shipped with os is older than gcc9.5. in order to fix some sysbol lookup problem. you need link explcit libstdc++.so of gcc9.5
gcc9 should install to /usr/bin instead of /usr/local/bin
```
export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=${MACA_PATH}/mxgpu_llvm/bin
export PATH=${MACA_PATH}/bin:${MACA_CLANG_PATH}:${PATH}
export LD_LIBRARY_PATH=${MACA_PATH}/lib:${LD_LIBRARY_PATH}

export CUDA_PATH=${MACA_PATH}/tools/cu-bridge
export PATH=${MACA_PATH}/tools/cu-bridge/bin:$PATH

export CC=/opt/maca/tools/cu-bridge/bin/cucc
export CXX=/opt/maca/tools/cu-bridge/bin/cucc

export LDFLAGS=-L/path/to/conda/libstdc++/lib  # add link search path
export CUCC_PATH=/opt/maca/tools/cu-bridge # set cucc path
```

Check this folder, you have CMakeLists.txt, prepare_env.sh, build.sh, README.md. 

## config pkg location in CMakeLists  

Change **list(APPEND CMAKE_PREFIX_PATH /path/to/cudf/pkg/)**  to your real mcdf pkg location. If you use default install, package will be install at /opt/mxmap/lib /opt/mxmap/include. You just need set CMAKE_PREFIX_PATH to /opt/mxmap/

## prepare some header file from mcdf source. 

Some use case need more header file other than mcdf package include file. so you need prepare this file. 
```
./prepare_env.sh 
```
You will get **src** and **tests** folder after running this script. 

## build ut 

```
./build.sh 
```
you will get a build folder. UT case is in ./build/gtests/

