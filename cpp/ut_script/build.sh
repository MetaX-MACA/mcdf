#!/bin/bash

set -e
PARALLEL_LEVEL=${PARALLEL_LEVEL:=$(nproc)}
PARALLEL_LEVEL=$(( $PARALLEL_LEVEL / 5 * 3))


mkdir -p build/gtests 
cd build 
cmake ../ 
make -j${PARALLEL_LEVEL}
# cmake -S . -B build -j${PARALLEL_LEVEL} 


