#!/bin/sh
set -eu
cd "$(dirname "$0")"
CXX=${CXX:-g++}
FLAGS='-O3 -std=c++23 -mavx2 -mfma -ffp-contract=off -fPIC -shared'
$CXX $FLAGS vendor/native.cpp -o vendor/libbpcn_native.so
$CXX $FLAGS vendor/train.cpp -o vendor/libbpcn_train.so
$CXX $FLAGS vendor/native512.cpp -o vendor/libbpcn_native512.so
$CXX $FLAGS native_merge.cpp -o libsvyaz.so
$CXX $FLAGS native_address.cpp -o libsvyaz_address.so
$CXX $FLAGS fact_store.cpp -o libfacts.so
