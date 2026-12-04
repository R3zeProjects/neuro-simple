#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "$(uname -m)" in x86_64|amd64) ;; *) echo 'Native backend requires x86-64' >&2; exit 1;; esac
if [ ! -r /proc/cpuinfo ] || ! grep -qw avx2 /proc/cpuinfo || ! grep -qw fma /proc/cpuinfo; then
  echo 'Native backend requires Linux AVX2 + FMA; do not run it on unsupported hardware.' >&2; exit 1
fi
command -v "${CXX:-g++}" >/dev/null
./build.sh
printf '%s\n' 'Native C++23 libraries built.'
