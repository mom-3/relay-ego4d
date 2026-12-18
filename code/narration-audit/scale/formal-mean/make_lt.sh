set -eu
L=$(echo env/lib/python*/site-packages/nvidia/cublas)
g++ -std=c++17 -O3 -fPIC -shared tune_lt.cpp -I"$L/include" -I/usr/local/cuda/include -L"$L/lib" -l:libcublasLt.so.12 -o tune_lt.so
