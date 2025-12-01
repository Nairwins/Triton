#include <iostream>
#include <math.h>
#include <chrono>

void add(int n, float *a, float *b) {
    for (int i=0; i<n; i++) {
        a[i] += b[i]; 
    }
}

int main() {
    int N = 1<<20;

    float *x= new float[N];
    float *y = new float[N];

    for (int i=0; i<N; i++) {
        x[i] = 1.0f;
        y[i] = 2.0f;
    }

    auto start = std::chrono::high_resolution_clock::now();

    add(N,x,y);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    std::cout << "Time taken: " << duration.count() << " ms\n";

    delete [] x;
    delete [] y;

    return 0;
}
