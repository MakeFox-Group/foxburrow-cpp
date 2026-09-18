#pragma once
#include <ATen/Parallel.h>
#include <dlfcn.h>
#include <stdexcept>

namespace foxburrow {
// Control only this preparation task; never mutate ATen global thread settings.
struct CpuPreparationThreadScope {
    struct Runtime {
        using Get = int (*)();
        using Set = void (*)(int);
        using Local = int (*)(int);
        Get omp_get = reinterpret_cast<Get>(dlsym(RTLD_DEFAULT, "omp_get_max_threads"));
        Set omp_set = reinterpret_cast<Set>(dlsym(RTLD_DEFAULT, "omp_set_num_threads"));
        Local mkl_local = reinterpret_cast<Local>(dlsym(RTLD_DEFAULT, "MKL_Set_Num_Threads_Local"));
        Runtime() {
            if (!omp_get || !omp_set || !mkl_local)
                throw std::runtime_error("CPU preparation requires thread-local OpenMP and MKL controls");
        }
    };
    static const Runtime& runtime() { static const Runtime value; return value; }
    const Runtime& api = runtime();
    int previous_omp = 0;
    int previous_mkl = 0;
    CpuPreparationThreadScope() {
        // Complete ATen's first-use initialization before installing the local
        // limits, or its lazy initialization can overwrite them mid-operation.
        (void)at::get_num_threads();
        previous_omp = api.omp_get();
        previous_mkl = api.mkl_local(1);
        api.omp_set(1);
        if (at::get_num_threads() != 1) {
            api.omp_set(previous_omp);
            api.mkl_local(previous_mkl);
            throw std::runtime_error("CPU preparation thread limit did not reach the active ATen runtime");
        }
    }
    ~CpuPreparationThreadScope() {
        api.omp_set(previous_omp);
        api.mkl_local(previous_mkl);
    }
    CpuPreparationThreadScope(const CpuPreparationThreadScope&) = delete;
    CpuPreparationThreadScope& operator=(const CpuPreparationThreadScope&) = delete;
};
}
