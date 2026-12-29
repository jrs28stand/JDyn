/* Stands in for Dynare's mex/sources/ms-sbvar/modify_for_mex.h when the programs are built without MATLAB or Octave: the memory functions
   of the MEX API become those of the C library, and an error ends the process instead of throwing into the MEX gateway. */
#ifndef MODIFY_FOR_MEX_H
#define MODIFY_FOR_MEX_H

#include <stdlib.h>

#include <dynblas.h>
#include <dynlapack.h>

#ifdef __cplusplus
extern "C" {
# define JDYN_NORETURN [[noreturn]]
#else
# define JDYN_NORETURN _Noreturn
#endif

/* like mxMalloc, mxCalloc and mxRealloc these never return after a failed allocation */
void* jdyn_malloc(size_t n);
void* jdyn_calloc(size_t n, size_t size);
void* jdyn_realloc(void* p, size_t n);
JDYN_NORETURN void msExit(int status);

#ifdef __cplusplus
}
#endif

#define dw_malloc jdyn_malloc
#define dw_calloc jdyn_calloc
#define dw_realloc jdyn_realloc
#define dw_free free
#define dw_exit msExit
#define OCTAVE_QUIT ((void)0)

#endif
