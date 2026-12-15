/* The part of the MATLAB/Octave MEX header that Dynare 7.2's C++ MEX files used by JDyn (gensylv, sparse_hessian_times_B_kronecker_C) and the
   sylv library they link (mex/sources/libkorder/sylv) use. The functions are implemented by jdyn_mex_capi.cc (an in-memory MEX API), under
   Octave's names (the creation functions with the "_interleaved" suffix, as Octave's mex.h maps them). Unlike deps/korder/stub/mex.h, whose
   functions abort, these are real. */
#ifndef JDYN_MEXSHIM_MEX_H
#define JDYN_MEXSHIM_MEX_H
#include <cstddef>
#include <cstdint>

struct mxArray_tag;
typedef struct mxArray_tag mxArray;
typedef size_t mwSize;
typedef size_t mwIndex;
typedef int32_t int32_T;
typedef double mxDouble;
typedef enum { mxREAL = 0, mxCOMPLEX = 1 } mxComplexity;
typedef enum { mxDOUBLE_CLASS = 6, mxINT32_CLASS = 12 } mxClassID;

extern "C"
{
  mxDouble* mxGetDoubles(const mxArray*);
  int32_T* mxGetInt32s(const mxArray*);
  size_t mxGetM(const mxArray*);
  size_t mxGetN(const mxArray*);
  size_t mxGetNumberOfElements(const mxArray*);
  const mwSize* mxGetDimensions(const mxArray*);
  bool mxIsDouble(const mxArray*);
  bool mxIsComplex(const mxArray*);
  bool mxIsSparse(const mxArray*);
  bool mxIsNumeric(const mxArray*);
  bool mxIsScalar(const mxArray*);
  double mxGetScalar(const mxArray*);
  mwIndex* mxGetIr(const mxArray*);
  mwIndex* mxGetJc(const mxArray*);
  mxArray* mxCreateDoubleScalar_interleaved(double);
  mxArray* mxCreateDoubleMatrix_interleaved(mwSize, mwSize, mxComplexity);
  mxArray* mxCreateNumericMatrix_interleaved(mwSize, mwSize, mxClassID, mxComplexity);
  mxArray* mxCreateString(const char*);
  mxArray* mxCreateStructArray_interleaved(mwSize, const mwSize*, int, const char**);
  void mxSetFieldByNumber(mxArray*, mwIndex, int, mxArray*);
  [[noreturn]] void mexErrMsgTxt(const char*);
  void mexPrintf(const char*);
  void mexFunction(int, mxArray**, int, const mxArray**);
}
#define mxCreateDoubleScalar mxCreateDoubleScalar_interleaved
#define mxCreateDoubleMatrix mxCreateDoubleMatrix_interleaved
#define mxCreateNumericMatrix mxCreateNumericMatrix_interleaved
#define mxCreateStructArray mxCreateStructArray_interleaved
#endif
