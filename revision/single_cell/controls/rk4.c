// Each row is one fixed cell, columns index impulses. The only changed inputs are
// next and prev, the periodic lattice neighbors. BLAS uses a fixed cell order.
// This avoids changing any graph arithmetic when permuting a lattice.
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
int solve(int n, int m, double eps, const double *L, const int *prev, const int *next, double *trace) {
  const int nn=n*n;
  const double dt=0.001;
  double *work=calloc(6*nn,sizeof(double));
  if (!work) return -9999;
  double *U=work,*W=U+nn,*V=W+nn,*G=V+nn,*sum=G+nn;
  for(int i=0;i<n;i++) U[i*n+i]=trace[i]=1;
  for(int t=1;t<=m;t++){
    for(int s=0;s<4;s++){
      double *X=s==0?U:(s==2?V:W);
      double *Y=(s==1?V:(s==3?U:W));
      cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,n,n,1,L,n,X,n,0,G,n);
      const double a=(s==2?1.0:.5)*dt;
      for(int i=0;i<n;i++){
        const double *restrict xp=X+next[i]*n, *restrict xm=X+prev[i]*n, *restrict x=X+i*n;
        const double *restrict g=G+i*n;
        double *restrict z=sum+i*n;
        const int o=i*n;
        for(int j=0;j<n;j++){
          double k= -x[j]*((xp[j]-xm[j])*0.5) + 0.001*(xp[j]-2*x[j]+xm[j]) - eps*g[j];
          if(s<3){
            z[j]=s==0 ? k : z[j]+2*k;
            Y[o+j]=U[o+j]+a*k;
          }else Y[o+j]=U[o+j]+(dt/6.0)*(z[j]+k);
        }
      }
    }
    int ok=1,allnan=1;
    for(int i=0;i<n;i++){
      double x=trace[t*n+i]=U[i*n+i];
      if(!(x<=0.1)) ok=0;
      if(!isnan(x)) allnan=0;
    }
    if(ok||allnan||t==m){
      free(work);
      return allnan?-t:t;
    }
  }
  free(work);return 0;
}
