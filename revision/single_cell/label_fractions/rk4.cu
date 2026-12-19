// Original periodic Burgers system, tunable epsilon. Each impulse is one row,
// each cell one column (column-major), p is the padded leading dimension.
// Use double for states, degree term, RK4 and saved traces. Only off-diagonal
// neighbor sums use FP32 SGEMM (no TF32). X is also kept in FP32 for SGEMM.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#define CHECK(call) do { int err=(int)(call); if(err){fprintf(stderr,"%s line %d error %d\n",#call,__LINE__,err);return -1;} }while(0)

template<int S>
__global__ void step(int n, int p, const double *degree, double *u, const double *x,
                     double *y, double *sum, const float *g, float *xf, double *diag,double eps){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p*n) return;
    const int j=i/p;
    double a=x[i], b=x[j==0?i+(n-1)*p:i-p], c=x[j==n-1?i-(n-1)*p:i+p];
    double k=-a*(0.5*(c-b))+0.001*(c-2*a+b)+eps*(double(g[i])-degree[j]*a);
    double value;
    if(S<3){
        sum[i]=(S==0?k:sum[i]+2*k);
        value=u[i]+(S==2?0.001:0.0005)*k;
    }else{
        value=u[i]+(0.001/6.0)*(sum[i]+k);
        if(i==j*(p+1)) diag[j]=value;
    }
    y[i]=value;
    xf[i]=float(value);
}

extern "C" int solve(int n,int steps,const float *adj,const double *deg,double *trace,double eps){
    const int p=(n+31)/32*32;
    const int size=p*n, blocks=(size+255)/256;
    double *u,*w,*v,*sum,*out,*degree;
    float *xf,*g,*A;
    cublasHandle_t h;
    CHECK(cublasCreate(&h));
    CHECK(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));
    CHECK(cudaMalloc(&u,size*sizeof(double)));
    CHECK(cudaMalloc(&w,size*sizeof(double)));
    CHECK(cudaMalloc(&v,size*sizeof(double)));
    CHECK(cudaMalloc(&sum,size*sizeof(double)));
    CHECK(cudaMalloc(&degree,n*sizeof(double)));
    CHECK(cudaMalloc(&out,n*steps*sizeof(double)));
    CHECK(cudaMalloc(&xf,size*sizeof(float)));
    CHECK(cudaMalloc(&g,size*sizeof(float)));
    CHECK(cudaMalloc(&A,size*sizeof(float)));
    CHECK(cudaMemcpy(degree,deg,n*sizeof(double),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy2D(A,p*sizeof(float),adj,n*sizeof(float),n*sizeof(float),n,cudaMemcpyHostToDevice));
    double *init=(double*)calloc(size,sizeof(double));
    float *init_f=(float*)calloc(size,sizeof(float));
    for(int i=0;i<n;i++){init[i*(p+1)]=1.;init_f[i*(p+1)]=1.f;trace[i]=1.;}
    CHECK(cudaMemcpy(u,init,size*sizeof(double),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(xf,init_f,size*sizeof(float),cudaMemcpyHostToDevice));
    free(init);free(init_f);
    const float alpha=1.f,beta=0.f;
    int finish=steps, last=0;
    for(int t=1;t<=steps;t++){
#define RK(s,x,y) CHECK(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,p,n,n,&alpha,xf,p,A,p,&beta,g,p)); step<s><<<blocks,256>>>(n,p,degree,u,x,y,sum,g,xf,out+(t-1)*n,eps);
        RK(0,u,w)
        RK(1,w,v)
        RK(2,v,w)
        RK(3,w,u)
#undef RK
        if(t%32==0||t==steps){
            CHECK(cudaMemcpy(trace+(last+1)*n,out+last*n,(t-last)*n*sizeof(double),cudaMemcpyDeviceToHost));
            for(int t0=last+1;t0<=t;t0++){
                bool allnan=true;
                for(int j=0;j<n;j++) if(!isnan(trace[t0*n+j])){allnan=false;break;}
                if(allnan){ finish=-t0;break; }
                bool done=true;
                for(int j=0;j<n;j++) if(!(trace[t0*n+j]<=0.1)){done=false;break;}
                if(done){finish=t0;break;}
            }
            if(finish!=steps) break;
            last=t;
        }
    }
    cudaFree(u);cudaFree(w);cudaFree(v);cudaFree(sum);cudaFree(degree);cudaFree(out);
    cudaFree(xf);cudaFree(g);cudaFree(A);
    cublasDestroy(h);
    return finish;
}
