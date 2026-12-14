// Exercise the exported Crystal public wrappers with runtime inputs. The
// last element of each read-only input abuts a Windows guard boundary.
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <xmmintrin.h>

#define ROOTS(X) \
 X(0, hamming_bits, uint8_t, uint64_t) \
 X(1, hamming_bytes, uint8_t, uint64_t) \
 X(2, jaccard_bits, uint8_t, double) \
 X(3, tanimoto_distance_bits, uint8_t, double) \
 X(4, hamming_bits_u64, uint64_t, uint64_t) \
 X(5, jaccard_bits_u64, uint64_t, double) \
 X(6, tanimoto_distance_bits_u64, uint64_t, double) \
 X(7, dot_f32, float, float) \
 X(8, dot_f64, double, double) \
 X(9, l2_squared_f32, float, float) \
 X(10, l2_squared_f64, double, double) \
 X(11, l2_f32, float, float) \
 X(12, l2_f64, double, double) \
 X(13, cosine_similarity_f32, float, double) \
 X(14, cosine_similarity_f64, double, double) \
 X(15, cosine_distance_f32, float, double) \
 X(16, cosine_distance_f64, double, double)
#define DECL(k, name, type, ret) extern ret probe_##name(type*,type*,int,int);
ROOTS(DECL)

#ifdef W2_WITNESS
volatile uint32_t w2_vector_hit;
#endif

enum { ROOM=65536 };
static unsigned char *guarded(void) {
    unsigned char *p=VirtualAlloc(NULL,ROOM*2,MEM_RESERVE,PAGE_NOACCESS);
    if (!p || VirtualAlloc(p,ROOM,MEM_COMMIT,PAGE_READWRITE)!=p) return NULL;
    return p+ROOM;
}

static int protect(unsigned char *a, unsigned char *b, DWORD mode) {
    DWORD old;
    return VirtualProtect(a-ROOM,ROOM,mode,&old) && VirtualProtect(b-ROOM,ROOM,mode,&old);
}

int w1c_public(uint64_t hardware,uint64_t features,int traced) {
    printf("W1CP1 %llu %llu %d %u\n",(unsigned long long)hardware,
           (unsigned long long)features,traced,_mm_getcsr() & 0x6000u);
    unsigned char *x=guarded(),*y=guarded();
    if (!x || !y) return 11;
    unsigned id,k,backend,n,special;
    int count=0;
    while (scanf("%u %u %u %u %u",&id,&k,&backend,&n,&special)==5) {
        if (k>=17 || backend>6 || backend==4 || n>8192 || special>4 ||
            ((special==1 || special==2) && (k!=7 || n!=24))) return 12;
        if (!protect(x,y,PAGE_READWRITE)) return 13;
        unsigned width=k<4?1:k<7?8:k%2?4:8;
        unsigned char *a=x-width*n,*b=y-width*n;
        if (k<7) {
            memset(a,special?0:15,width*n);
            memset(b,special?0:51,width*n);
        } else {
            for (unsigned j=0;j<n;++j) {
                if (width==4) {
                    ((float*)a)[j]=special?0:1;
                    ((float*)b)[j]=special?0:2;
                } else {
                    ((double*)a)[j]=special?0:1;
                    ((double*)b)[j]=special?0:2;
                }
            }
            if (special==1) {
                float *u=(float*)a,*v=(float*)b;
                u[0]=1; v[0]=-(1+0x1p-11f);
                u[16]=v[16]=1+0x1p-12f;
            }
            if (special==2) {
                float *u=(float*)a;
                for (unsigned j=0;j<n;++j) ((float*)b)[j]=1;
                u[0]=0x1p27f; u[1]=1; u[8]=-0x1p27f; u[16]=2;
            }
            if (special==4 && n) {
                if (width==4) ((float*)a)[0]=NAN;
                else ((double*)a)[0]=NAN;
            }
        }
        if (!protect(x,y,PAGE_READONLY)) return 14;
        if (traced) { fprintf(stderr,"event %u\n",id); fflush(stderr); }
        uint64_t bits=0;
#ifdef W2_WITNESS
        w2_vector_hit=0;
#endif
        switch (k) {
#define CALL(i, name, type, ret) case i: { \
    ret result=probe_##name((type*)a,(type*)b,(int)n,(int)backend); \
    memcpy(&bits,&result,sizeof result); break; }
        ROOTS(CALL)
        }
#ifdef W2_WITNESS
        printf("%u %u %u %u %u %016llx %u\n",id,k,backend,n,special,(unsigned long long)bits,w2_vector_hit);
#else
        printf("%u %u %u %u %u %016llx\n",id,k,backend,n,special,(unsigned long long)bits);
#endif
        ++count;
    }
    if (ferror(stdin) || !feof(stdin)) return 15;
    printf("done %d\n",count);
    if (!VirtualFree(x-ROOM,0,MEM_RELEASE) || !VirtualFree(y-ROOM,0,MEM_RELEASE)) return 16;
    return 0;
}
