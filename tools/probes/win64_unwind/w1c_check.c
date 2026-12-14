// Observe caller recovery in this test executable. No measured function runs.
#include <windows.h>
#include <bcrypt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <io.h>
#include <fcntl.h>
#include "w1_image.h"

extern void w1c_leaf(void);
enum { NREG = 18, LIMIT = 8192 };
typedef struct {
    uint64_t id;
    uint32_t start, end, unwind, pdata, pc, depth, dirty, outgoing, perturb, swap;
    uint32_t slot[NREG]; // entry RSP minus address, zero for absent or released
} Request;
typedef struct { uint64_t id; uint32_t first, second; } Answer;
_Static_assert(sizeof(Request)==120 && sizeof(Answer)==16, "protocol layout");

// Independent caller seeds. Compare named fields separately from driver slots.
static void seeds(CONTEXT *expected, unsigned pass) {
    uint64_t salt = pass ? UINT64_C(0x6462626566676869) : UINT64_C(0x3233343536373839);
    expected->Rbx = UINT64_C(0x1011121314151617) ^ salt;
    expected->Rbp = UINT64_C(0x2021222324252627) ^ salt;
    expected->Rsi = UINT64_C(0x3031323334353637) ^ salt;
    expected->Rdi = UINT64_C(0x4041424344454647) ^ salt;
    expected->R12 = UINT64_C(0x5051525354555657) ^ salt;
    expected->R13 = UINT64_C(0x6061626364656667) ^ salt;
    expected->R14 = UINT64_C(0x7071727374757677) ^ salt;
    expected->R15 = UINT64_C(0x8081828384858687) ^ salt;
    for (int n=6; n<=15; ++n) {
        expected->FltSave.XmmRegisters[n].Low = (UINT64_C(0x123456789abcde00)+n) ^ salt;
        expected->FltSave.XmmRegisters[n].High = (UINT64_C(0x9fedcba876543200)+n) ^ salt;
    }
}

static void *physical(CONTEXT *c, unsigned i) {
    DWORD64 *gp[] = {&c->Rbx,&c->Rbp,&c->Rsi,&c->Rdi,&c->R12,&c->R13,&c->R14,&c->R15};
    return i<8 ? (void *)gp[i] : (void *)&c->FltSave.XmmRegisters[i-2];
}

static uint32_t difference(const CONTEXT *a, const CONTEXT *b) {
    uint32_t bits = (a->Rip!=b->Rip) | ((a->Rsp!=b->Rsp)<<1)
        | ((a->Rbx!=b->Rbx)<<2) | ((a->Rbp!=b->Rbp)<<3)
        | ((a->Rsi!=b->Rsi)<<4) | ((a->Rdi!=b->Rdi)<<5)
        | ((a->R12!=b->R12)<<6) | ((a->R13!=b->R13)<<7)
        | ((a->R14!=b->R14)<<8) | ((a->R15!=b->R15)<<9);
    for (int n=6;n<=15;++n)
        if (memcmp(&a->FltSave.XmmRegisters[n], &b->FltSave.XmmRegisters[n],16))
            bits |= 1u<<(n+4);
    return bits;
}

static int observe(const Request *q, unsigned pass, uint32_t *bits, unsigned room) {
    // One serial process. Reinitialize every byte of the bounded working
    // region and all three contexts independently for every observation.
    static _Alignas(16) unsigned char space[2*LIMIT+32];
    static CONTEXT caller, before, after;
    if (!q->id || q->depth>room-128 || q->depth%8 || q->dirty>>18 ||
        q->outgoing>q->depth || (q->outgoing && (q->outgoing<32 || q->outgoing%8)) ||
        q->perturb>>20 || q->swap>1 || q->start>q->pc || q->pc>=q->end ||
        !contains(q->start,q->end-q->start,1)) return 20;
    unsigned char *entry=space+room+8;
    for (unsigned j=0; j<2*room+16; ++j)
        space[j]=(unsigned char)((pass?0x9b:0x27)+j*37+(j>>8));
    memset(&caller,0,sizeof caller);
    caller.ContextFlags=CONTEXT_FULL;
    caller.Rip=(DWORD64)&w1c_leaf;
    caller.Rsp=(DWORD64)(entry+8);
    memcpy(entry,&caller.Rip,8);
    seeds(&caller,pass);
    before=caller;
    before.Rip=(DWORD64)(base+q->pc);
    before.Rsp=(DWORD64)(entry-q->depth);
    for (unsigned i=0;i<NREG;++i) {
        unsigned pos=q->slot[i], len=i<8?8:16;
        if (pos) {
            if (pos<len || pos>q->depth) return 21;
            unsigned src=q->swap && (i==5 || i==6) ? 11-i : i;
            memcpy(entry-pos,physical(&caller,src),len);
        }
        if (q->dirty & (1u<<i)) {
            if (!pos) return 22;
            unsigned char *p=physical(&before,i);
            for (unsigned j=0;j<len;++j) p[j]=(unsigned char)(i*17+j+(pass?0x52:0xad));
        }
    }
    // Only a post-call case has callee-owned arguments.
    for (unsigned i=0;i<q->outgoing;++i)
        (entry-q->depth)[i]=(unsigned char)((pass?0xc6:0x63)^i);
    DWORD64 module=0, frame=0;
    PVOID data=NULL;
    PRUNTIME_FUNCTION f=RtlLookupFunctionEntry(before.Rip,&module,NULL);
    after=before;
    if (q->unwind) {
        if (!f || module!=(DWORD64)base || !contains(q->pdata,12,0) ||
            (const void *)f!=(const void *)(base+q->pdata) || f->BeginAddress!=q->start ||
            f->EndAddress!=q->end || f->UnwindData!=q->unwind ||
            !contains(q->unwind,4,0) || base[q->unwind]!=1 || base[q->unwind+3]!=0) return 23;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER,module,before.Rip,f,&after,&data,&frame,NULL);
    } else {
        if (f || q->depth || q->dirty || q->outgoing || q->pdata) return 24;
        memcpy(&after.Rip,entry,8);
        after.Rsp+=8;
    }
    // Isolated comparator controls, applied after OS recovery.
    if (q->perturb&1) after.Rip^=1;
    if (q->perturb&2) after.Rsp^=8;
    for (unsigned i=0;i<NREG;++i)
        if (q->perturb&(4u<<i)) ((unsigned char *)physical(&after,i))[0]^=1;
    *bits=difference(&after,&caller);
    return 0;
}

static int read_exact(void *dst, size_t size) { return fread(dst,1,size,stdin)==size; }

static int run(int controls) {
    char magic[8], sha[65]={0};
    uint32_t h[3];
    if (!read_exact(magic,8) || memcmp(magic,"W1C00001",8) ||
        !read_exact(sha,64) || !image_matches(sha) || !read_exact(h,sizeof h)) return 10;
    unsigned ranges=h[0], count=h[1], room=h[2];
    if (!ranges || ranges>65536 || !count || count>1000000 || room<256 ||
        room%16 || room>LIMIT) return 11;
    base=(const unsigned char *)GetModuleHandleW(NULL);
    if (!base) return 12;
    nt=(const IMAGE_NT_HEADERS64 *)(base+((const IMAGE_DOS_HEADER *)base)->e_lfanew);
    if (nt->Signature!=IMAGE_NT_SIGNATURE || nt->FileHeader.Machine!=IMAGE_FILE_MACHINE_AMD64 ||
        nt->OptionalHeader.Magic!=IMAGE_NT_OPTIONAL_HDR64_MAGIC) return 12;
    for (unsigned j=0;j<ranges;++j) {
        uint32_t r[3];
        if (!read_exact(r,sizeof r) || r[0]>2 || !contains(r[1],r[2],r[0]==1)) return 13;
        if (r[0]==2) {
            uint64_t target, address;
            if (r[2]!=sizeof target || !read_exact(&target,sizeof target) ||
                target>=nt->OptionalHeader.SizeOfImage) return 13;
            memcpy(&address,base+r[1],sizeof address);
            if (address!=(uintptr_t)(base+target)) return 14;
            continue;
        }
        for (unsigned k=0;k<r[2];) {
            unsigned char buffer[1024];
            unsigned len=r[2]-k>sizeof buffer?sizeof buffer:r[2]-k;
            if (!read_exact(buffer,len) || memcmp(base+r[1]+k,buffer,len)) return 14;
            k+=len;
        }
    }
    if (fwrite(h,1,sizeof h,stdout)!=sizeof h) return 15;
    for (unsigned j=0;j<count;++j) {
        Request q;
        if (!read_exact(&q,sizeof q) || (!controls && (q.perturb || q.swap))) return 16;
        Answer a={q.id,0,0};
        int status=observe(&q,0,&a.first,room);
        if (!status) status=observe(&q,1,&a.second,room);
        if (status) {
            fprintf(stderr,"invalid frame row %u, id %llx, status %d\n",j,(unsigned long long)q.id,status);
            return status;
        }
        if (fwrite(&a,1,sizeof a,stdout)!=sizeof a) return 17;
    }
    return fgetc(stdin)==EOF && !ferror(stdin) && !fflush(stdout) ? 0 : 18;
}

int w1a_start(int argc,char **argv) {
    if (argc!=2 || (strcmp(argv[1],"--check-frames") && strcmp(argv[1],"--check-controls"))) return -1;
    if (getenv("SIMD_TRACE_DISPATCH") || getenv("SIMD_TEST_HIGH_REGISTERS")) exit(30);
    const char *mask=getenv("SIMD_DISABLE_FEATURES");
    if (mask && strcmp(mask,"all")) exit(31);
    if (_setmode(_fileno(stdin),_O_BINARY)<0 || _setmode(_fileno(stdout),_O_BINARY)<0) exit(32);
    exit(run(!strcmp(argv[1],"--check-controls")));
}
