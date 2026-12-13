// Inspect existing code in this executable. No test executes AVX instructions.
// The driver derives each context from the object's instructions and checks
// the linked bytes again here. Windows independently interprets the image.
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern void ANCHOR(void);
extern void framed_control(void);
extern void leaf_control(void);

enum { NREG = 18, ROOM = 2048 };

static void *regptr(CONTEXT *c, int i) {
    DWORD64 *gp[] = {&c->Rbx, &c->Rbp, &c->Rsi, &c->Rdi,
                     &c->R12, &c->R13, &c->R14, &c->R15};
    return i < 8 ? (void *)gp[i] : (void *)&c->FltSave.XmmRegisters[i - 2];
}

static unsigned char *image;
static size_t image_size;

static int check(uintptr_t start, unsigned pc, int leaf, int depth,
                 const int *slots, unsigned pending, const char *bytes,
                 int wrong_caller) {
    // A synthetic frame with space on both sides, including shadow space.
    // At function entry, the return address is eight bytes off alignment.
    _Alignas(16) unsigned char space[2 * ROOM];
    unsigned char *entry = space + ROOM + 8;
    memset(space, 0xCC, sizeof(space));
    CONTEXT caller = {0}, current = {0};
    caller.Rip = (DWORD64)&leaf_control;
    caller.Rsp = (DWORD64)(entry + 8);
    memcpy(entry, &caller.Rip, 8);
    if (depth < 0 || depth > ROOM / 2 || start < (uintptr_t)image ||
        start - (uintptr_t)image + pc + 16 >= image_size)
        return -1;
    current.ContextFlags = CONTEXT_FULL;
    current.Rsp = (DWORD64)(entry - depth);
    current.Rip = start + pc;
    for (int i = 0; i < NREG; ++i) {
        int len = i < 8 ? 8 : 16;
        memset(regptr(&caller, i), 0x20 + i, len);
        if (slots[i]) {
            if (slots[i] < len || slots[i] > ROOM / 2) return -2;
            memcpy(entry - slots[i], regptr(&caller, i), len);
        }
        if (pending & (1u << i)) {
            if (!slots[i]) return -3;
            memset(regptr(&current, i), 0x80 + i, len);
        } else {
            memcpy(regptr(&current, i), regptr(&caller, i), len);
        }
    }
    for (size_t i = 0; bytes[i]; i += 2) {
        unsigned int value;
        if (!bytes[i+1] || sscanf(bytes + i, "%2x", &value) != 1 ||
            *(const unsigned char *)(current.Rip + i/2) != value)
            return -4;
    }
    DWORD64 base = 0, frame = 0;
    PVOID data = NULL;
    PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(current.Rip, &base, NULL);
    CONTEXT got = current;
    if (leaf) {
        if (fn || depth || pending) return -5;
        memcpy(&got.Rip, entry, 8);
        got.Rsp += 8;
    } else {
        if (!fn || base != (DWORD64)image || base + fn->BeginAddress != start)
            return -6;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, current.Rip, fn,
                         &got, &data, &frame, NULL);
    }
    if (wrong_caller) caller.Rip++;
    int mismatch = (got.Rip != caller.Rip) | ((got.Rsp != caller.Rsp) << 1);
    for (int i = 0; i < NREG; ++i)
        if (memcmp(regptr(&got, i), regptr(&caller, i), i < 8 ? 8 : 16))
            mismatch |= 4 << i;
    static int reported;
    if (mismatch && !wrong_caller && !reported) {
        reported = 1;
        // Report differences from the known caller, independent of ASLR.
        fprintf(stderr, "pc=%u RIP delta=%lld RSP delta=%lld\n", pc,
                (long long)(got.Rip - caller.Rip), (long long)(got.Rsp - caller.Rsp));
        for (int i = 0; i < NREG; ++i) {
            if (!(mismatch & (4 << i))) continue;
            fprintf(stderr, "bit %d expected repeated %02x recovered ", i + 2, 0x20 + i);
            for (int j = 0; j < (i < 8 ? 8 : 16); ++j)
                fprintf(stderr, "%02x", ((unsigned char *)regptr(&got, i))[j]);
            fputc('\n', stderr);
        }
    }
    return mismatch;
}

int check_frames(void) {
    image = (unsigned char *)GetModuleHandleW(NULL);
    IMAGE_NT_HEADERS64 *nt = (IMAGE_NT_HEADERS64 *)(image + ((IMAGE_DOS_HEADER *)image)->e_lfanew);
    image_size = nt->OptionalHeader.SizeOfImage;
    int slots[NREG] = {0};
    slots[2] = 8;
    if (check((uintptr_t)framed_control, 1, 0, 8, slots, 4, "5e", 0) ||
        check((uintptr_t)framed_control, 2, 0, 0, slots, 0, "c3", 0) ||
        check((uintptr_t)framed_control, 1, 0, 8, slots, 4, "5e", 1) != 1)
        return 2;
    slots[2] = 0;
    if (check((uintptr_t)leaf_control, 0, 1, 0, slots, 0, "c3", 0)) return 3;
    long long delta;
    unsigned pc, pending;
    int leaf, depth, count = 0;
    char bytes[32];
    while (scanf("%lld %u %d %d %u %31s", &delta, &pc, &leaf, &depth, &pending, bytes) == 6) {
        for (int i = 0; i < NREG; ++i)
            if (scanf("%d", slots + i) != 1) return 4;
        int result = check((uintptr_t)ANCHOR + delta, pc, leaf, depth, slots, pending, bytes, 0);
        if (result < 0) {
            fprintf(stderr, "invalid test at row %d, error %d\n", count, result);
            return 5;
        }
        printf("%d\n", result);
        ++count;
    }
    return !count;
}
