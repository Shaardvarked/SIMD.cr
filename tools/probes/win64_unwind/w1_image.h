#pragma once
// Shared by the two test-only observers linked to Crystal.
static const unsigned char *base;
static const IMAGE_NT_HEADERS64 *nt;

static int image_matches(const char *expected) {
    static WCHAR path[32768];
    unsigned char block[4096], hash[32];
    DWORD count = GetModuleFileNameW(NULL, path, 32768);
    if (!count || count >= 32768 || strlen(expected) != 64) return 0;
    HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) return 0;
    BCRYPT_ALG_HANDLE provider = NULL;
    BCRYPT_HASH_HANDLE state = NULL;
    int ok = 0;
    if (BCryptOpenAlgorithmProvider(&provider, BCRYPT_SHA256_ALGORITHM, NULL, 0) ||
        BCryptCreateHash(provider, &state, NULL, 0, NULL, 0, 0)) goto cleanup;
    do {
        if (!ReadFile(file, block, sizeof block, &count, NULL)) goto cleanup;
        if (count && BCryptHashData(state, block, count, 0)) goto cleanup;
    } while (count);
    if (BCryptFinishHash(state, hash, sizeof hash, 0)) goto cleanup;
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof hash; ++i)
        if (hex[hash[i] >> 4] != expected[i * 2] ||
            hex[hash[i] & 15] != expected[i * 2 + 1]) goto cleanup;
    ok = 1;
cleanup:
    if (state) BCryptDestroyHash(state);
    if (provider) BCryptCloseAlgorithmProvider(provider, 0);
    CloseHandle(file);
    return ok;
}

static int contains(unsigned rva, unsigned len, int executable) {
    unsigned size = nt->OptionalHeader.SizeOfImage;
    if (!len || rva >= size || len > size - rva) return 0;
    const IMAGE_SECTION_HEADER *s = IMAGE_FIRST_SECTION(nt);
    for (unsigned i = 0; i < nt->FileHeader.NumberOfSections; ++i, ++s) {
        if (rva < s->VirtualAddress) continue;
        unsigned offset = rva - s->VirtualAddress;
        if (offset >= s->Misc.VirtualSize || len > s->Misc.VirtualSize - offset) continue;
        DWORD flags = s->Characteristics;
        return (flags & IMAGE_SCN_MEM_READ) && !(flags & (IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_DISCARDABLE)) &&
               (!!(flags & IMAGE_SCN_MEM_EXECUTE) == executable);
    }
    return 0;
}
