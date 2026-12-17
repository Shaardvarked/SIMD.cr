/* Both endpoints echo the preassigned launch and the actual process identity. */
#pragma once
static int w4_identify_child(uint32_t endpoint) {
    const char *challenge = getenv("W4_BASELINE_LAUNCH");
    struct {
        DWORD pid, endpoint;
        FILETIME creation;
        uintptr_t origin;
        char token[64];
    } reply;
    FILETIME finish, kernel, user;
    _Static_assert(sizeof reply == 88, "baseline identity extent");
    if (!challenge || strlen(challenge) != 64 ||
        !GetProcessTimes(GetCurrentProcess(), &reply.creation, &finish, &kernel, &user))
        return 0;
    reply.pid = GetCurrentProcessId();
    reply.endpoint = endpoint;
    reply.origin = (uintptr_t)GetModuleHandleW(NULL);
    memcpy(reply.token, challenge, sizeof reply.token);
    return reply.origin && _setmode(1, _O_BINARY) >= 0 &&
           _write(1, &reply, sizeof reply) == sizeof reply;
}
