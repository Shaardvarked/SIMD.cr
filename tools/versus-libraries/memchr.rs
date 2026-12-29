// C names for the memchr crate, so that Crystal can call it.
unsafe fn bytes<'a>(p: *const u8, n: usize) -> &'a [u8] { std::slice::from_raw_parts(p, n) }
fn at(r: Option<usize>) -> isize { match r { Some(i) => i as isize, None => -1 } }
#[no_mangle] pub unsafe extern "C" fn rust_memchr(p: *const u8, n: usize, a: u8) -> isize { at(memchr::memchr(a, bytes(p, n))) }
#[no_mangle] pub unsafe extern "C" fn rust_memchr2(p: *const u8, n: usize, a: u8, b: u8) -> isize { at(memchr::memchr2(a, b, bytes(p, n))) }
#[no_mangle] pub unsafe extern "C" fn rust_memchr3(p: *const u8, n: usize, a: u8, b: u8, c: u8) -> isize { at(memchr::memchr3(a, b, c, bytes(p, n))) }
#[no_mangle] pub unsafe extern "C" fn rust_memrchr(p: *const u8, n: usize, a: u8) -> isize { at(memchr::memrchr(a, bytes(p, n))) }
#[no_mangle] pub unsafe extern "C" fn rust_count(p: *const u8, n: usize, a: u8) -> isize { memchr::memchr_iter(a, bytes(p, n)).count() as isize }
