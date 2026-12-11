//! Transposition table with lockless concurrent access.
//! 5-slot buckets, cache-line aligned (64 bytes).
//! Parallel arrays, 32-bit XOR key verification, power-of-2 indexing.

use crate::types::*;
use std::sync::atomic::{AtomicU64, AtomicU32, Ordering};

pub const TT_FLAG_NONE: u8 = 0;
pub const TT_FLAG_EXACT: u8 = 1; // PV-node (exact score)
pub const TT_FLAG_LOWER: u8 = 2; // Cut-node (fail-high, score >= beta)
pub const TT_FLAG_UPPER: u8 = 3; // All-node (fail-low, score <= alpha)

const BUCKET_SIZE: usize = 5;

/// Depth from which a TT entry counts as "deep" for the extra checks that are
/// only worth their cost on expensive entries. The search's TT-cutoff
/// child-consistency check (`tt_cutoff_child_disagrees`) has always started
/// at this depth; the wrong-bound decay at the cutoff site and the
/// refused-overwrite decay in `store` reuse the same threshold rather than
/// introducing a second, independently chosen one.
pub const TT_DEEP_ENTRY_DEPTH: i32 = 7;

/// Bit position and mask of the depth field in the packed data word.
const DEPTH_SHIFT: u32 = 48;
const DEPTH_MASK: u64 = 0xFF << DEPTH_SHIFT;

/// The packed data word with its depth field lowered by one ply. Every other
/// field (move, bound, tt_pv, static eval, score, generation) is kept, so the
/// entry keeps its age and its replacement standing changes only through
/// depth.
#[inline(always)]
fn with_depth_decremented(data: u64) -> u64 {
    let d = (unpack_depth(data) - 1).clamp(-128, 127);
    (data & !DEPTH_MASK) | (((d as i8 as u8) as u64) << DEPTH_SHIFT)
}

/// Packed data layout (64 bits):
///   bits  0-15:  best move (16 bits)
///   bits 16-17:  flag (2 bits)
///   bit  18:     tt_pv (1 bit) — was this position a PV node?
///   bits 19-31:  staticEval (13 bits, signed, biased ±4095)
///   bits 32-47:  score (16 bits, signed)
///   bits 48-55:  depth (8 bits, unsigned)
///   bits 56-63:  generation (8 bits)
#[inline(always)]
fn pack_data(best_move: Move, flag: u8, static_eval: i32, score: i32, depth: i32, generation: u8, tt_pv: bool) -> u64 {
    let mv = best_move as u64;
    let f = (flag as u64 & 3) << 16;
    let pv = (tt_pv as u64) << 18;
    // Bias static_eval to unsigned 13-bit: clamp ±4095, add 4096, mask
    let se_clamped = static_eval.clamp(-4095, 4095) as i16;
    let se13 = ((se_clamped as u16).wrapping_add(4096)) & 0x1FFF;
    let se = (se13 as u64) << 19;
    let sc = ((score as i16 as u16) as u64) << 32;
    // Clamp before the i8 narrowing. The depth field is 8 bits signed
    // (-128..127); without the clamp, `depth as i8` WRAPS. This became
    // reachable when ROOT_DEPTH_MAX rose to 120 (960335e): with DEXT_CAP=8
    // the deepest possible search depth is 120+8 = 128, which wrapped to
    // -128 -- turning the single most expensive entry in the search into one
    // that can never satisfy `tt_depth >= depth` and is the bucket's first
    // replacement victim. At DEXT_CAP's SPSA range max (32), overflow would
    // begin at root depth 96. Prior to the cap raise the worst case was
    // 80+32 = 112, inside the field; the raise silently opened the edge.
    let d = ((depth.clamp(-128, 127) as i8 as u8) as u64) << 48;
    let g = (generation as u64) << 56;
    mv | f | pv | se | sc | d | g
}

/// The part of a data word the XOR key covers: the low 32 bits (move,
/// bound, tt_pv, static eval) plus the 16-bit score. A key/data pair from
/// two different writes then only verifies if those fields agree too.
/// Before, only the low 32 bits were covered, so a torn read could pair a
/// valid key with another position's score whenever the two entries had the
/// same move, bound and eval. Depth and generation stay outside the key on
/// purpose: `store` and `decay_slot` lower depth in place with a CAS on the
/// data word alone, which relies on the key still matching afterwards.
#[inline(always)]
fn key_bits(data: u64) -> u32 {
    (data as u32) ^ ((data >> 32) as u16 as u32)
}

#[inline(always)]
fn unpack_move(data: u64) -> Move {
    (data & 0xFFFF) as Move
}

#[inline(always)]
fn unpack_flag(data: u64) -> u8 {
    ((data >> 16) & 3) as u8
}

#[inline(always)]
fn unpack_tt_pv(data: u64) -> bool {
    (data >> 18) & 1 != 0
}

#[inline(always)]
fn unpack_static_eval(data: u64) -> i32 {
    let se13 = ((data >> 19) & 0x1FFF) as u16;
    (se13 as i16 - 4096) as i32
}

#[inline(always)]
fn unpack_score(data: u64) -> i32 {
    ((data >> 32) as i16) as i32
}

#[inline(always)]
fn unpack_depth(data: u64) -> i32 {
    (((data >> 48) & 0xFF) as u8 as i8) as i32
}

#[inline(always)]
fn unpack_generation(data: u64) -> u8 {
    (data >> 56) as u8
}

/// A bucket of 5 slots using parallel arrays.
/// data[5] = 40 bytes, keys[5] = 20 bytes, _pad = 4 bytes → 64 bytes.
/// Uses atomics for lockless Lazy SMP. On x86-64, Relaxed atomics = plain MOV.
#[repr(C, align(64))]
struct TTBucket {
    data: [AtomicU64; BUCKET_SIZE],  // 40 bytes — packed entry data
    keys: [AtomicU32; BUCKET_SIZE],  // 20 bytes — upper32(hash) XOR key_bits(data)
    _pad: [u8; 4],                   // 4 bytes padding to 64
}

impl TTBucket {
    fn new_empty() -> Self {
        TTBucket {
            data: [
                AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
                AtomicU64::new(0), AtomicU64::new(0),
            ],
            keys: [
                AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0),
                AtomicU32::new(0), AtomicU32::new(0),
            ],
            _pad: [0; 4],
        }
    }

    fn clear(&self) {
        // Use Release to pair with the Acquire loads at probe() sites.
        // On x86 store-release is the same instruction as a relaxed store;
        // on aarch64 it inserts a `stlr`. Without this, an aarch64 reader
        // could observe a torn slot (e.g. post-clear `data` with pre-clear
        // `keys`) — the XOR-verification then accepts garbage. clear() is
        // single-threaded today, so this is defensive; it costs nothing and
        // closes the gap if a background clear ever lands.
        for i in 0..BUCKET_SIZE {
            self.data[i].store(0, Ordering::Release);
            self.keys[i].store(0, Ordering::Release);
        }
    }
}

/// 2 MB-aligned bucket array with explicit huge-page preference.
///
/// Three-tier allocation strategy, tried in order:
///
/// 1. **Explicit hugetlb pool** (`mmap(MAP_HUGETLB | MAP_ANONYMOUS)`) —
///    deterministic, bypasses THP/khugepaged. Requires the admin to
///    pre-allocate pages: `sudo sysctl -w vm.nr_hugepages=<N>` (one
///    page per 2 MB of TT to cover). When the pool is configured and
///    has enough free pages, the TT is guaranteed to land on 2 MB
///    physical pages — visible as `Private_Hugetlb` in `/proc/<pid>/smaps`.
///
/// 2. **Aligned heap + MADV_HUGEPAGE + MADV_COLLAPSE** — relies on the
///    kernel's transparent huge-page machinery. Works when THP is
///    functional; opportunistic.
///
/// 3. **Aligned heap + madvise hint only** — last resort; lets
///    khugepaged promote lazily over many scan intervals (or never, on
///    kernels where THP is silently broken — observed on Ubuntu HWE
///    6.8.0-110 with `full_scans` incrementing but `pages_collapsed=0`).
///
/// All three return 2 MB-aligned memory. The sanity test
/// `test_tt_allocation_is_2mb_aligned` pins the alignment invariant so
/// future allocator regressions break the build rather than silently
/// undoing any huge-page win.
///
/// The alignment is load-bearing: a plain `Vec::with_capacity` goes through
/// glibc malloc and yields 16-byte alignment, which makes
/// `madvise(MADV_HUGEPAGE)` a silent no-op and drops the whole table back to
/// 4 KB pages.
#[cfg(target_os = "linux")]
struct AlignedBuckets {
    ptr: std::ptr::NonNull<TTBucket>,
    len: usize,
    /// How the mapping was obtained — determines the Drop path.
    backing: AllocBacking,
}

#[cfg(target_os = "linux")]
enum AllocBacking {
    /// mmap(MAP_HUGETLB): released via munmap.
    Hugetlb { size: usize },
    /// std::alloc: released via dealloc.
    Heap { layout: std::alloc::Layout },
}

#[cfg(target_os = "linux")]
impl AlignedBuckets {
    const HUGE_PAGE: usize = 2 * 1024 * 1024; // 2 MB

    fn new(len: usize) -> Self {
        Self::try_new(len).expect("TT allocation failed for the minimum size")
    }

    /// Fallible constructor — returns None if the OS cannot satisfy the
    /// allocation. `TT::new` uses this to retry at a smaller size instead of
    /// aborting the process mid-game when Hash is set larger than RAM.
    fn try_new(len: usize) -> Option<Self> {
        let bytes = len.checked_mul(std::mem::size_of::<TTBucket>())?;
        // Layout/Hugetlb require size to be a multiple of 2 MB.
        let size = (bytes + Self::HUGE_PAGE - 1) & !(Self::HUGE_PAGE - 1);

        // Tier 1: explicit hugetlb mapping. Guaranteed real huge pages
        // when the pool is configured; fails cleanly otherwise (fall through).
        // Tier 1 only when the whole table fits in the free pool.
        if crate::hugepage::pool_can_fit(size) {
            if let Some(ab) = Self::try_hugetlb(len, size) {
                return Some(ab);
            }
        }

        // Tier 2/3: 2 MB-aligned heap allocation + THP hints.
        Self::try_from_heap_with_thp(len, size)
    }

    fn try_hugetlb(len: usize, size: usize) -> Option<Self> {
        // SAFETY: `mmap` with these flags is well-defined; we check for
        // MAP_FAILED. The returned mapping is owned until munmap.
        unsafe {
            let raw = libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_HUGETLB,
                -1,
                0,
            );
            if raw == libc::MAP_FAILED {
                return None;
            }
            // MAP_ANONYMOUS pages are kernel-zeroed; no memset needed.
            let ptr = std::ptr::NonNull::new(raw as *mut TTBucket)?;
            Some(AlignedBuckets {
                ptr,
                len,
                backing: AllocBacking::Hugetlb { size },
            })
        }
    }

    fn try_from_heap_with_thp(len: usize, size: usize) -> Option<Self> {
        use std::alloc::{alloc_zeroed, Layout};

        let layout = Layout::from_size_align(size, Self::HUGE_PAGE).expect("TT layout");
        // SAFETY: size/align are valid (checked by Layout), allocation is
        // zero-init, we own the returned pointer until Drop.
        let raw = unsafe { alloc_zeroed(layout) };
        // None on OOM (do NOT abort) so the caller can retry at a smaller size.
        let ptr = std::ptr::NonNull::new(raw as *mut TTBucket)?;

        // MADV_HUGEPAGE sets the `hg` VmFlag; MADV_COLLAPSE (kernel 6.1+)
        // synchronously promotes if the kernel is willing. Both return
        // benign errors on older / misbehaving kernels and we accept the
        // 4 KB fallback silently.
        unsafe {
            let raw_ptr = ptr.as_ptr() as *mut libc::c_void;
            libc::madvise(raw_ptr, size, libc::MADV_HUGEPAGE);

            // Force-populate every 4 KB page so MADV_COLLAPSE has
            // something to collapse (alloc_zeroed is logically zero but
            // physical pages don't fault in until written).
            let page = 4 * 1024;
            let mut off = 0usize;
            while off < size {
                std::ptr::write_volatile((raw_ptr as *mut u8).add(off), 0u8);
                off += page;
            }

            // MADV_COLLAPSE = 25 (Linux 6.1+); not in libc we pin.
            const MADV_COLLAPSE: libc::c_int = 25;
            libc::madvise(raw_ptr, size, MADV_COLLAPSE);
        }

        Some(AlignedBuckets {
            ptr,
            len,
            backing: AllocBacking::Heap { layout },
        })
    }

    /// True if this instance is backed by an explicit hugetlb mapping.
    /// Used by the constructor to log which tier served the TT.
    fn is_hugetlb(&self) -> bool {
        matches!(self.backing, AllocBacking::Hugetlb { .. })
    }
}

#[cfg(target_os = "linux")]
impl Drop for AlignedBuckets {
    fn drop(&mut self) {
        // SAFETY: `backing` records exactly how `ptr` was obtained; we
        // match it with the correct deallocator. TTBucket is atomic-only
        // so has no meaningful Drop.
        unsafe {
            match self.backing {
                AllocBacking::Hugetlb { size } => {
                    libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, size);
                }
                AllocBacking::Heap { layout } => {
                    std::alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout);
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
impl std::ops::Deref for AlignedBuckets {
    type Target = [TTBucket];
    fn deref(&self) -> &[TTBucket] {
        // SAFETY: pointer is valid for `len` TTBuckets, zero-initialised
        // which is a valid bit pattern for all AtomicU64/AtomicU32 fields.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

/// The transposition table. Thread-safe for Lazy SMP.
pub struct TT {
    #[cfg(target_os = "linux")]
    buckets: AlignedBuckets,
    #[cfg(not(target_os = "linux"))]
    buckets: Vec<TTBucket>,
    mask: usize,  // num_buckets - 1 (power of 2)
    generation: std::sync::atomic::AtomicU8,
}

// TT is safe to share: all fields use atomics or are immutable after construction.
unsafe impl Sync for TT {}
unsafe impl Send for TT {}

/// Result of a TT probe.
pub struct TTEntry {
    pub best_move: Move,
    pub flag: u8,
    pub static_eval: i32,
    pub score: i32,
    pub depth: i32,
    pub tt_pv: bool,
    pub hit: bool,
    pub generation: u8,
}

impl TTEntry {
    pub fn miss() -> Self {
        TTEntry {
            best_move: NO_MOVE,
            flag: TT_FLAG_NONE,
            static_eval: 0,
            score: 0,
            depth: -1,
            tt_pv: false,
            hit: false,
            generation: 0,
        }
    }
}

impl TT {
    /// Create a new TT with the given size in megabytes.
    pub fn new(mb: usize) -> Self {
        let bytes = mb * 1024 * 1024;
        let num_buckets_raw = bytes / 64;
        // Round down to power of 2
        let mut size = 1usize;
        while size * 2 <= num_buckets_raw {
            size *= 2;
        }
        let mut size = size.max(1);

        #[cfg(target_os = "linux")]
        let buckets = {
            // Graceful fallback: if the OS cannot satisfy the allocation (e.g.
            // Hash set larger than physical RAM), halve and retry instead of
            // aborting the process mid-game (which would forfeit).
            let ab = loop {
                if let Some(ab) = AlignedBuckets::try_new(size) {
                    break ab;
                }
                let failed_mb = ((size * std::mem::size_of::<TTBucket>()) >> 20).max(1);
                if size <= 1 {
                    // Cannot even allocate one 64-byte bucket — the machine is
                    // out of memory; expect-abort here is the honest failure.
                    break AlignedBuckets::new(1);
                }
                size /= 2;
                println!(
                    "info string TT: {} MB allocation failed (OOM?) — retrying at {} MB",
                    failed_mb,
                    ((size * std::mem::size_of::<TTBucket>()) >> 20).max(1)
                );
            };
            let tier = if ab.is_hugetlb() { "explicit hugetlb (MAP_HUGETLB)" } else { "aligned heap + THP" };
            let bytes = size * std::mem::size_of::<TTBucket>();
            println!(
                "info string TT {} MB via {} ({} buckets); hugepages: TT -> {}",
                bytes >> 20,
                tier,
                size,
                crate::hugepage::describe(ab.ptr.as_ptr() as *const u8, bytes)
            );
            ab
        };

        #[cfg(not(target_os = "linux"))]
        let buckets = {
            loop {
                let mut v: Vec<TTBucket> = Vec::new();
                if v.try_reserve_exact(size).is_ok() {
                    for _ in 0..size {
                        v.push(TTBucket::new_empty());
                    }
                    break v;
                }
                if size <= 1 {
                    let mut v = Vec::new();
                    v.push(TTBucket::new_empty());
                    break v;
                }
                size /= 2;
            }
        };

        TT {
            buckets,
            mask: size - 1,
            generation: std::sync::atomic::AtomicU8::new(0),
        }
    }

    /// Clear all entries.
    pub fn clear(&self) {
        for bucket in self.buckets.iter() {
            bucket.clear();
        }
    }

    /// Increment generation (called at each new search).
    pub fn new_search(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    /// Get the bucket index for a hash (power-of-2 masking).
    #[inline(always)]
    fn bucket_index(&self, hash: u64) -> usize {
        (hash as usize) & self.mask
    }

    /// Probe the TT for a position. Lock-free via atomic loads.
    ///
    /// Memory ordering on aarch64: load `keys` first with Acquire, then `data`
    /// with Acquire. Pairs with the Release stores in `store()` so any reader
    /// observing a new key is guaranteed to see the matching new data.
    /// On x86 this is essentially free (Acquire/Release degenerate to Relaxed
    /// in the hardware ordering); on aarch64 it adds a `dmb ishld` barrier
    /// per load — necessary because aarch64's weaker model would otherwise
    /// allow the writer's two stores to be observed out of order, which
    /// could let the XOR check accept old data under a new key by
    /// coincidental 32-bit collision.
    pub fn probe(&self, hash: u64) -> TTEntry {
        let idx = self.bucket_index(hash);
        let bucket = &self.buckets[idx];
        let key_upper = (hash >> 32) as u32;
        // Branch-free scan. All five slots share one cache line, so load
        // them all, test each, and keep the LOWEST matching index (reverse
        // walk + select). Same result as the former first-match early exit
        // without its per-slot mispredicts (LBR: ~1.4% of all mispredicts).
        // The only branch left is hit vs miss, which the caller tests anyway.
        let mut datas = [0u64; BUCKET_SIZE];
        let mut hit = BUCKET_SIZE;
        for i in (0..BUCKET_SIZE).rev() {
            let stored_key = bucket.keys[i].load(Ordering::Acquire);
            let data = bucket.data[i].load(Ordering::Acquire);
            datas[i] = data;
            let ok = (stored_key ^ key_bits(data) == key_upper) & (unpack_flag(data) != TT_FLAG_NONE);
            hit = if ok { i } else { hit };
        }
        if hit == BUCKET_SIZE {
            return TTEntry::miss();
        }
        let data = datas[hit];
        TTEntry {
            best_move: unpack_move(data),
            flag: unpack_flag(data),
            static_eval: unpack_static_eval(data),
            score: unpack_score(data),
            depth: unpack_depth(data),
            tt_pv: unpack_tt_pv(data),
            hit: true,
            generation: unpack_generation(data),
        }
    }

    /// Current TT generation. Bumped each `new_search`. Used by the search
    /// for cross-gen detection (probe-side TT-pollution diagnostics).
    #[inline]
    pub fn current_generation(&self) -> u8 {
        self.generation.load(Ordering::Relaxed)
    }

    /// Store an entry in the TT. Lock-free via atomic stores.
    pub fn store(&self, hash: u64, depth: i32, score: i32, flag: u8, best_move: Move, static_eval: i32, is_pv: bool) {
        let idx = self.bucket_index(hash);
        let bucket = &self.buckets[idx];
        let gen = self.generation.load(Ordering::Relaxed);
        let key_upper = (hash >> 32) as u32;

        let new_data = pack_data(best_move, flag, static_eval, score, depth, gen, is_pv);
        let new_key = key_upper ^ key_bits(new_data);

        // Scan all 5 slots: key match, empty, or worst-scoring
        // Branch-free slot scan (one cache line). `special` is the LOWEST
        // index that is empty or holds this key — exactly the slot the
        // former early-exit loop would have stopped at; `replace_idx` is
        // the first minimum of the replacement score over all slots, only
        // consulted when no special slot exists (then every slot took part
        // in the old loop too). The scan's per-slot branches were ~2.2% of
        // all mispredicts; what remains branches on the outcome, once.
        let mut datas = [0u64; BUCKET_SIZE];
        let mut special = BUCKET_SIZE;
        let mut replace_idx = 0;
        let mut replace_score = i32::MAX;
        for i in 0..BUCKET_SIZE {
            let slot_key = bucket.keys[i].load(Ordering::Acquire);
            let slot_data = bucket.data[i].load(Ordering::Acquire);
            datas[i] = slot_data;
            let recovered_upper = slot_key ^ key_bits(slot_data);
            let is_special = (unpack_flag(slot_data) == TT_FLAG_NONE) | (recovered_upper == key_upper);
            special = if is_special & (special == BUCKET_SIZE) { i } else { special };
            let age = gen.wrapping_sub(unpack_generation(slot_data)) as i32;
            let slot_score = unpack_depth(slot_data) - age * 8;
            let better = slot_score < replace_score;
            replace_score = if better { slot_score } else { replace_score };
            replace_idx = if better { i } else { replace_idx };
        }
        if special < BUCKET_SIZE {
            let slot_data = datas[special];
            if unpack_flag(slot_data) == TT_FLAG_NONE {
                bucket.data[special].store(new_data, Ordering::Release);
                bucket.keys[special].store(new_key, Ordering::Release);
                return;
            }
            // Same key: replace unless the stored entry is much deeper, from
            // the same generation, and the new one is not exact.
            let slot_depth = unpack_depth(slot_data);
            let slot_gen = unpack_generation(slot_data);
            let flag_is_exact = flag == TT_FLAG_EXACT;
            if depth > slot_depth - 4 || gen != slot_gen || flag_is_exact {
                let effective_move = if best_move == NO_MOVE {
                    unpack_move(slot_data)
                } else {
                    best_move
                };
                let stored_data = pack_data(effective_move, flag, static_eval, score, depth, gen, is_pv);
                let stored_key = key_upper ^ key_bits(stored_data);
                bucket.data[special].store(stored_data, Ordering::Release);
                bucket.keys[special].store(stored_key, Ordering::Release);
            } else if depth > 0 && bounds_contradict(unpack_flag(slot_data), unpack_score(slot_data), flag, score) {
                // Refused write that CONTRADICTS the deep entry: the shallower
                // main-search result is a bound disjoint from the stored one.
                // Keep the entry (it is still the deeper evidence) but let it
                // count for less depth, so persistent contradiction eventually
                // lets a fresh result replace it. Depth > 0 restricts the
                // evidence to main-search results: QS (-1) and eval-only stubs
                // (-2, score -INFINITY) are not searches at a comparable
                // horizon. Depth sits in bits 48-55, outside the bits the key
                // covers (`key_bits`), so the key stays valid; a CAS keeps
                // a concurrent writer's entry from being clobbered.
                let decay = crate::search::TT_CONTRA_DECAY.load(Ordering::Relaxed);
                if decay > 0 {
                    let decayed = (slot_data & !(0xFFu64 << 48))
                        | (((slot_depth - decay).clamp(-128, 127) as i8 as u8 as u64) << 48);
                    let _ = bucket.data[special].compare_exchange(
                        slot_data, decayed, Ordering::AcqRel, Ordering::Relaxed);
                }
            } else if unpack_flag(slot_data) != TT_FLAG_EXACT
                && is_decisive(unpack_score(slot_data))
                && slot_depth >= TT_DEEP_ENTRY_DEPTH
            {
                // Refused overwrite of a deep decisive bound. A one-sided
                // mate/TB bound that keeps being re-reached by shallower
                // searches would otherwise sit at full depth for the rest of
                // the generation, outranking every newer entry in the bucket;
                // each refusal costs it one ply so it ages out of the
                // same-key guard (`slot_depth - 4`) and the replacement order
                // instead of pinning the slot. Exact entries are left alone:
                // they are the proven values the guard exists to protect.
                Self::decay_slot(bucket, special, slot_data, key_upper);
            }
            return;
        }
        bucket.data[replace_idx].store(new_data, Ordering::Release);
        bucket.keys[replace_idx].store(new_key, Ordering::Release);
    }

    /// Lower slot `i`'s depth by one ply, provided it still holds `seen` (the
    /// data word the caller read). A compare-exchange, so a concurrent store
    /// that replaced the slot in the meantime wins and the decay is dropped.
    ///
    /// XOR key: the key covers the low 32 bits and the score (`key_bits`);
    /// depth is outside it, so the key computed for `seen` is still the key
    /// for the decayed word. It is recomputed and compared anyway, so a
    /// future layout change that moves depth into the keyed half rewrites the
    /// key instead of silently invalidating the entry. Release on the data
    /// write pairs with the Acquire loads in `probe`, as in `store`.
    #[inline]
    fn decay_slot(bucket: &TTBucket, i: usize, seen: u64, key_upper: u32) -> bool {
        let decayed = with_depth_decremented(seen);
        if bucket.data[i]
            .compare_exchange(seen, decayed, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        let new_key = key_upper ^ key_bits(decayed);
        if new_key != key_upper ^ key_bits(seen) {
            bucket.keys[i].store(new_key, Ordering::Release);
        }
        true
    }

    /// Wrong-bound decay: the caller probed `hash`, found an entry deep enough
    /// to cut at the current node but bounded on the wrong side of the window
    /// (an upper bound at or above beta, or a lower bound below it), so it
    /// could not cut. Lower that entry's depth by one ply in place.
    ///
    /// The entry is identified by key plus the depth and bound the caller saw,
    /// so a slot rewritten since the probe is not touched. Returns whether the
    /// decay was applied.
    pub fn decay_wrong_bound(&self, hash: u64, seen_depth: i32, seen_flag: u8) -> bool {
        let bucket = &self.buckets[self.bucket_index(hash)];
        let key_upper = (hash >> 32) as u32;
        for i in 0..BUCKET_SIZE {
            let slot_key = bucket.keys[i].load(Ordering::Acquire);
            let data = bucket.data[i].load(Ordering::Acquire);
            if slot_key ^ key_bits(data) == key_upper
                && unpack_flag(data) == seen_flag
                && unpack_depth(data) == seen_depth
            {
                return Self::decay_slot(bucket, i, data, key_upper);
            }
        }
        false
    }

    /// Prefetch the bucket for a hash (hint to CPU cache).
    /// x86_64 uses `_mm_prefetch`; aarch64 issues `PRFM` via inline asm
    /// because the `_prefetch` intrinsic is still unstable. Locals are
    /// scoped into the arch blocks so other builds stay warning-clean.
    #[inline]
    pub fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let idx = self.bucket_index(hash);
            let ptr = &self.buckets[idx] as *const TTBucket;
            std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let idx = self.bucket_index(hash);
            let ptr = &self.buckets[idx] as *const TTBucket;
            std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, preserves_flags, readonly));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = hash;
    }

    /// Estimate hashfull (permille of current-generation slots).
    ///
    /// Follows the Stockfish convention: only entries from the
    /// current search generation count. Stale entries from prior searches
    /// are still resident but won't be re-probed cleanly, so excluding them
    /// gives an honest "useful TT pressure" signal for UCI display.
    ///
    /// Counting any non-empty slot instead would saturate at ~99% after a few
    /// moves of warm-TT play, even when only ~3% of slots hold current-gen
    /// entries.
    pub fn hashfull(&self) -> u32 {
        let sample = (self.mask + 1).min(1000);
        let current_gen = self.generation.load(Ordering::Relaxed);
        let mut used = 0u32;
        for i in 0..sample {
            for j in 0..BUCKET_SIZE {
                let data = self.buckets[i].data[j].load(Ordering::Relaxed);
                if unpack_flag(data) != TT_FLAG_NONE
                    && unpack_generation(data) == current_gen
                {
                    used += 1;
                }
            }
        }
        used * 1000 / (sample as u32 * BUCKET_SIZE as u32)
    }
}

/// True when two TT bounds on the same position cannot both hold: a lower
/// bound above an upper bound, or an exact score outside a bound. Scores are
/// in TT space (mate/TB distances relative to this position), so they compare
/// directly regardless of the ply each was stored from.
#[inline(always)]
fn bounds_contradict(old_flag: u8, old_score: i32, new_flag: u8, new_score: i32) -> bool {
    let new_lo_over = (new_flag == TT_FLAG_LOWER || new_flag == TT_FLAG_EXACT)
        && (old_flag == TT_FLAG_UPPER || old_flag == TT_FLAG_EXACT)
        && new_score > old_score;
    let new_hi_under = (new_flag == TT_FLAG_UPPER || new_flag == TT_FLAG_EXACT)
        && (old_flag == TT_FLAG_LOWER || old_flag == TT_FLAG_EXACT)
        && new_score < old_score;
    new_lo_over || new_hi_under
}

/// Adjust mate and TB scores for TT storage (add ply).
///
/// The band must cover TB scores as well as mates: interior TB probes return
/// `TB_WIN - ply`, which sits below a naive `MATE_SCORE - 100` threshold, so
/// such a threshold lets TB scores through store/load unadjusted — a score
/// stored at ply 10 and retrieved at ply 20 comes back 10cp too optimistic.
///
/// `TB_WIN - 200` covers `[TB_WIN - MAX_PLY, MATE_SCORE]` with headroom. The
/// margin must exceed MAX_PLY (currently 160), because a threshold exactly at
/// `TB_WIN - MAX_PLY` combined with the strict `>` would let the deepest TB
/// score fall through unadjusted and break the round-trip. Normal evals stay
/// well below this band.
#[inline]
pub fn score_to_tt(score: i32, ply: i32) -> i32 {
    if score > TB_WIN - 200 {
        score + ply
    } else if score < -(TB_WIN - 200) {
        score - ply
    } else {
        score
    }
}

pub const MATE_SCORE: i32 = 29000; // distinct from Infinity = 30000
pub const TB_WIN: i32 = 28800;

/// Lowest magnitude a true mate score can take. A mate found at ply `p` is
/// stored as `MATE_SCORE - p`, and the search caps ply at `MAX_PLY` (=160,
/// search.rs), so the deepest mate is `MATE_SCORE - MAX_PLY` = 28840.
///
/// Mate-recognition guards MUST compare against this, NOT a hardcoded
/// `MATE_SCORE - 100` (=28900): that bound sits ABOVE the deepest mate, so
/// mates at ply 100..=160 (mate-in-~50..80 — reachable now that searches hit
/// depth 50-80) fall in `[28840, 28900)` and were misclassified as ordinary
/// scores (mis-scaled, NMP/pruned, mis-reported). Stays clear of the TB band
/// (`TB_WIN` = 28800): the gap `[28800, 28840)` is empty, so this never
/// admits a TB score as a mate. (`MATE_SCORE - 100` is also why
/// `is_decisive` exists — TB scores slip under it; that helper is unchanged.)
pub const MATE_IN_MAX_PLY: i32 = MATE_SCORE - crate::search::MAX_PLY as i32;

#[inline]
pub fn is_mate_score(score: i32) -> bool {
    score.abs() >= MATE_IN_MAX_PLY
}

/// True for any decisive score: mate OR tablebase range. The widespread
/// `|s| < MATE_IN_MAX_PLY` (= 28840) mate guards admit TB scores (TB_WIN =
/// 28800, stored as TB_WIN - ply, sits below the mate band) — use this where
/// TB scores must also be excluded (SF/Stormphrax `is_decisive`).
#[inline]
pub fn is_decisive(score: i32) -> bool {
    score.abs() >= TB_WIN - 200
}

/// True for a proven loss against the side to move: mate-getting-mated OR a
/// tablebase loss. The counterpart to `is_decisive` for the many prune gates
/// whose intent is "don't prune while we're still losing" — those used
/// `> -(MATE_IN_MAX_PLY)`, which admits TB losses (a TB loss `-(TB_WIN - ply)`
/// sits above `-MATE_IN_MAX_PLY`), so the search kept pruning while it should
/// have been widening to escape the loss. Use `!is_loss(best_score)`.
#[inline]
pub fn is_loss(score: i32) -> bool {
    score <= -(TB_WIN - 200)
}

/// Adjust mate and TB scores from TT retrieval (subtract ply; see
/// `score_to_tt` for the band-threshold rationale) AND downgrade
/// potentially false decisive scores near the 50-move-rule cliff
/// (SF `value_from_tt` pattern).
///
/// A stored mate-in-N (or TB-win-in-N) is only reachable if N fits in
/// the remaining 50mr budget `100 - halfmove`; otherwise the 50-move
/// rule (or graph-history interaction) can claim the draw first and
/// the stored bound is potentially false. The distance check runs on
/// the STORED score — which encodes plies-to-mate/TB from THIS
/// position — exactly as SF does for both mate and TB scores.
///
/// Downgrade targets keep Coda's P3 semantics: a false mate becomes a
/// ply-anchored TB-level win signal (`TB_WIN - ply`, still inside the
/// decisive band, so `is_decisive` guards keep filtering it); a false
/// TB score drops just BELOW the decisive band (`TB_WIN - 201`, the
/// highest non-decisive score — the analogue of SF returning
/// `TB_WIN_IN_MAX_PLY - 1`, the highest non-TB score).
///
/// Applied at EVERY TT read (not just cutoff returns), so window
/// narrowing, singular ttScore, ProbCut gating, LMR TT hints, and QS
/// eval refinement all see the sanitized value — matching SF /
/// PlentyChess placement. The TT STORE path
/// (`score_to_tt`) is deliberately untouched: stored scores stay
/// exact, only the interpretation at read time is clamped.
#[inline]
pub fn score_from_tt(score: i32, ply: i32, halfmove: u16) -> i32 {
    let budget = 100 - halfmove as i32;
    if score > TB_WIN - 200 {
        // Downgrade a potentially false mate score.
        if score >= MATE_IN_MAX_PLY && MATE_SCORE - score > budget {
            return TB_WIN - ply;
        }
        // Downgrade a potentially false TB score.
        if TB_WIN - score > budget {
            return TB_WIN - 201;
        }
        score - ply
    } else if score < -(TB_WIN - 200) {
        // Downgrade a potentially false mated score.
        if score <= -MATE_IN_MAX_PLY && MATE_SCORE + score > budget {
            return -TB_WIN + ply;
        }
        // Downgrade a potentially false TB loss.
        if TB_WIN + score > budget {
            return -(TB_WIN - 201);
        }
        score + ply
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mate-recognition boundary must (a) catch the deepest possible mate
    /// (`MATE_SCORE - MAX_PLY`, i.e. mate-in-80 at MAX_PLY=160), and (b) never
    /// admit a TB score. Regressing to a hardcoded `MATE_SCORE - 100`
    /// reintroduces the misclassification of mates at ply 100..=160.
    #[test]
    fn test_mate_in_max_ply_boundary() {
        let max_ply = crate::search::MAX_PLY as i32;
        // Constant tracks MAX_PLY, sits between TB_WIN and the deepest mate.
        assert_eq!(MATE_IN_MAX_PLY, MATE_SCORE - max_ply);
        assert!(MATE_IN_MAX_PLY > TB_WIN, "mate band must clear the TB band");

        // Deepest mate (ply == MAX_PLY) is a mate.
        assert!(is_mate_score(MATE_SCORE - max_ply));
        assert!(is_mate_score(-(MATE_SCORE - max_ply)));
        // A mate at ply 110 (score 28890) — the window the old bound dropped.
        assert!(is_mate_score(MATE_SCORE - 110));
        // TB win and a large ordinary eval are NOT mates.
        assert!(!is_mate_score(TB_WIN));
        assert!(!is_mate_score(TB_WIN - 50));
        assert!(!is_mate_score(4095));
    }

    /// Huge pages rely on the TT's base pointer being 2 MB aligned —
    /// otherwise `madvise(MADV_HUGEPAGE)` silently falls back to 4 KB pages.
    /// An allocator change would undo that with no visible symptom, so the
    /// invariant is pinned here.
    #[test]
    #[cfg(target_os = "linux")]
    fn test_tt_allocation_is_2mb_aligned() {
        // Exercise sizes on both sides of the 2 MB rounding path.
        for mb in [1usize, 4, 16, 64, 256, 1024] {
            let tt = TT::new(mb);
            let ptr = tt.buckets.as_ptr() as usize;
            const HUGE: usize = 2 * 1024 * 1024;
            assert_eq!(
                ptr & (HUGE - 1), 0,
                "TT base pointer {:#x} (Hash={} MB) is not 2 MB aligned — \
                 MADV_HUGEPAGE will be a no-op on transparent_hugepage=madvise hosts",
                ptr, mb
            );
        }
    }

    #[test]
    fn test_pack_unpack_roundtrip() {
        let test_cases = vec![
            //  (move, flag, staticEval, score, depth, gen, tt_pv)
            (1234u16, 3u8, 150i32, 300i32, 12i32, 5u8, true),     // normal PV
            (0u16, 1u8, -500i32, -200i32, 0i32, 0u8, false),       // negative eval/score
            (5000u16, 2u8, 4095i32, 30000i32, 30i32, 255u8, true), // max values
            (100u16, 3u8, -4095i32, -30000i32, -1i32, 128u8, false), // min values
            (0u16, 0u8, 0i32, 0i32, -1i32, 0u8, false),             // QS depth -1
        ];

        for (mv, flag, se, score, depth, gen, pv) in &test_cases {
            let data = pack_data(*mv as Move, *flag, *se, *score, *depth, *gen, *pv);
            let got_mv = unpack_move(data);
            let got_flag = unpack_flag(data);
            let got_pv = unpack_tt_pv(data);
            let got_se = unpack_static_eval(data);
            let got_score = unpack_score(data);
            let got_depth = unpack_depth(data);
            let got_gen = unpack_generation(data);

            assert_eq!(got_mv, *mv as Move, "move mismatch for {:?}", (mv, flag, se, score, depth, gen));
            assert_eq!(got_flag, *flag, "flag mismatch");
            assert_eq!(got_pv, *pv, "tt_pv mismatch");
            assert_eq!(got_se, (*se).clamp(-4095, 4095), "static_eval mismatch: packed {} got {}", se, got_se);
            assert_eq!(got_score, *score as i16 as i32, "score mismatch: packed {} got {}", score, got_score);
            assert_eq!(got_depth, *depth, "depth mismatch: packed {} got {}", depth, got_depth);
            assert_eq!(got_gen, *gen, "gen mismatch");
        }
    }
    
    #[test]
    fn test_store_probe_roundtrip() {
        crate::init();
        let tt = TT::new(1);
        
        // Store and probe back
        let hash = 0x123456789ABCDEF0u64;
        tt.store(hash, 12, 300, TT_FLAG_EXACT, 1234, 150, true);
        let entry = tt.probe(hash);

        assert!(entry.hit, "should hit");
        assert_eq!(entry.best_move, 1234);
        assert_eq!(entry.flag, TT_FLAG_EXACT);
        assert_eq!(entry.static_eval, 150);
        assert_eq!(entry.score, 300);
        assert_eq!(entry.depth, 12);
        assert!(entry.tt_pv, "should be PV");

        // Store at depth -1 (QS) and probe back
        let hash2 = 0xFEDCBA9876543210u64;
        tt.store(hash2, -1, -50, TT_FLAG_UPPER, 100, -200, false);
        let entry2 = tt.probe(hash2);

        assert!(entry2.hit, "QS entry should hit");
        assert_eq!(entry2.depth, -1, "QS depth should be -1, got {}", entry2.depth);
        assert_eq!(entry2.score, -50);
        assert_eq!(entry2.static_eval, -200);
    }

    // ──────────────────────────────────────────────────────────────────
    // Bucket replacement + XOR-key verification audit tests.
    // ──────────────────────────────────────────────────────────────────

    fn mk_hash(i: u64) -> u64 { 0xDEAD_BEEF_C0DEu64.wrapping_mul(i).wrapping_add(0x12345) }

    /// Basic roundtrip: store → probe returns same data.
    #[test]
    fn tt_store_probe_roundtrip() {
        let tt = TT::new(4); // 4 MB
        let h = mk_hash(1);
        tt.store(h, 5, 42, TT_FLAG_EXACT, 0x1234, -100, true);
        let e = tt.probe(h);
        assert!(e.hit);
        assert_eq!(e.depth, 5);
        assert_eq!(e.score, 42);
        assert_eq!(e.flag, TT_FLAG_EXACT);
        assert_eq!(e.best_move, 0x1234);
        assert_eq!(e.static_eval, -100);
        assert!(e.tt_pv);
    }

    /// Five distinct hashes mapping to the same bucket must all coexist
    /// (the bucket has 5 slots). We force a collision by choosing
    /// hashes whose lower bits agree (picking 5 hashes that differ only
    /// in the upper 32 bits but share the bucket index).
    #[test]
    fn tt_five_distinct_hashes_all_fit() {
        let tt = TT::new(4);
        let base = 0x1u64;
        // Shift upper 32 bits so lower bits (bucket index) stay identical.
        let hashes: Vec<u64> = (0..5).map(|i| base | ((i as u64 + 1) << 32)).collect();

        for (i, &h) in hashes.iter().enumerate() {
            tt.store(h, (i + 1) as i32, 100 + i as i32,
                TT_FLAG_EXACT, (i + 10) as u16, 0, false);
        }

        // Verify all 5 probe successfully with correct depth.
        for (i, &h) in hashes.iter().enumerate() {
            let e = tt.probe(h);
            assert!(e.hit, "hash {} should hit", i);
            assert_eq!(e.depth, (i + 1) as i32, "hash {} depth", i);
            assert_eq!(e.score, 100 + i as i32, "hash {} score", i);
        }
    }

    /// Wrong-bound decay lowers depth by exactly one ply, keeps every other
    /// field and the XOR key valid, and refuses when the caller's view of
    /// the entry (depth or bound) is stale.
    #[test]
    fn tt_decay_wrong_bound_drops_one_ply_and_keeps_entry() {
        let tt = TT::new(4);
        let h = mk_hash(77);
        tt.store(h, 12, -321, TT_FLAG_UPPER, 0x1234, 55, true);
        assert!(!tt.decay_wrong_bound(h, 11, TT_FLAG_UPPER), "stale depth must not decay");
        assert!(!tt.decay_wrong_bound(h, 12, TT_FLAG_LOWER), "stale bound must not decay");
        assert!(tt.decay_wrong_bound(h, 12, TT_FLAG_UPPER));
        let e = tt.probe(h);
        assert!(e.hit, "decayed entry must still pass the XOR key check");
        assert_eq!(e.depth, 11);
        assert_eq!(e.score, -321);
        assert_eq!(e.flag, TT_FLAG_UPPER);
        assert_eq!(e.best_move, 0x1234);
        assert_eq!(e.static_eval, 55);
        assert!(e.tt_pv);
        assert_eq!(e.generation, tt.current_generation());
        // A different key in the same table is never touched.
        assert!(!tt.decay_wrong_bound(mk_hash(78), 11, TT_FLAG_UPPER));
    }

    /// A refused same-key overwrite costs a deep decisive bound one ply; a
    /// deep non-decisive bound and an exact decisive entry are left alone.
    #[test]
    fn tt_refused_overwrite_decays_only_deep_decisive_bounds() {
        let tt = TT::new(4);
        let mate = MATE_SCORE - 10;
        let (hd, hn, he) = (mk_hash(91), mk_hash(92), mk_hash(93));
        tt.store(hd, 20, mate, TT_FLAG_LOWER, 0x10, 0, false);
        tt.store(hn, 20, 150, TT_FLAG_LOWER, 0x11, 0, false);
        tt.store(he, 20, mate, TT_FLAG_EXACT, 0x12, 0, false);
        for h in [hd, hn, he] {
            // Refused (much shallower). A lower bound at 0 is consistent with
            // every stored entry, so the contradiction decay stays out of it.
            tt.store(h, 3, 0, TT_FLAG_LOWER, 0x20, 0, false);
        }
        assert_eq!(tt.probe(hd).depth, 19);
        assert_eq!(tt.probe(hd).score, mate, "decay must not rewrite the score");
        assert_eq!(tt.probe(hn).depth, 20);
        assert_eq!(tt.probe(he).depth, 20);
        // Below the deep-entry threshold nothing decays.
        let hs = mk_hash(94);
        tt.store(hs, TT_DEEP_ENTRY_DEPTH - 1, mate, TT_FLAG_LOWER, 0x13, 0, false);
        tt.store(hs, 0, 0, TT_FLAG_UPPER, 0x20, 0, false);
        assert_eq!(tt.probe(hs).depth, TT_DEEP_ENTRY_DEPTH - 1);
    }

    /// A key paired with a data word from a different write must not verify
    /// when the two differ only in score (simulates a torn key/data read).
    #[test]
    fn tt_key_covers_score() {
        let tt = TT::new(4);
        let h: u64 = 0x7u64 | (0x1234_5678u64 << 32);
        tt.store(h, 5, 42, TT_FLAG_EXACT, 0x100, 0, false);
        let idx = tt.bucket_index(h);
        let b = &tt.buckets[idx];
        let slot = (0..BUCKET_SIZE).find(|&i| b.data[i].load(Ordering::Relaxed) != 0).unwrap();
        let d = b.data[slot].load(Ordering::Relaxed);
        let other_score = (d & !(0xFFFFu64 << 32)) | ((-900i16 as u16 as u64) << 32);
        b.data[slot].store(other_score, Ordering::Relaxed);
        assert!(!tt.probe(h).hit, "torn read with a foreign score verified");
    }

    /// XOR-key verification: a probe with a DIFFERENT hash that happens
    /// to collide with the same bucket must not return another entry's
    /// data (stored_key ^ data != key_upper → miss).
    #[test]
    fn tt_xor_verification_prevents_wrong_key_hit() {
        let tt = TT::new(4);
        let h1: u64 = 0x1u64 | (0xAAAA_BBBBu64 << 32);
        let h2: u64 = 0x1u64 | (0xCCCC_DDDDu64 << 32); // different upper, same lower (same bucket)

        tt.store(h1, 5, 42, TT_FLAG_EXACT, 0x100, 0, false);

        // Probing h2 must not return h1's entry.
        let e = tt.probe(h2);
        assert!(!e.hit, "different hash probing same bucket must miss");
    }

    /// Same-key re-store must UPDATE the existing slot, not allocate
    /// a new one. Property: after 10 rewrites of the same hash, the
    /// bucket only has 1 entry with that key.
    #[test]
    fn tt_same_key_updates_same_slot() {
        let tt = TT::new(4);
        let h = mk_hash(42);
        for i in 0..10 {
            tt.store(h, i + 1, i * 10, TT_FLAG_EXACT, (i + 1) as u16, 0, false);
        }
        let e = tt.probe(h);
        assert!(e.hit);
        assert_eq!(e.depth, 10, "last write should be visible");
        assert_eq!(e.score, 90);
    }

    /// Depth-gated replacement on same-key: a new store with shallower depth
    /// (`depth <= slot_depth - 4`) and the same generation MUST NOT overwrite.
    /// Protects the deep result from being replaced by a shallow one during
    /// search.
    #[test]
    fn tt_same_key_shallow_does_not_overwrite() {
        let tt = TT::new(4);
        let h = mk_hash(7);
        // Write deep
        tt.store(h, 20, 100, TT_FLAG_EXACT, 0x200, 0, false);
        // Same-gen shallow attempt: 16 is not > 20-4 = 16, should NOT overwrite.
        // The bound (>= 50) agrees with the exact 100, so no contradiction
        // decay either (see tt_contradicting_refused_write_decays_depth).
        tt.store(h, 16, 50, TT_FLAG_LOWER, 0x300, 0, false);

        let e = tt.probe(h);
        assert!(e.hit);
        assert_eq!(e.depth, 20, "deep write must survive shallow same-gen overwrite");
        assert_eq!(e.score, 100);

        // Same-gen near-same-depth: overwrites.
        tt.store(h, 19, 999, TT_FLAG_UPPER, 0x400, 0, false);
        let e2 = tt.probe(h);
        // Depth 19 > 20-4 = 16, so overwrite allowed.
        assert_eq!(e2.depth, 19);
        assert_eq!(e2.score, 999);
    }

    /// A refused same-gen shallow write whose bound is disjoint from the deep
    /// entry costs that entry TT_CONTRA_DECAY plies (default 1) and nothing
    /// else: score, flag and move are kept, and the key still verifies.
    #[test]
    fn tt_contradicting_refused_write_decays_depth() {
        let decay = crate::search::TT_CONTRA_DECAY.load(Ordering::Relaxed);
        assert!(decay > 0, "test assumes the mechanism is on");
        let tt = TT::new(4);
        let h = mk_hash(11);
        tt.store(h, 20, 100, TT_FLAG_LOWER, 0x200, 0, false);
        // Upper bound 40 < lower bound 100: contradiction, refused (8 <= 16).
        tt.store(h, 8, 40, TT_FLAG_UPPER, 0x300, 0, false);
        let e = tt.probe(h);
        assert!(e.hit);
        assert_eq!(e.depth, 20 - decay);
        assert_eq!(e.score, 100);
        assert_eq!(e.flag, TT_FLAG_LOWER);
        assert_eq!(e.best_move, 0x200);

        // A consistent refused write (upper 150 >= lower 100) leaves it alone.
        tt.store(h, 8, 150, TT_FLAG_UPPER, 0x300, 0, false);
        assert_eq!(tt.probe(h).depth, 20 - decay);

        // QS (-1) and eval-only (-2) writes are not evidence.
        tt.store(h, -1, 40, TT_FLAG_UPPER, 0x300, 0, false);
        tt.store(h, -2, -30000, TT_FLAG_UPPER, 0x300, 0, false);
        assert_eq!(tt.probe(h).depth, 20 - decay);

        // Upper-bound entry contradicted by a higher lower bound.
        let h2 = mk_hash(12);
        tt.store(h2, 20, -50, TT_FLAG_UPPER, 0x200, 0, false);
        tt.store(h2, 6, 10, TT_FLAG_LOWER, 0x300, 0, false);
        assert_eq!(tt.probe(h2).depth, 20 - decay);
        assert_eq!(tt.probe(h2).score, -50);
    }

    #[test]
    fn bounds_contradict_truth_table() {
        let (l, u, x) = (TT_FLAG_LOWER, TT_FLAG_UPPER, TT_FLAG_EXACT);
        assert!(bounds_contradict(l, 100, u, 99));
        assert!(!bounds_contradict(l, 100, u, 100));
        assert!(!bounds_contradict(l, 100, l, -500));
        assert!(bounds_contradict(u, 100, l, 101));
        assert!(!bounds_contradict(u, 100, u, 500));
        assert!(bounds_contradict(x, 100, l, 101));
        assert!(bounds_contradict(x, 100, u, 99));
        assert!(!bounds_contradict(x, 100, l, 100));
        assert!(bounds_contradict(l, 100, x, 50));
        assert!(bounds_contradict(u, 100, x, 150));
    }

    /// Store returns early on empty slot; the store-loop scans all
    /// slots and doesn't re-enter a key-matched replacement path
    /// by mistake. Verify sequential fill of 5 slots all land on
    /// distinct slots (property: 5 distinct keys survive, test is
    /// essentially the same as tt_five_distinct_hashes_all_fit but
    /// with a 6th write triggering eviction of exactly one entry).
    #[test]
    fn tt_sixth_key_evicts_one_not_all() {
        let tt = TT::new(4);
        let base = 0x5u64;
        let hashes: Vec<u64> = (0..6).map(|i| base | ((i as u64 + 1) << 32)).collect();

        for (i, &h) in hashes.iter().enumerate() {
            // All same depth so eviction falls back on "worst slot" = first scanned.
            tt.store(h, 10, i as i32, TT_FLAG_EXACT, (i + 1) as u16, 0, false);
        }

        let mut hits = 0;
        for &h in &hashes {
            if tt.probe(h).hit { hits += 1; }
        }
        // With 5 slots and 6 distinct keys, exactly 5 should be present.
        assert_eq!(hits, 5, "exactly 5 of 6 keys survive in a 5-slot bucket");
    }
}

#[cfg(test)]
mod targeted_tests {
    use super::*;

    #[test]
    fn test_divergent_hash_probe() {
        crate::init();
        let tt = TT::new(64);

        let target_hash = 0x5cac71485b008015u64;
        // b8=1, d7=51: move = (51 << 6) | 1 = 3265
        let mv: Move = (51 << 6) | 1; // b8d7

        // Store: (hash, depth, score, flag, move, static_eval, is_pv)
        tt.store(target_hash, -1, -20, TT_FLAG_LOWER, mv, -100, false);

        let entry = tt.probe(target_hash);
        assert!(entry.hit, "Should find the stored entry!");
        assert_eq!(entry.best_move, mv);
        assert_eq!(entry.score, -20);
        assert_eq!(entry.depth, -1);
        assert_eq!(entry.flag, TT_FLAG_LOWER);
        println!("Direct store+probe: OK");

        // Store entries that map to the SAME bucket to test eviction
        let mask = (64 * 1024 * 1024 / 64) - 1;
        let bucket_idx = target_hash as usize & mask;

        // Store 10 entries to the same bucket
        for i in 0..10u64 {
            let h = ((i + 1) << 20) | (bucket_idx as u64);
            if h != target_hash {
                tt.store(h, (i as i32) + 1, 0, TT_FLAG_EXACT, 0, 0, false);
            }
        }

        let entry2 = tt.probe(target_hash);
        if entry2.hit {
            println!("After 10 bucket colliders: Still found! depth={}", entry2.depth);
        } else {
            println!("After 10 bucket colliders: EVICTED!");
        }
    }
}


/// Reported-score scale, in percent (100 = unscaled). Display-only: applied at
/// the UCI `score cp` boundary by [`format_uci_score`], never to the value the
/// search reasons about. Exists because Coda's cp are denominated on LC0's
/// scale, which matters for score-triggered tournament rules — one-sided resign
/// adjudication and CCRL-style "opening too lopsided" rejection both key off the
/// printed number.
///
/// **NET-SPECIFIC — re-derive whenever the production net changes.** The value
/// encodes one net's cp against the field's, so a net swap silently
/// invalidates it. The current 39 was derived for net `60F72A31`.
///
/// To re-derive: pin ScoreScale=100 so the reading is INTERNAL cp, and do not
/// mix `eval-fens` (static) output with searched scores — mixing them has
/// produced ratios off by more than 2x.
///
/// Two things that look like fixes and are not:
///
/// * **Chasing it in training.** The cause is a units convention. SF trains on
///   the same LC0 data with essentially the same WRM in-scaling (295.65 vs our
///   300) and simply divides by `NormalizeToPawnValue` before printing.
/// * **Compressing the scale internally.** Measured and rejected: it costs eval
///   resolution (distinct eval values -21% across an in_scaling 300 -> 190
///   sweep) and barely touches the material-dependent shape. SF keeps full
///   internal resolution and divides only when printing; so do we.
///
/// `eval-fens` / `eval-dist` emit INTERNAL cp and are deliberately unaffected.
/// Any tooling comparing Coda's eval against another engine must normalise
/// separately.
pub static REPORT_SCALE_PCT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(39);

/// Whether reported scores are normalised by the win-rate model (default) or by
/// the fixed `REPORT_SCALE_PCT`. Setting `ScoreScale` explicitly switches this
/// off, so tooling that pins `ScoreScale=100` to read internal units keeps
/// working unchanged. Display-only.
pub static NORMALIZE_SCORE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// `UCI_ShowWDL`: append `wdl W D L` (per mille) to every reported score.
pub static SHOW_WDL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Win-rate model, fitted on Coda's own games:
///   P(win)  = sigmoid((x - a(m)) / b(m))
///   P(loss) = sigmoid((-x - a(m)) / b(m))
/// where x is the side-to-move search score in internal units and m is the
/// material on the board (P=1, N=B=3, R=5, Q=9, both sides). a(m) is the score
/// at which Coda wins half its games, so the reported cp is 100 * x / a(m):
/// +1.00 means a 50% winning chance.
///
/// Fitted 2026-10-29 by maximum likelihood on OB #4689 (main ab2526b9, net
/// FCEDBEFC, 20,000 STC self-play games with internal-unit evals, no win/draw
/// adjudication; 2.67M positions), per material level then smoothed as a cubic
/// in t = m/58. Within ~3% of the previous fit (#4536, net 0F08CC1B) at every
/// material level. Script and refit runbook: coda-research
/// research/wdl_model_2026-10-24/ (README.md).
///
/// NET-SPECIFIC: refit whenever the production net changes, as with ScoreScale.
const WDL_A_COEF: [f64; 4] = [-158.27, 449.76, -436.53, 374.61];
const WDL_B_COEF: [f64; 4] = [56.34, -117.70, 108.86, 33.00];

/// Material outside the range the fit saw is clamped to its edges rather than
/// extrapolating the cubic.
const WDL_MATERIAL_MIN: i32 = 10;
const WDL_MATERIAL_MAX: i32 = 78;

/// Material count used by the win-rate model.
pub fn wdl_material(board: &crate::board::Board) -> i32 {
    use crate::types::*;
    let n = |pt: u8| (board.pieces[pt as usize]).count_ones() as i32;
    n(PAWN) + 3 * (n(KNIGHT) + n(BISHOP)) + 5 * n(ROOK) + 9 * n(QUEEN)
}

fn wdl_params(material: i32) -> (f64, f64) {
    let t = material.clamp(WDL_MATERIAL_MIN, WDL_MATERIAL_MAX) as f64 / 58.0;
    let poly = |c: &[f64; 4]| ((c[0] * t + c[1]) * t + c[2]) * t + c[3];
    (poly(&WDL_A_COEF), poly(&WDL_B_COEF))
}

/// Win/draw/loss per mille for the side to move. Always sums to 1000.
pub fn score_to_wdl(score: i32, material: i32) -> (i32, i32, i32) {
    if is_decisive(score) {
        return if score > 0 { (1000, 0, 0) } else { (0, 0, 1000) };
    }
    let (a, b) = wdl_params(material);
    let sig = |z: f64| 1.0 / (1.0 + (-z).exp());
    let x = score as f64;
    let w = (1000.0 * sig((x - a) / b)).round() as i32;
    let l = (1000.0 * sig((-x - a) / b)).round() as i32;
    (w, 1000 - w - l, l)
}

/// Reported centipawns for an ordinary (non-decisive) score.
pub fn display_cp(score: i32, material: i32) -> i32 {
    if NORMALIZE_SCORE.load(std::sync::atomic::Ordering::Relaxed) {
        let (a, _) = wdl_params(material);
        (100.0 * score as f64 / a).round() as i32
    } else {
        let pct = REPORT_SCALE_PCT.load(std::sync::atomic::Ordering::Relaxed);
        if pct == 100 { score } else { score * pct / 100 }
    }
}

/// Format a search score as a UCI `score ...` field, applying the display scale,
/// plus `wdl W D L` when `UCI_ShowWDL` is on. `material` is the root position's
/// `wdl_material`.
///
/// **Only ordinary centipawn scores are scaled.** Mate scores are a ply count,
/// not a magnitude. Tablebase scores are the subtle case: they are stored as
/// `TB_WIN - ply` (28800 downwards), which sits BELOW `MATE_IN_MAX_PLY` (28840),
/// so an `is_mate_score` guard would let them fall through to the cp branch and
/// silently divide a tablebase win into a mid-range number. Guard with
/// [`is_decisive`] instead, which covers both bands.
pub fn format_uci_score(score: i32, material: i32) -> String {
    let base = if is_mate_score(score) {
        let mate_in = if score > 0 {
            (MATE_SCORE - score + 1) / 2
        } else {
            -(MATE_SCORE + score + 1) / 2
        };
        format!("score mate {}", mate_in)
    } else if is_decisive(score) {
        format!("score cp {}", score) // TB band: report raw
    } else {
        format!("score cp {}", display_cp(score, material))
    };
    if SHOW_WDL.load(std::sync::atomic::Ordering::Relaxed) {
        let (w, d, l) = score_to_wdl(score, material);
        format!("{} wdl {} {} {}", base, w, d, l)
    } else {
        base
    }
}

#[cfg(test)]
mod wdl_model_tests {
    use super::*;

    #[test]
    fn wdl_sums_to_1000_and_is_monotone() {
        for m in [4, 16, 40, 58, 78, 90] {
            let mut prev_w = -1;
            for x in (-1500..=1500).step_by(50) {
                let (w, d, l) = score_to_wdl(x, m);
                assert_eq!(w + d + l, 1000, "x={x} m={m}");
                assert!(w >= 0 && d >= 0 && l >= 0);
                assert!(w >= prev_w, "win% must not fall as the score rises (x={x} m={m})");
                prev_w = w;
            }
            // Symmetry: a score and its negation swap wins and losses.
            let (w, _, l) = score_to_wdl(300, m);
            let (w2, _, l2) = score_to_wdl(-300, m);
            assert_eq!((w, l), (l2, w2));
        }
    }

    #[test]
    fn plus_one_pawn_means_about_half_the_wins() {
        // The reported +1.00 is defined as the score a(m) where P(win) = 50%.
        for m in [16, 40, 58, 78] {
            let (a, _) = wdl_params(m);
            let x = a.round() as i32;
            let (w, _, _) = score_to_wdl(x, m);
            assert!((w - 500).abs() <= 2, "m={m}: P(win) at a(m) = {w}");
            if NORMALIZE_SCORE.load(std::sync::atomic::Ordering::Relaxed) {
                assert_eq!(display_cp(x, m), 100);
            }
        }
    }

    #[test]
    fn decisive_scores_are_not_scaled() {
        let tb_win = MATE_IN_MAX_PLY - 50;
        assert_eq!(format_uci_score(tb_win, 30).split_whitespace().nth(2).unwrap(), tb_win.to_string());
        assert!(format_uci_score(MATE_SCORE - 3, 30).starts_with("score mate 2"));
        assert_eq!(score_to_wdl(MATE_SCORE - 3, 30), (1000, 0, 0));
        assert_eq!(score_to_wdl(-(MATE_SCORE - 3), 30), (0, 0, 1000));
    }
}
