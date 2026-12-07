/* Copyright 2025 CMU
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

// PERF TEST flags (uncomment to test):
// #define MPK_DISABLE_THREADFENCE  // Disable threadfence_gpu()
#define MPK_USE_RELAXED_ATOMICS
#define MPK_USE_NT_MEMORY // Use non-temporal loads/stores (bypass cache, fence
                          // for ordering)
// #define MPK_ENABLE_TIMING  // Enable timing instrumentation
// #define MPK_ENABLE_DEVICE_TASK_ACCUM  // Enable per-task-type wall-clock
// accumulation #define MPK_ENABLE_SPAN_TIMING  // Enable per-stage wall-clock
// span (first_start→last_end) #define MPK_DISABLE_LINEAR  // Disable LINEAR
// kernel entirely

// LINEAR kernel section flags (uncomment one at a time to find bottleneck):
// #define MPK_SKIP_LOAD_INPUT   // Skip loading input from global memory
// #define MPK_SKIP_LOAD_WEIGHT  // Skip loading weight from global memory
// #define MPK_SKIP_MFMA         // Skip MFMA computation
// #define MPK_SKIP_STORE_OUTPUT // Skip storing output to global memory

#if defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300)
#include <atomic>
#endif

// =============================================================================
// Non-Temporal (NT) Load/Store for MI300X
// =============================================================================
//
// NT loads/stores bypass both L1 and L2 caches, reading/writing directly
// to HBM memory. This avoids relying on cache coherence protocol.
//
// Assembly flags:
//   global_load_dwordx2 %0, %1, off nt
//   global_store_dwordx2 %0, %1, off nt
//
// On MI300X (gfx942), the 'nt' (non-temporal) flag sets:
//   - L1: sc1=1 or NT=1 → MISS EVICT (bypasses L1)
//   - L2: sc0=1 or NT=1 → HIT STREAM / Cache Bypass
//
// Why fence is still needed with NT:
//   NT provides cache bypass but NOT memory ordering. Without fence:
//   1. Hardware can reorder NT loads (read data before flag)
//   2. Compiler can reorder code (asm volatile helps but isn't enough)
//
// The pattern is:
//   Producer: st_nt(data) → fence → st_nt(flag)
//   Consumer: ld_nt(flag) → fence → ld_nt(data)
//
// The fence (SEQ_CST) ensures:
//   - Producer's data write completes before flag write
//   - Consumer's flag read completes before data read
//
// Performance: NT + fence ≈ RELAXED atomics + fence (~17.4ms per token)
// Both are valid approaches; NT is more explicit about bypassing cache.
// =============================================================================

// Non-temporal load (bypasses cache, reads from memory)
__device__ __forceinline__ unsigned long long int
    ld_nt_u64(unsigned long long int *addr) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  unsigned long long int val;
  asm volatile("global_load_dwordx2 %0, %1, off nt\n"
               "s_waitcnt vmcnt(0)"
               : "=v"(val)
               : "v"(addr)
               : "memory");
  return val;
#else
  // NVIDIA: use volatile for non-cached access
  return *reinterpret_cast<unsigned long long int volatile *>(addr);
#endif
}

// Non-temporal 32-bit load (bypasses cache, reads from memory)
__device__ __forceinline__ int ld_nt_s32(int *addr) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  int val;
  asm volatile("global_load_dword %0, %1, off nt\n"
               "s_waitcnt vmcnt(0)"
               : "=v"(val)
               : "v"(addr)
               : "memory");
  return val;
#else
  return *reinterpret_cast<int volatile *>(addr);
#endif
}

// System-scope 32-bit load for release polls.
//
// `nt` is only an eviction-policy hint: it does not force the load to miss
// vL1, so a spin built on ld_nt_s32 keeps re-reading whatever line it already
// has until that line happens to be evicted. `sc0 sc1` is the real
// device-coherency read, which is what a release flag written by another XCD
// needs. Every release gate in this kernel polls this way.
__device__ __forceinline__ int ld_sys_s32(int *addr) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  int val;
  asm volatile("global_load_dword %0, %1, off sc0 sc1\n"
               "s_waitcnt vmcnt(0)"
               : "=v"(val)
               : "v"(addr)
               : "memory");
  return val;
#else
  return *reinterpret_cast<int volatile *>(addr);
#endif
}

#ifdef MPK_POLL_PIPE
// Waits until *p >= target with two system-scope loads in flight, issued
// about half a round trip apart, so a release is seen up to half a trip
// sooner than with one load per trip. The first check is not delayed: the
// first load's round trip is longer than the stagger.
__device__ __forceinline__ void mpk_poll_ge_s32(int *p, int target) {
  int a = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  __builtin_amdgcn_s_sleep(10);
  int b = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  while (true) {
    if (a >= target) {
      return;
    }
    a = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (b >= target) {
      return;
    }
    b = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

// Same for two monotonic flags that must both reach `target`: each sample
// reads both, and two samples are in flight.
__device__ __forceinline__ void mpk_poll_ge2_s32(int *p0, int *p1, int target) {
  int a0 = __hip_atomic_load(p0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  int a1 = __hip_atomic_load(p1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  __builtin_amdgcn_s_sleep(10);
  int b0 = __hip_atomic_load(p0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  int b1 = __hip_atomic_load(p1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  while (true) {
    if (a0 >= target && a1 >= target) {
      return;
    }
    a0 = __hip_atomic_load(p0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    a1 = __hip_atomic_load(p1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (b0 >= target && b1 >= target) {
      return;
    }
    b0 = __hip_atomic_load(p0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    b1 = __hip_atomic_load(p1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}
#endif

__device__ __forceinline__ unsigned long long ld_sys_u64(void *addr) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  unsigned long long val;
  asm volatile("global_load_dwordx2 %0, %1, off sc0 sc1\n"
               "s_waitcnt vmcnt(0)"
               : "=v"(val)
               : "v"(addr)
               : "memory");
  return val;
#else
  return *reinterpret_cast<unsigned long long volatile *>(addr);
#endif
}

// Two independent system-scope polls, one wait. `ld_sys_s32` serializes each
// load behind its own vmcnt(0), so a two-flag spin pays two HBM round trips
// per miss. Issue both, then one wait.
__device__ __forceinline__ void ld_sys_s32x2(int *addr0, int *addr1, int &out0,
                                             int &out1) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  int v0, v1;
  asm volatile("global_load_dword %0, %2, off sc0 sc1\n"
               "global_load_dword %1, %3, off sc0 sc1\n"
               "s_waitcnt vmcnt(0)"
               : "=&v"(v0), "=&v"(v1)
               : "v"(addr0), "v"(addr1)
               : "memory");
  out0 = v0;
  out1 = v1;
#else
  out0 = *reinterpret_cast<int volatile *>(addr0);
  out1 = *reinterpret_cast<int volatile *>(addr1);
#endif
}

// The poll idiom the release gates use. MPK_SYS_POLL_LOAD swaps every gate
// from the `nt` hint to a true system-scope read in one place, so the two can
// be compared without touching each site.
// It is a level, not a boolean: 1 converts the three fused-layer gates
// (qkv_epoch / attn_release / routing_ready / layer_release), 2 additionally
// converts the two per-XCD barriers inside MoE and O-proj. The second set
// polls a line its own XCD produced, so it is a weaker case for sc1 and worth
// measuring apart from the first.
#if defined(MPK_SYS_POLL_LOAD) && MPK_SYS_POLL_LOAD >= 1
#define MPK_LD_GATE(p) ld_sys_s32(p)
#else
#define MPK_LD_GATE(p) ld_nt_s32(p)
#endif

#if defined(MPK_SYS_POLL_LOAD) && MPK_SYS_POLL_LOAD >= 2
#define MPK_LD_GATE2(p) ld_sys_s32(p)
#else
#define MPK_LD_GATE2(p) ld_nt_s32(p)
#endif

// Non-temporal store (bypasses cache, writes to memory)
__device__ __forceinline__ void st_nt_u64(unsigned long long int *addr,
                                          unsigned long long int val) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  asm volatile("global_store_dwordx2 %0, %1, off nt\n"
               "s_waitcnt vmcnt(0)"
               :
               : "v"(addr), "v"(val)
               : "memory");
#else
  // NVIDIA: use volatile for non-cached access
  *reinterpret_cast<unsigned long long int volatile *>(addr) = val;
#endif
}

// =============================================================================
// Write-Through (WT) Store for MI300X
// =============================================================================
// sc0=1, sc1=1 on stores → "Coherent_Cache_Bypass" in L2
// Data bypasses L2 entirely, writes directly to HBM/MALL.
// No buffer_wbl2 needed after WT stores — data is already in memory.
// Use s_waitcnt vmcnt(0) to ensure stores complete before signaling.

// Write-through 64-bit store (4x bf16 or 2x float)
__device__ __forceinline__ void st_wt_u64(void *addr,
                                          unsigned long long int val) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  asm volatile("global_store_dwordx2 %0, %1, off sc0 sc1"
               :
               : "v"(addr), "v"(val)
               : "memory");
#else
  *reinterpret_cast<unsigned long long int volatile *>(addr) = val;
#endif
}

// Write-through 128-bit zero store (4x dword = 16 bytes, sc0 sc1).
// Uses global_store_dwordx4 for 4x fewer store instructions vs st_wt_u32.
__device__ __forceinline__ void st_wt_zero128(void *addr) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  typedef unsigned int v4u32 __attribute__((ext_vector_type(4)));
  v4u32 zero = {0u, 0u, 0u, 0u};
  // s_nop 1: a store wider than 8 bytes reads its data VGPRs after it
  // issues; the compiler inserts no wait states after inline asm.
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n\ts_nop 1"
               :
               : "v"(addr), "v"(zero)
               : "memory");
#else
  reinterpret_cast<unsigned int volatile *>(addr)[0] = 0;
  reinterpret_cast<unsigned int volatile *>(addr)[1] = 0;
  reinterpret_cast<unsigned int volatile *>(addr)[2] = 0;
  reinterpret_cast<unsigned int volatile *>(addr)[3] = 0;
#endif
}

// Write-through 128-bit store (4x float), sc0 sc1.
// Same instruction as st_wt_zero128 but with a caller-supplied value. Needed
// wherever one XCD produces f32 data that another XCD consumes: a plain store
// stops in the producing XCD's L2, which is NOT coherent across XCDs (see
// threadfence_gpu below), so the consumer reads whatever its own L2 holds.
// `addr` must be 16-byte aligned.
__device__ __forceinline__ void st_wt_f32x4(void *addr, float4 val) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  typedef unsigned int v4u32 __attribute__((ext_vector_type(4)));
  v4u32 v;
  __builtin_memcpy(&v, &val, 16);
  // s_nop 1: a store wider than 8 bytes reads its data VGPRs after it
  // issues; the compiler inserts no wait states after inline asm.
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n\ts_nop 1"
               :
               : "v"(addr), "v"(v)
               : "memory");
#else
  // float4 has no volatile assignment operator; go component-wise.
  float const *src = reinterpret_cast<float const *>(&val);
  volatile float *dst = reinterpret_cast<volatile float *>(addr);
  dst[0] = src[0];
  dst[1] = src[1];
  dst[2] = src[2];
  dst[3] = src[3];
#endif
}

// Write-through 32-bit store (1x float or 2x bf16)
__device__ __forceinline__ void st_wt_u32(void *addr, unsigned int val) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  asm volatile("global_store_dword %0, %1, off sc0 sc1"
               :
               : "v"(addr), "v"(val)
               : "memory");
#else
  *reinterpret_cast<unsigned int volatile *>(addr) = val;
#endif
}

// Write-through 16-bit store (1x bf16)
__device__ __forceinline__ void st_wt_u16(void *addr, unsigned short val) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  asm volatile("global_store_short %0, %1, off sc0 sc1"
               :
               : "v"(addr), "v"(val)
               : "memory");
#else
  *reinterpret_cast<unsigned short volatile *>(addr) = val;
#endif
}

// Write-through 8-bit store (1x byte)
__device__ __forceinline__ void st_wt_u8(void *addr, uint8_t val) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  asm volatile("global_store_byte %0, %1, off sc0 sc1"
               :
               : "v"(addr), "v"((unsigned)val)
               : "memory");
#else
  *reinterpret_cast<uint8_t volatile *>(addr) = val;
#endif
}

__device__ __forceinline__ int atom_add_release_gpu_s32(int *addr, int val) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  // Inline asm: no compiler-generated buffer_wbl2/buffer_inv around atomic.
  // Ordering provided by explicit threadfence_gpu() before this call.
  // sc0 sc1 required on GFX942 for cross-CU atomic visibility.
  int old_val;
  asm volatile("flat_atomic_add %0, %1, %2 sc0 sc1\n"
               "s_waitcnt vmcnt(0) lgkmcnt(0)"
               : "=v"(old_val)
               : "v"(addr), "v"(val)
               : "memory");
  return old_val;
#else
  int old_val;
  asm volatile("atom.add.release.gpu.s32 %0,[%1],%2;"
               : "=r"(old_val)
               : "l"(addr), "r"(val)
               : "memory");
  return old_val;
#endif
}

// XCD-local counterpart of atom_add_release_gpu_s32: `sc0` without `sc1`.
//
// `sc1` is what carries an atomic through the device-wide coherency point. On
// MI350 the eight XCDs have separate, non-coherent L2s, so an `sc0 sc1` atomic
// must leave the XCD and serialise at that point; an `sc0`-only atomic is
// resolved in the XCD's own L2 and never crosses the die boundary. `sc0` still
// returns the pre-op value and is still atomic against every CU on this XCD,
// which is the whole participant set of an XCD-private barrier.
//
// Only correct for a counter whose writers AND readers are all on one XCD --
// i.e. every access is indexed by that worker's own `xcd_id`. Using it on a
// counter any other XCD touches drops the update into a private L2 where the
// remote reader cannot see it, and the barrier hangs. `MPK_XCD_LOCAL_BARRIER`
// gates each conversion so the pairing can be re-checked per site.
__device__ __forceinline__ int atom_add_xcd_local_s32(int *addr, int val) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  int old_val;
  asm volatile("flat_atomic_add %0, %1, %2 sc0\n"
               "s_waitcnt vmcnt(0) lgkmcnt(0)"
               : "=v"(old_val)
               : "v"(addr), "v"(val)
               : "memory");
  return old_val;
#else
  int old_val;
  asm volatile("atom.add.release.cta.s32 %0,[%1],%2;"
               : "=r"(old_val)
               : "l"(addr), "r"(val)
               : "memory");
  return old_val;
#endif
}

__device__ __forceinline__ unsigned long long int
    atom_add_release_gpu_u64(unsigned long long int *addr,
                             unsigned long long int val) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  // Inline asm: no compiler-generated buffer_wbl2/buffer_inv around atomic.
  // Ordering provided by explicit threadfence_gpu() before this call.
  // sc0 sc1 required on GFX942 for cross-CU atomic visibility.
  unsigned long long int old_val;
  asm volatile("flat_atomic_add_x2 %0, %1, %2 sc0 sc1\n"
               "s_waitcnt vmcnt(0) lgkmcnt(0)"
               : "=v"(old_val)
               : "v"(addr), "v"(val)
               : "memory");
  return old_val;
#else
  unsigned long long int old_val;
  asm volatile("atom.add.release.gpu.u64 %0,[%1],%2;"
               : "=l"(old_val)
               : "l"(addr), "l"(val)
               : "memory");
  return old_val;
#endif
}

__device__ __forceinline__ unsigned long long int
    atom_cas_release_gpu_u64(unsigned long long int *addr,
                             unsigned long long int cmp,
                             unsigned long long int val) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  // Inline asm: no compiler-generated buffer_wbl2/buffer_inv around atomic.
  // Ordering provided by explicit threadfence_gpu() before this call.
  // sc0 sc1 required on GFX942 for cross-CU atomic visibility.
  // flat_atomic_cmpswap_x2 layout: {swap[63:0], compare[63:0]} in 4 VGPRs.
  typedef unsigned long long v2u64 __attribute__((ext_vector_type(2)));
  v2u64 cmp_swap;
  cmp_swap[0] = val; // swap value (low 64 bits) — new value to write
  cmp_swap[1] = cmp; // compare value (high 64 bits) — expected old value
  unsigned long long int old_val;
  asm volatile("flat_atomic_cmpswap_x2 %0, %1, %2 sc0 sc1\n"
               "s_waitcnt vmcnt(0) lgkmcnt(0)"
               : "=v"(old_val)
               : "v"(addr), "v"(cmp_swap)
               : "memory");
  return old_val;
#else
  unsigned long long int old_val;
  asm volatile("atom.cas.release.gpu.b64 %0,[%1],%2,%3;"
               : "=l"(old_val)
               : "l"(addr), "l"(cmp), "l"(val)
               : "memory");
  return old_val;
#endif
}

__device__ __forceinline__ unsigned long long int
    ld_acquire_gpu_u64(unsigned long long int *addr) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
#ifdef MPK_USE_NT_MEMORY
  // Non-temporal load bypasses cache, reads from memory
  return ld_nt_u64(addr);
#elif defined(MPK_USE_RELAXED_ATOMICS)
  return __atomic_load_n(addr, __ATOMIC_RELAXED);
#else
  // HIP/AMD: Use SEQ_CST for cross-XCD visibility on MI300
  return __atomic_load_n(addr, __ATOMIC_SEQ_CST);
#endif
#else
  unsigned long long int val;
  asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(val) : "l"(addr));
  return val;
#endif
}

__device__ __forceinline__ unsigned long long int
    ld_acquire_sys_u64(unsigned long long int *addr) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
#ifdef MPK_USE_RELAXED_ATOMICS
  return __atomic_load_n(addr, __ATOMIC_RELAXED);
#else
  // HIP/AMD: Use SEQ_CST for cross-XCD visibility on MI300
  return __atomic_load_n(addr, __ATOMIC_SEQ_CST);
#endif
#else
  unsigned long long int val;
  asm volatile("ld.acquire.sys.u64 %0, [%1];"
               : "=l"(val)
               : "l"(addr)
               : "memory");
  return val;
#endif
}

__device__ __forceinline__ unsigned long long int
    ld_relaxed_gpu_u64(unsigned long long int *addr) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
#ifdef MPK_USE_NT_MEMORY
  // Non-temporal load bypasses cache, reads from memory
  return ld_nt_u64(addr);
#else
  // HIP/AMD: use __atomic_load_n with relaxed ordering
  return __atomic_load_n(addr, __ATOMIC_RELAXED);
#endif
#else
  unsigned long long int val;
  asm volatile("ld.relaxed.gpu.u64 %0, [%1];" : "=l"(val) : "l"(addr));
  return val;
#endif
}

__device__ __forceinline__ void st_relaxed_gpu_u64(unsigned long long int *addr,
                                                   unsigned long long int val) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
#ifdef MPK_USE_NT_MEMORY
  // Non-temporal store bypasses cache, writes to memory
  st_nt_u64(addr, val);
#else
  // Use RELAXED for stores - threadfence_gpu() after provides ordering
  __atomic_store_n(addr, val, __ATOMIC_RELAXED);
#endif
#else
  asm volatile("st.relaxed.gpu.u64 [%0], %1;" : : "l"(addr), "l"(val));
#endif
}

// Memory fence for GPU scope - ensures all previous memory operations are
// visible Define MPK_DISABLE_THREADFENCE to disable for performance testing
__device__ __forceinline__ void threadfence_gpu() {
#ifdef MPK_DISABLE_THREADFENCE
  // Disabled for performance testing - results may be incorrect
  (void)0;
#elif defined(__HIP_DEVICE_COMPILE__) &&                                       \
    (defined(__HIP_PLATFORM_AMD__) || defined(MIRAGE_AMD_MI300))
  // MI300X: L2 NOT coherent across XCDs — buffer_wbl2 required.
  // Agent scope (sc1) sufficient — no need for system scope (sc0 sc1).
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
  __threadfence();
#endif
}

// =========================================================================
// Intra-XCD (same L2 partition) memory operations.
// On MI300X, all CUs within an XCD share the same 32MB L2 cache.
// Regular stores are immediately visible to regular loads on the same XCD.
// No buffer_wbl2 (L2→HBM writeback) or NT loads needed.
// =========================================================================

// Regular volatile store through L2 — visible to same-XCD CUs immediately
__device__ __forceinline__ void st_local_u64(unsigned long long int *addr,
                                             unsigned long long int val) {
  *((unsigned long long int volatile *)addr) = val;
}

// Regular volatile load from L2 — sees same-XCD stores immediately
__device__ __forceinline__ unsigned long long int
    ld_local_u64(unsigned long long int const *addr) {
  return *((unsigned long long int const volatile *)addr);
}

// Compiler fence — ensures store ordering without buffer_wbl2.
// L2 coherency within an XCD means no hardware fence is needed.
__device__ __forceinline__ void fence_local() {
  asm volatile("" ::: "memory");
}

// Device-scope atomicAdd — sufficient for intra-XCD communication.
// No sc0/sc1 system-scope qualifiers needed.
__device__ __forceinline__ unsigned long long int
    atom_add_local_u64(unsigned long long int *addr,
                       unsigned long long int val) {
  return atomicAdd(addr, val);
}

// Device-scope atomicCAS — sufficient for intra-XCD communication.
__device__ __forceinline__ unsigned long long int
    atom_cas_local_u64(unsigned long long int *addr,
                       unsigned long long int cmp,
                       unsigned long long int val) {
  return atomicCAS(addr, cmp, val);
}

#ifdef MPK_LOCAL_TOPK
// MPK_LOCAL_TOPK (bs=1, 128 experts, XCD-pair MoE map): each router tile
// publishes its logit as one epoch-tagged word, (tag << 16) | bf16 bits, and
// every workgroup rebuilds the routing at the Phase 7b gate instead of waiting
// for a serial TopK completer.
//
// The 128 tag words live at this int offset in the oproj_topk_counters block
// (demo.py grows the block to MPK_LTK_TAG_SLOT + 128 under the flag), and
// routing_ready sits at 10 * 16 in the same block.
constexpr int MPK_LTK_TAG_SLOT = 2048;
constexpr int MPK_LTK_ROUTING_REL = MPK_LTK_TAG_SLOT - 10 * 16;
#ifdef MPK_LTK_EARLY_TAG
// One 128 B line per hardware XCD after the tags: normed-row writer t sets
// word t to mpk_ltk_tag(epoch) once its write-through row stores drained.
// demo.py grows the block to MPK_LTK_NORM_SLOT + 8 * 32 under the flag.
constexpr int MPK_LTK_NORM_SLOT = MPK_LTK_TAG_SLOT + 128;
constexpr int MPK_LTK_NORM_REL = MPK_LTK_NORM_SLOT - 10 * 16;
#endif
// Never 0, so the zero-initialized block cannot satisfy a poll, and
// consecutive layers always differ.
__device__ __forceinline__ unsigned mpk_ltk_tag(int epoch) {
  return 1u + (unsigned)epoch % 65535u;
}
// Selection-order picks and renormalized weights: what the completer carries
// to XCD pair k in its u64 record, and what it writes to topk_weight[k].
__shared__ int s_ltk_sel[8];
__shared__ float s_ltk_w[8];
__shared__ unsigned short s_ltk_logit[128];
#ifdef MPK_ROUTER_OPROJ_PARTIAL
// Router partials, one scratch buffer zeroed once (launch_persistent_kernel):
//   [parity][xcd][24 slots][160 ints]  each O-proj tile's 128 expert partials
//                                      and its sum of squares (slot 23 stays 0)
//   [parity][xcd][288 ints]            each XCD's 129 sums as (value, epoch)
__constant__ int *g_rop_buf;
constexpr int MPK_ROP_XCDS = 8;  // SPX: eight XCDs, one slot row each
constexpr int MPK_ROP_WG_SLOTS = 24;
constexpr int MPK_ROP_WG_INTS = 160;
constexpr int MPK_ROP_AGG_INTS = 288;
constexpr int MPK_ROP_WG_BASE_INTS = 0;
constexpr int MPK_ROP_AGG_BASE_INTS = 2 * 8 * MPK_ROP_WG_SLOTS * MPK_ROP_WG_INTS;
constexpr int MPK_ROP_BUF_INTS = MPK_ROP_AGG_BASE_INTS + 2 * 8 * MPK_ROP_AGG_INTS;
#endif
#endif

#ifdef MPK_OPROJ_TILE_FLAGS
#if defined(MPK_OPROJ_ARRIVE_ONLY) || defined(MPK_ROUTER_XCD_FOLD)
#error "MPK_OPROJ_TILE_FLAGS replaces the O-proj release that these flags modify"
#endif
// One ready word per O-proj tile (the layer epoch), after the LTK tag and
// normed-row words. demo.py grows the block to MPK_OPROJ_TILE_FLAG_SLOT + 256
// under the flag.
constexpr int MPK_OPROJ_TILE_FLAG_SLOT = 2048 + 128 + 8 * 32;
// Called by one full wave. Each lane checks up to three words per trip, all
// three loads in flight together.
__device__ __forceinline__ void mpk_oproj_tile_flag_poll(int *flags, int n,
                                                         int expected) {
  int const lane = threadIdx.x & 63;
  if (n > 192) {
    for (int j = lane; j < n; j += 64) {
      while (ld_sys_s32(flags + j) < expected) {
        __builtin_amdgcn_s_sleep(1);
      }
    }
    return;
  }
  int *const p0 = flags + (lane < n ? lane : 0);
  int *const p1 = flags + (lane + 64 < n ? lane + 64 : 0);
  int *const p2 = flags + (lane + 128 < n ? lane + 128 : 0);
  while (true) {
    int a, b, c;
    asm volatile("global_load_dword %0, %3, off sc0 sc1\n"
                 "global_load_dword %1, %4, off sc0 sc1\n"
                 "global_load_dword %2, %5, off sc0 sc1\n"
                 "s_waitcnt vmcnt(0)"
                 : "=&v"(a), "=&v"(b), "=&v"(c)
                 : "v"(p0), "v"(p1), "v"(p2)
                 : "memory");
    bool const ok = a >= expected && b >= expected && c >= expected;
    if (__builtin_amdgcn_ballot_w64(!ok) == 0) {
      break;
    }
    __builtin_amdgcn_s_sleep(1);
  }
}
#endif
