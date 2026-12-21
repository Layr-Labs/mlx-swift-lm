import MLXLMCommon

/// Exit cleanup for Inkling 2 Metal kernels, with fewer barriers than
/// `threadgroup_clear`.
///
/// `metalSource` is `ThreadgroupScratch.metalSource` plus four helpers built on its
/// `threadgroup_zero_array`. Use it in place of `ThreadgroupScratch.metalSource` in a
/// kernel header. Both parts have include guards.
///
/// `threadgroup_clear` puts a barrier on each side of the zeroing so the kernel can
/// keep using threadgroup memory afterwards. At a threadgroup's exit nothing follows:
/// the threadgroup holds its threadgroup memory until its last thread exits, so
/// nothing can read the memory before the zeroing stores land. These helpers zero
/// the same bytes and leave out the closing barrier:
///
/// - `threadgroup_clear_exit`: one barrier, then the zeroing.
/// - `threadgroup_zero_exit`: no barrier. Every thread calls it directly after an
///   existing barrier that follows the arrays' last use.
/// - `threadgroup_zero_owned`: one element, from the only thread that still uses it,
///   after that thread's last use.
/// - `threadgroup_zero_owned_arrays`: whole arrays, from the only thread that still
///   uses them, after that thread's last use.
///
/// The zeroing is still at exit, after the last use. Clearing at kernel entry instead
/// would leave request data in threadgroup memory after the threadgroup exits.
enum Inkling2Scratch {
    static let metalSource =
        ThreadgroupScratch.metalSource + """
            #ifndef INKLING2_SCRATCH_EXIT
            #define INKLING2_SCRATCH_EXIT

            // Zero whole alignas(16) arrays after one barrier. Every thread calls it once,
            // after the arrays' last use, where no thread touches them again before it exits.
            template <typename... Arrays>
            inline void threadgroup_clear_exit(
                const uint lid, const uint threads, threadgroup Arrays&... arrays) {
              metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
              const int cleared[] = {0, (threadgroup_zero_array(arrays, lid, threads), 0)...};
              (void)cleared;
            }

            // Zero whole alignas(16) arrays with no barrier. Every thread calls it once,
            // directly after a barrier that follows the arrays' last use, where no thread
            // touches them again before it exits.
            template <typename... Arrays>
            inline void threadgroup_zero_exit(
                const uint lid, const uint threads, threadgroup Arrays&... arrays) {
              const int cleared[] = {0, (threadgroup_zero_array(arrays, lid, threads), 0)...};
              (void)cleared;
            }

            // Zero one element with no barrier, from the only thread that still uses it,
            // after its last use. Lanes that zero adjacent elements store together.
            template <typename T>
            inline void threadgroup_zero_owned(threadgroup T* scratch, const uint index) {
              volatile threadgroup T* values = scratch;
              values[index] = T(0);
            }

            // Zero whole alignas(16) arrays with no barrier, from the only thread that still
            // uses them, after its last use.
            template <typename... Arrays>
            inline void threadgroup_zero_owned_arrays(threadgroup Arrays&... arrays) {
              const int cleared[] = {0, (threadgroup_zero_array(arrays, 0u, 1u), 0)...};
              (void)cleared;
            }

            #endif

            """
}
