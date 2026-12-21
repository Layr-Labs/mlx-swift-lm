/// Metal helpers that zero a kernel's threadgroup arrays before the threadgroup
/// exits, so request data does not stay in threadgroup memory.
///
/// Prepend `metalSource` to a kernel's `header`. It has an include guard, so a
/// kernel whose header pieces both carry it still compiles. It ends in a newline
/// because MLX appends the kernel signature to the header directly. A bundled
/// `.metal` file carries the same text verbatim (`pagedattention.metal` does).
public enum ThreadgroupScratch {
    public static let metalSource = """
        #ifndef MLXLM_THREADGROUP_CLEAR
        #define MLXLM_THREADGROUP_CLEAR
        #include <metal_stdlib>

        // Zero every byte of an alignas(16) threadgroup array: 16-byte stores, then a
        // byte tail. Volatile keeps the compiler from dropping stores no thread reads.
        template <typename T, int N>
        inline void threadgroup_zero_array(
            threadgroup T (&array)[N], const uint lid, const uint threads) {
          constexpr uint n_bytes = sizeof(array);
          constexpr uint n_vectors = n_bytes / 16;
          constexpr uint n_tail = n_bytes % 16;
          auto vectors = reinterpret_cast<volatile threadgroup uint4*>(&array);
          for (uint i = lid; i < n_vectors; i += threads) {
            vectors[i] = uint4(0);
          }
          auto tail = reinterpret_cast<volatile threadgroup uchar*>(&array) + n_vectors * 16;
          for (uint i = lid; i < n_tail; i += threads) {
            tail[i] = 0;
          }
        }

        // Zero `count` elements at `scratch`, an array passed as a pointer. It has no
        // barriers: call it between two barriers, from every thread of the threadgroup.
        template <typename T>
        inline void threadgroup_zero_span(
            threadgroup T* scratch, const uint count, const uint lid, const uint threads) {
          volatile threadgroup T* values = scratch;
          for (uint i = lid; i < count; i += threads) {
            values[i] = T(0);
          }
        }

        // Zero whole arrays after their last use. Every thread calls it once; lid is its
        // index and threads is the threadgroup size. One barrier first, so no thread still
        // reads them. None after: the arrays are not used again, so no later access needs
        // ordering against these stores.
        template <typename... Arrays>
        inline void threadgroup_clear(
            const uint lid, const uint threads, threadgroup Arrays&... arrays) {
          metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
          const int cleared[] = {0, (threadgroup_zero_array(arrays, lid, threads), 0)...};
          (void)cleared;
        }

        // threadgroup_clear without its barrier, for a kernel whose own threadgroup
        // barrier already follows every use of the arrays.
        template <typename... Arrays>
        inline void threadgroup_zero_arrays(
            const uint lid, const uint threads, threadgroup Arrays&... arrays) {
          const int cleared[] = {0, (threadgroup_zero_array(arrays, lid, threads), 0)...};
          (void)cleared;
        }

        #endif

        """
}
