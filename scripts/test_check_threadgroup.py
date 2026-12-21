import unittest

from check_threadgroup import check


class ScratchChecks(unittest.TestCase):
    def test_packed_and_multiline(self):
        self.assertEqual(len(check('a.metal', 'threadgroup float a[4][3],\n b[2], c;', {})), 3)
        self.assertTrue(check('a.swift', 'let s = #"""\nthreadgroup atomic_uint h[N];\n"""#', {}))
        self.assertFalse(check('a.metal', 'threadgroup T* alias; // threadgroup T a[1];', {}))

    def test_locality_and_last_use(self):
        decl = 'alignas(16) threadgroup float a[4];\n'
        clear = 'threadgroup_clear(tid, count, a);\n'
        self.assertFalse(check('a.metal', decl + clear, {}))
        for tail in ('// ' + clear, clear + 'y = a[0];', '"""\nlet b = """\n' + clear,
                     'threadgroup_clear(tid, count, b);', 'kernel void b() { ' + clear + '}',
                     'threadgroup_zero_span(a, 1, tid, count);', decl + clear):
            self.assertTrue(check('a.swift', decl + tail, {}))

    def test_generated_body(self):
        decl = 'alignas(16) threadgroup float a[4];\n'
        clear = r'\(KernelScratch.clear("a"))' + '\n'
        self.assertFalse(check('a.swift', decl + 'a[0] = 1;\n' + clear, {}))
        self.assertTrue(check('a.swift', decl + clear + 'a[0] = 1;\n', {}))

    def test_every_return_after_use_follows_a_wipe(self):
        decl = 'alignas(16) threadgroup float a[4];\n'
        clear = 'threadgroup_clear(tid, n, a);\n'
        self.assertFalse(check('a.metal', decl + 'if (x) return;\na[0] = 1;\n' + clear, {}))
        self.assertTrue(check('a.metal', decl + 'a[0] = 1;\nif (x) return;\n' + clear, {}))
        self.assertFalse(check('a.metal', decl + 'a[0] = 1;\nif (x) {\n' + clear + 'return;\n}\n' + clear, {}))
        generated = r'if (x) { \(KernelScratch.clear("a"))' + '\n return; }\n'
        self.assertFalse(check('a.swift', decl + 'a[0] = 1;\n' + generated + clear, {}))

    def test_entry_initialization_is_optional_and_never_an_exit(self):
        decl = 'alignas(16) threadgroup float a[4];\n'
        init = r'\(KernelScratch.initialize("a"))' + '\n'
        clear = r'\(KernelScratch.clear("a"))' + '\n'
        self.assertFalse(check('a.swift', decl + init + 'a[0] = 1;\n' + clear, {}))
        self.assertTrue(check('a.swift', decl + 'a[0] = 1;\n' + init, {}))

    def test_exception_is_bounded(self):
        decl = 'threadgroup float a[4];'
        rule = {'count': 1, 'reason': 'Cleared by caller.', 'requires': {'cleanup(a)': 1}}
        rules = {'a.swift': {decl + ' | a': rule}}
        self.assertFalse(check('a.swift', decl + 'cleanup(a)', rules))
        self.assertTrue(check('a.swift', decl, rules))
        self.assertTrue(check('a.swift', decl * 2 + 'cleanup(a)', rules))
        rule['reason'] = ''
        self.assertTrue(check('a.swift', decl + 'cleanup(a)', rules))

    def test_reused_barrier_needs_a_proof(self):
        body = ('alignas(16) threadgroup float a[4];\nthreadgroup_barrier(mem_flags::mem_threadgroup);\n'
                + r'\(KernelScratch.clear("a", barrier: false))' + '\n')
        proof = {'count': 1, 'reason': 'The barrier above follows the last use.',
                 'requires': {'threadgroup_barrier(mem_flags::mem_threadgroup);\n': 1}}
        self.assertTrue(check('a.swift', body, {}))
        self.assertFalse(check('a.swift', body, {'a.swift': {'clear barrier: a': proof}}))
        self.assertTrue(check('a.swift', body.replace('\nthreadgroup_barrier', '\nbarrier'),
                              {'a.swift': {'clear barrier: a': proof}}))
        native = body.replace(r'\(KernelScratch.clear("a", barrier: false))', 'threadgroup_zero_arrays(tid, n, a);')
        self.assertTrue(check('a.metal', native, {}))
        self.assertFalse(check('a.metal', native, {'a.metal': {'zero_arrays barrier: a': proof}}))

    def test_prefix_wipe_needs_a_proof(self):
        decls = 'alignas(16) threadgroup float b[4];\nalignas(16) threadgroup half a[64];\n'
        clear = r'\(KernelScratch.clear("a[n * 8] b"))' + '\n'
        proof = {'count': 1, 'reason': 'Writes stay below n * 8.', 'requires': {'a[i] = x;': 1}}
        rules = {'a.swift': {'extent: a[n * 8]': proof}}
        self.assertTrue(check('a.swift', decls + 'a[i] = x;\n' + clear, {}))
        self.assertFalse(check('a.swift', decls + 'a[i] = x;\n' + clear, rules))
        self.assertTrue(check('a.swift', decls + clear, rules))

    def test_wide_stores_need_aligned_storage(self):
        clear = r'\(KernelScratch.clear("a"))'
        self.assertTrue(check('a.swift', 'threadgroup float a[4];\n' + clear, {}))
        self.assertFalse(check('a.swift', 'threadgroup float a[4];\n' + clear.replace('"a"', '"a", width: 4'), {}))
        self.assertFalse(check('a.swift', 'alignas(16) threadgroup float a[4];\n' + clear, {}))
        self.assertFalse(check('a.swift', 'threadgroup float4 a[4];\n' + clear, {}))


if __name__ == '__main__':
    unittest.main()
