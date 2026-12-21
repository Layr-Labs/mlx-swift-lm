"""Check embedded Inkling Metal source, including fragments outside the Swift test registry.

Run with --inventory for one row per storage declarator. Count shared source once,
not once per template specialization. Pointers, casts and rewrite search strings
are not allocations. The Swift suite also checks the assembled kernels.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'Libraries'
PAGED = ROOT / 'MLXLMCommon/ContinuousBatchingV2/Paged'
# The old dimension pattern allowed any non-semicolon text, including nested
# subscripts. Match from the first '[' through the last ']' once; declarations()
# still splits the captured list into individual names and dimensions.
DECL = re.compile(
    r'\bthreadgroup\s+(?:const\s+)?(\w+(?:<[^;<>]+>)?)\s+'
    r'(\w+(?:\s*,\s*\w+)*(?:\s*\[[^;]+\](?:\s*,\s*\w+)*)?)\s*;')
# threadgroup_clear and threadgroup_zero_span come from ThreadgroupScratch; the exit
# and owned forms from Inkling2Scratch.
CALL = re.compile(
    r'threadgroup_(clear_exit|clear|zero_span|zero_exit|zero_owned_arrays|zero_owned)\(([^;{]+?)\);')
IMPL = re.compile(r'\bcbv2::(\w+_impl)\s*<')
OWNER = re.compile(r'\bstatic\s+(?:let|var|func)\s+(\w+)\b')


def strip_comments(text):
    return re.sub(r'/\*.*?\*/|//[^\n]*', lambda m: '\n' * m[0].count('\n'), text, flags=re.S)


def declarations(code):
    for match in DECL.finditer(code):
        line = code.count('\n', 0, match.start()) + 1
        prefix = code[code.rfind('\n', 0, match.start()) + 1:match.start()]
        if 'csOnce(direct, "' in prefix or (prefix.strip() == '"alignas(16)' and match[2].startswith('red[')):
            continue
        for item in re.split(r',\s*(?=\w+\s*(?:\[|$))', match[2]):
            name = re.match(r'\w+', item.strip())[0]
            yield line, name, match[1], item.strip(), match.start()


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def clears(call, target):
    # A sizeof() in the count argument is not the destination of a span.
    if call[1] in ('zero_span', 'zero_owned'):
        destination = call[2].split(',')[0]
    elif call[1] == 'zero_owned_arrays':
        destination = call[2]
    else:
        destination = call[2].split(',', 2)[-1]
    return re.search(r'\b' + target + r'\b', destination)


def impl_body(metal, name):
    """The body of the Metal function a paged wrapper calls, following forwarding
    calls to the function that zeroes the spans; and that function's name."""
    for _ in range(4):
        head = re.search(r'\binline\s+void\s+' + name + r'\s*\(', metal)
        check(head, f'a paged wrapper calls {name}, which pagedattention.metal lacks')
        depth, at = 0, head.end() - 1
        while True:
            depth += {'(': 1, ')': -1}.get(metal[at], 0)
            at += 1
            if depth == 0:
                break
        start = end = metal.index('{', at)
        depth = 0
        while True:
            depth += {'{': 1, '}': -1}.get(metal[end], 0)
            end += 1
            if depth == 0:
                break
        if 'threadgroup_zero_span(' in metal[start:end]:
            return start, end, name
        forward = re.search(r'\b(\w+_impl)\s*<', metal[start:end])
        check(forward, f'{name} neither zeroes its spans nor forwards them')
        name = forward[1]
    raise SystemExit(f'paged forwarding too deep at {name}')


def span_extent(call, body):
    """A span's element count, with its function's constexpr ints substituted."""
    count = call[2].split(',')[1]
    for constant, value in re.findall(r'constexpr\s+int\s+(\w+)\s*=\s*([^;]+);', body):
        count = re.sub(r'\b' + constant + r'\b', '(' + value + ')', count)
    return re.sub(r'\s', '', count)


ANCHOR = re.compile(r'threadgroup_barrier\([^;]*mem_threadgroup[^;]*\);|\bTGB;|threadgroup_clear_exit\([^;]*\);')
SCAFFOLD = re.compile(r'threadgroup_zero_(?:span|exit)\([^;]*\);|if constexpr \([^()]*\)\s*\{|\belse\s*\{|[\s}]')


def zero_exits_follow_barriers(path, code):
    """threadgroup_zero_exit has no barrier: it must follow one, with nothing between
    but other zeroing, closing braces and if constexpr branches."""
    for call in re.finditer(r'threadgroup_zero_exit\(', code):
        anchors = list(ANCHOR.finditer(code, 0, call.start()))
        line = code.count('\n', 0, call.start()) + 1
        check(anchors, f'{path.name}:{line}: threadgroup_zero_exit with no barrier before it')
        between = SCAFFOLD.sub('', code[anchors[-1].end():call.start()])
        check(not between, f'{path.name}:{line}: threadgroup_zero_exit after {between[:60]!r}')


def scan(path, inventory):
    code = strip_comments(path.read_text())
    entries = list(declarations(code))
    if not entries:
        return 0, 0
    # Track shared Swift source fragments separately from inline kernel bodies.
    layer = path.stem == 'Inkling2KernelsLayer'
    experts = path.stem == 'Inkling2KernelsExperts'
    paged = path.stem == 'Inkling2PagedAttentionMetal'
    wrapper = path.stem == 'PagedAttentionKernel'
    dspark = path.stem == 'Inkling2DSpark'
    if wrapper:
        check(code.count('q_smem, red_smem') == 4, 'paged argument forwarding')
        code = strip_comments((PAGED / 'pagedattention.metal').read_text())
        embedded = (ROOT / 'MLXLMCommon/EmbeddedMetalSources.swift').read_text()
        check(code.count('threadgroup_zero_span(') == 6, 'paged span count')
        for call in CALL.finditer(code):
            check(call[0] in embedded, 'missing embedded paged clear')
    if paged:
        check('scratch = scratch_all + sg * (16 * BIAS_STRIDE)' in code, 'paged scratch alias')
        check(code.count('+ split8Zeroing') == 2 and '+ fused8Epilogue.replacingOccurrences' in code,
              'split8 epilogue composition')
    if dspark:
        check(code.count('+ selectionClear') == 2 and 'probabilitySource + selectionClear' in code,
              'both select variants must clear after final reduction')
        check(code.count('+ seedNormBody') == 2 and code.count('+ specPreambleMixBody(') == 2,
              'missing preamble or seed norm body')
    if layer:
        check(code.count('\\(fusedMlpRouterClear)') == 2 and code.count('mixDownZeroing') == 3,
              'router/mix clear composition')
    if experts:
        check(code.count('\\(routerFusedMultiZeroing)') == 3, 'router exit clearing')
    calls = [c for c in CALL.finditer(code) if not paged
             or c.start() < code.index('private static let fused8PrepZeroingAnchor')
             or 'tg_page_act' not in c[2]]
    zero_exits_follow_barriers(path, code)
    arrays = sum('[' in item for _, _, _, item, _ in entries)
    print(path.name, arrays, 'arrays,', len(entries) - arrays, 'scalars', file=sys.stderr)
    for i, (line, name, kind, item, pos) in enumerate(entries):
        target = 'scratch' if paged and name == 'scratch_all' else name
        end = next((p for _, n, _, _, p in entries[i+1:] if n == name), len(code))
        start = pos
        if wrapper:
            # Bind each wrapper array to the partition function it is passed to.
            callee = IMPL.search(strip_comments(path.read_text()), pos)
            check(callee, f'{path.name}:{line}: {name} is not passed to a paged function')
            start, end, bound = impl_body(code, callee[1])
        elif layer and name in ('xs4', 'red', 'mma_out', 'done_cnt') and code.index('private static let mixDownZeroing') < pos < code.index('private static let fusedMlpRouterClear'):
            start, end = code.index('private static let mixDownZeroing'), pos
        elif layer and code.index('private static let fusedMlpRouterClear') < pos < code.index('private static let gateTailScaleReduceKernel'):
            start, end = code.index('private static let fusedMlpRouterClear'), code.index('private static let fusedMlpRouterDeadRowExit')
        elif experts and 'private static let routerFusedMultiZeroing' in code[:pos]:
            start, end = code.index('private static let routerFusedMultiZeroing'), pos
        elif paged and 'static let fused8PrepBody' in code[:pos] and name in ('tg_pf','tg_o','tg_tmax','tg_corr','tg_ps','tg_hm','tg_hl','tg_page_id','tg_page_act'):
            start, end = code.index('private static let split8Zeroing'), code.index('static let fused8Body')
        elif dspark and name == 'smem' and code.index('static func specPreambleMixBody') < pos < code.index('static let seedNormBody'):
            start, end = code.index('specPreambleMixBody('), pos
        elif dspark and name == 'smem' and code.index('static let seedNormKernel') < pos < code.index('static let ctxKVNormRoPEWrite3Kernel'):
            start, end = code.index('static let seedNormBody'), pos
        hits = [code.count('\n', 0, c.start()) + 1 for c in calls
                if start <= c.start() < end and clears(c, target)]
        check(hits, f'{path.name}:{line}: missing clear for {name}')
        # Nothing in the rest of that source literal may use the array after its last zeroing.
        named = [c for c in calls if start <= c.start() < end and clears(c, target)]
        stop = code.find('"""', named[-1].end())
        later = re.search(r'\b' + target + r'\b', code[named[-1].end():end if stop < 0 else min(end, stop)])
        check(not later, f'{path.name}:{line}: {name} is used after its last zeroing, line '
              f'{code.count(chr(10), 0, named[-1].end() + later.start()) + 1 if later else 0}')
        if wrapper:
            # The function's span must cover the whole wrapper declaration.
            extent = re.sub(r'\s', '', item[item.index('[') + 1:item.rindex(']')])
            spans = [span_extent(c, code[start:end]) for c in calls
                     if start <= c.start() < end and clears(c, target)]
            check(extent in spans, f'{path.name}:{line}: {name} spans {spans} miss [{extent}]')
        if inventory:
            owners = OWNER.findall(code, 0, pos) if not wrapper else [bound]
            print(path.name, line, owners[-1] if owners else '-', kind, item, hits, sep='\t')
    return arrays, len(entries) - arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', action='store_true')
    args = parser.parse_args()
    files = sorted(p for p in ROOT.glob('*/Models/Inkling2/**/*') if p.suffix in ('.swift', '.metal'))
    files.append(PAGED / 'PagedAttentionKernel.swift')
    counts = [scan(path, args.inventory) for path in files]
    totals = tuple(map(sum, zip(*counts)))
    print('Total arrays, scalars:', *totals, file=sys.stderr)
    check(totals == (334, 5), 'review changed scratch inventory')


if __name__ == '__main__':
    main()
