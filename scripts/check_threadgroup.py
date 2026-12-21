#!/usr/bin/env python3
"""Check Metal threadgroup scratch, including kernel sources in Swift strings.

Run from the SDK root. Every threadgroup declaration must be zeroed after its
last use: `threadgroup_clear`, `threadgroup_zero_arrays`, `threadgroup_zero_span`
or `KernelScratch.clear`, and every `return;` after its first use must directly
follow such a wipe. That exit wipe is what keeps request data from
outliving the threadgroup. A kernel that reads storage before writing it zeroes
it at entry with `KernelScratch.initialize`; storage it writes first needs
nothing at entry.

Four shortcuts need a proof in the allowlist: a wipe without its own barrier
(`barrier: false`, `threadgroup_zero_arrays`), which must name the existing
barrier that follows every use; a per-thread wipe (`KernelScratch.owned`), which
must name the barrier after every other thread's last use and show that the
calls cover every element; a wipe of only a prefix (`"name[count]"`), which
must show the kernel writes nothing past it; and storage whose wipe sits in
another literal or fragment.

Proofs are keyed by path, text and occurrence count, and name source text
(`requires`) that must still be present. This is a lexical check: it cannot
evaluate Swift substitutions, launch geometry or barrier convergence, so each
proof states those conditions in words.
"""
import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


DECL = re.compile(
    r'\bthreadgroup\s+(?:(?:volatile|const|alignas\(\d+\))\s+)*'
    r'[\w:]+(?:\s*<[^;{}>]+>)?\s+'
    r'((?:\w+\s*(?:\[[^;\]]*\]\s*)*\s*,\s*)*\w+\s*(?:\[[^;\]]*\]\s*)*)'
    r'(?:=[^;]*)?;')
CALL = re.compile(
    r'\bthreadgroup_(clear|zero_span|zero_arrays|zero_array)\s*\(([^;]*)\)\s*;'
    r'|\bKernelScratch\.(clear|initialize|owned)\(((?:"[^"\n]*"|[^"()\n]|\([^()\n]*\))*)\)')


def helper_items(args, first=False):
    """[(name, count or None)] from the string literals of a KernelScratch call.
    `owned` names its storage in the first literal only (the others are its index and type)."""
    items = []
    for text in re.findall(r'"([^"\n]*)"', args)[:1 if first else None]:
        depth, item = 0, ''
        for ch in text + ' ':
            depth += (ch == '[') - (ch == ']')
            if ch == ' ' and depth == 0:
                if item:
                    m = re.fullmatch(r'(\w+)(?:\[(.*)\])?', item)
                    items.append((m[1], m[2]) if m else (item, None))
                item = ''
            else:
                item += ch
    return items


def helper_options(args, kind='clear'):
    if kind == 'owned':
        return {'barrier': True, 'width': 0}
    return {'barrier': 'barrier: false' not in args,
            'width': int((re.search(r'width:\s*(\d+)', args) or [0, 16])[1])}


def strip(source):
    source = re.sub(r'/\*.*?\*/|//[^\n]*', lambda m: '\n' * m[0].count('\n'), source, flags=re.S)
    source = re.sub(r'(?m)^.*(?:#expect\(|\.contains\("threadgroup |\.range\(of: "threadgroup ).*$',
                    '', source)
    return source.replace(r'\n', ' ').replace(r'\t', ' ')


def call_names(call, signature=''):
    if call[3] is not None:
        return [n for n, _ in helper_items(call[4], call[3] == 'owned')]
    if call[1] in ('clear', 'zero_arrays'):
        return [x.strip() for x in call[2].split(',')[2:]]
    if call[1] == 'zero_span' and '[' in signature:
        # Partial spans need an explicit review of their extent.
        return []
    return [call[2].split(',')[0].strip().lstrip('&')]


def inspect(source):
    """Yield (line, declaration, name, exit_ok) for each storage object."""
    source = strip(source)
    calls = list(CALL.finditer(source))
    for match in DECL.finditer(source):
        signature = ' '.join(match[0].split())
        for item in re.sub(r'\[[^\]]*\]', '', match[1]).split(','):
            name = item.strip()
            # Never let another Swift literal or another kernel pay for this one.
            stop = re.search(r'"""|\bkernel\s+void\b|\bthreadgroup\s+\w+\s+'
                             + re.escape(name) + r'\s*\[', source[match.end():])
            end = match.end() + stop.start() if stop else len(source)
            exit_call = None
            for call in calls:
                if not match.end() <= call.start() < end or call[3] == 'initialize':
                    continue
                if name in call_names(call, signature):
                    exit_call = call
            word = re.compile(r'\b' + re.escape(name) + r'\b')
            exit_ok = bool(exit_call and not word.search(source, exit_call.end(), end))
            if exit_ok:
                exit_ok = not early_exit(source, calls, name, word, match.end(), exit_call.start())
            yield source.count('\n', 0, match.start()) + 1, signature, name, exit_ok


def early_exit(source, calls, name, word, start, stop):
    """True if a `return;` after the first use of `name` and before its final
    wipe does not directly follow a wipe that names it."""
    uses = [u.start() for u in word.finditer(source, start, stop)
            if not any(c.start() <= u.start() < c.end() for c in calls)]
    if not uses:
        return False
    for ret in re.finditer(r'\breturn\s*;', source[uses[0]:stop]):
        at = uses[0] + ret.start()
        before = [c for c in calls if c.end() <= at and c[3] != 'initialize'
                  and not source[c.end():at].strip(' \t\n)')]
        if not any(name in call_names(c) for c in before):
            return True
    return False


def shortcuts(source):
    """(position, proof key, names, options) for each call that needs a proof."""
    for call in CALL.finditer(source):
        if call[3] is not None:
            items = helper_items(call[4], call[3] == 'owned')
            options = helper_options(call[4], call[3])
            names = ' '.join(n for n, _ in items)
            if call[3] == 'owned':
                # A per-thread wipe without a barrier: the proof names the barrier after
                # every other thread's last use and shows the calls cover every element.
                yield call.start(), f'owned: {names}', names, options
                continue
            if not options['barrier']:
                yield call.start(), f'{call[3]} barrier: {names}', names, options
            for name, count in items:
                if count is not None:
                    yield call.start(), f'extent: {name}[{count}]', name, options
            yield call.start(), None, names, options
        elif call[1] == 'zero_arrays':
            names = ' '.join(call_names(call))
            yield call.start(), f'zero_arrays barrier: {names}', names, {'width': 0}


def declarations(source):
    """(position, name, 16-byte aligned) for every declaration."""
    for match in DECL.finditer(source):
        ok = (source[max(0, match.start() - 32):match.start()].rstrip().endswith('alignas(16)')
              or bool(re.match(r'threadgroup\s+(?:uint4|float4|int4)\s', match[0])))
        for item in re.sub(r'\[[^\]]*\]', '', match[1]).split(','):
            yield match.start(), item.strip(), ok


def proven(rules, path, key, counts, source):
    counts[key] += 1
    entry = rules.get(path, {}).get(key, {})
    return (counts[key] <= entry.get('count', 0) and entry.get('reason', '').strip()
            and all(source.count(token) >= count for token, count in entry.get('requires', {}).items()))


def check(path, source, rules):
    counts = Counter()
    errors = []
    for line, declaration, name, exit_ok in inspect(source):
        key = f'{declaration} | {name}'
        if not exit_ok and not proven(rules, path, key, counts, source):
            errors.append(f'{path}:{line}: check scratch clear for {name}: {declaration}')
    stripped = strip(source)
    decls = list(declarations(stripped))
    for position, key, names, options in shortcuts(stripped):
        if key is not None:
            if not proven(rules, path, key, counts, source):
                errors.append(f'{path}: prove {key}')
            continue
        if options['width'] != 16:
            continue
        for name in names.split():
            # The declaration the call clears: the closest one before it.
            prior = [ok for at, n, ok in decls if n == name and at < position]
            # A source derived from a later declaration (an edited copy) shares it.
            prior = prior[-1:] or [ok for at, n, ok in decls if n == name]
            if not prior or not all(prior):
                errors.append(f'{path}: {name} needs a visible alignas(16) declaration '
                              'for 16-byte stores; otherwise pass width: 4 or 2')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allowlist', type=Path, default=Path(__file__).with_name('threadgroup_allowlist.json'))
    args = parser.parse_args()
    rules = json.loads(args.allowlist.read_text())
    files = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others',
                                     '--exclude-standard', '--', '*.metal', '*.swift']).decode().split('\0')
    errors = []
    total = 0
    for path in filter(None, files):
        if '/Inkling2/' in path or Path(path).name.startswith('Inkling'):
            # These sources have their own Inkling kernel suite.
            continue
        source = Path(path).read_text()
        if 'threadgroup' in source:
            total += sum(1 for _ in inspect(source))
            errors.extend(check(path, source, rules))
    for error in errors:
        print(error)
    print(f'{total} scratch declarations; {len(errors)} unmatched')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
