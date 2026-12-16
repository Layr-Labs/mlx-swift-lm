#!/usr/bin/env python3
import hashlib, json, struct, pathlib, sys

DOMAIN_V1 = b"darkbloom.prefix-block-chain.v1"
DOMAIN_V2 = b"darkbloom.prefix-block-chain.v2.media"
MEDIA_SCOPE_DOMAIN = b"darkbloom.hybrid-media-scope.v1"
MEDIA_SCOPE_PREFIX = "media-v1:"

def u32(n):
    return struct.pack(">I", n)

def block_hash(domain, contract, scope, parent, block_index, tokens, extra_key=None):
    contract_b = contract.encode("utf-8")
    scope_b = scope.encode("utf-8")
    assert len(contract_b) <= 0xFFFFFFFF and len(scope_b) <= 0xFFFFFFFF
    buf = bytearray()
    buf += domain
    buf += u32(len(contract_b)) + contract_b
    buf += u32(len(scope_b)) + scope_b
    buf += parent if parent is not None else bytes(32)
    buf += u32(block_index)
    if extra_key is not None:
        buf += u32(len(extra_key)) + extra_key
    for t in tokens:
        assert 0 <= t <= 0xFFFFFFFF
        buf += u32(t)
    return hashlib.sha256(bytes(buf)).digest()

def v1_chain(tokens, block_size, contract, scope, max_blocks=None):
    count = len(tokens) // block_size
    if max_blocks is not None:
        count = min(count, max(0, max_blocks))
    out = []
    parent = None
    for i in range(count):
        blk = tokens[i * block_size:(i + 1) * block_size]
        h = block_hash(DOMAIN_V1, contract, scope, parent, i, blk)
        out.append(h)
        parent = h
    return out

def media_chain(tokens, block_size, contract, scope, digest, first_media_token, max_blocks=None):
    assert len(digest) == 32
    assert 0 <= first_media_token <= 0xFFFFFFFF
    count = len(tokens) // block_size
    if max_blocks is not None:
        count = min(count, max(0, max_blocks))
    out = []
    parent = None
    extra = digest + u32(first_media_token)
    for i in range(count):
        blk = tokens[i * block_size:(i + 1) * block_size]
        end = (i + 1) * block_size
        if end <= first_media_token:
            h = block_hash(DOMAIN_V1, contract, scope, parent, i, blk)
        else:
            h = block_hash(DOMAIN_V2, contract, scope, parent, i, blk, extra)
        out.append(h)
        parent = h
    return out

def media_scope_binding(digest, cache_salt):
    assert len(digest) == 32
    h = hashlib.sha256()
    h.update(MEDIA_SCOPE_DOMAIN)
    h.update(bytes([0 if cache_salt is None else 1]))
    salt_b = (cache_salt or "").encode("utf-8")
    h.update(struct.pack(">Q", len(salt_b)))
    h.update(salt_b)
    h.update(digest)
    return MEDIA_SCOPE_PREFIX + h.hexdigest()

def hx(b):
    return b.hex()

def tokens4_variant(seed):
    # 15 deterministic tokens: includes 0 and UInt32.max and a large < max.
    base = [0, 4294967295, 2, 3, 4, 5, 6, 7, 8, 9, 4000000000, 11, 12, 13, 14]
    return [((t + seed) & 0xFFFFFFFF) if t not in (0, 4294967295) else t for t in base]

def main():
    out_path = pathlib.Path(sys.argv[1])
    digest_a = hashlib.sha256(b"darkbloom-golden-media-image-A").digest()
    digest_b = hashlib.sha256(b"darkbloom-golden-media-image-B").digest()
    assert digest_a != digest_b

    tokens_bs4 = tokens4_variant(0)
    tokens_unicode = tokens4_variant(5)  # distinct deterministic sequence
    long_scope = "tenant-golden-\u2603-" + "\u65e5\u672c\u8a9e-\u00e9\u00e8\u00ea-\U0001f680-" * 8
    unicode_contract = "agentic/\u65e5\u672c\u8a9e-v1-\U0001f9ea-contract-\u03c0"

    tokens_bs256 = []
    for i in range(800):
        if i == 0:
            v = 0
        elif i == 1:
            v = 4294967295
        elif i == 300:
            v = 4000000000
        elif i == 767:
            v = 4294967294
        else:
            v = (i * 2654435761 + 12345) % 50000
        tokens_bs256.append(v)

    chain_cases = []

    def add_chain(name, bs, contract, scope, tokens, specs):
        v1 = v1_chain(tokens, bs, contract, scope)
        media_cases = []
        for mname, digest, first in specs:
            mh = media_chain(tokens, bs, contract, scope, digest, first)
            # pre-media parity invariant
            for i, h in enumerate(mh):
                if (i + 1) * bs <= first:
                    assert h == v1[i], (name, mname, i)
                else:
                    assert h != v1[i], (name, mname, i)
            media_cases.append({
                "name": mname,
                "identity_digest_hex": hx(digest),
                "first_media_token": first,
                "media_chain_hashes": [hx(x) for x in mh],
            })
        chain_cases.append({
            "name": name,
            "block_size": bs,
            "contract_id": contract,
            "scope_id": scope,
            "tokens": tokens,
            "v1_chain_hashes": [hx(x) for x in v1],
            "media_cases": media_cases,
        })

    add_chain("bs4-agentic-tenant", 4, "agentic/v1", "tenant-golden", tokens_bs4, [
        ("first-0-digest-a", digest_a, 0),
        ("first-0-digest-b", digest_b, 0),
        ("first-3-digest-a", digest_a, 3),
        ("first-3-digest-b", digest_b, 3),
        ("first-4-digest-a", digest_a, 4),
        ("first-4-digest-b", digest_b, 4),
        ("first-5-digest-a", digest_a, 5),
        ("first-5-digest-b", digest_b, 5),
        ("first-8-digest-a", digest_a, 8),
        ("first-8-digest-b", digest_b, 8),
        ("first-11-digest-a", digest_a, 11),
        ("first-12-digest-a", digest_a, 12),
        ("first-14-digest-a", digest_a, 14),
        ("first-15-digest-a", digest_a, 15),
        ("first-u32max-digest-a", digest_a, 4294967295),
    ])
    add_chain("bs4-agentic-scope-b", 4, "agentic/v1", "tenant-other", tokens_bs4, [
        ("first-0-digest-a", digest_a, 0),
        ("first-0-digest-b", digest_b, 0),
        ("first-4-digest-a", digest_a, 4),
        ("first-4-digest-b", digest_b, 4),
    ])
    add_chain("bs4-contract-b-tenant", 4, "agentic/v2", "tenant-golden", tokens_bs4, [
        ("first-4-digest-a", digest_a, 4),
        ("first-4-digest-b", digest_b, 4),
    ])
    add_chain("bs4-unicode-long", 4, unicode_contract, long_scope, tokens_unicode, [
        ("first-0-digest-a", digest_a, 0),
        ("first-0-digest-b", digest_b, 0),
        ("first-3-digest-a", digest_a, 3),
        ("first-4-digest-a", digest_a, 4),
        ("first-8-digest-a", digest_a, 8),
        ("first-12-digest-a", digest_a, 12),
    ])
    add_chain("bs256-agentic-tenant", 256, "agentic/v1", "tenant-golden", tokens_bs256, [
        ("first-0-digest-a", digest_a, 0),
        ("first-0-digest-b", digest_b, 0),
        ("first-255-digest-a", digest_a, 255),
        ("first-255-digest-b", digest_b, 255),
        ("first-256-digest-a", digest_a, 256),
        ("first-256-digest-b", digest_b, 256),
        ("first-257-digest-a", digest_a, 257),
        ("first-257-digest-b", digest_b, 257),
        ("first-512-digest-a", digest_a, 512),
        ("first-512-digest-b", digest_b, 512),
        ("first-767-digest-a", digest_a, 767),
        ("first-768-digest-a", digest_a, 768),
        ("first-800-digest-a", digest_a, 800),
        ("first-u32max-digest-a", digest_a, 4294967295),
    ])

    unicode_salt = "tenant-\u2603-\u65e5\u672c\u8a9e-\u00e9"
    scope_cases = []
    for digest_name, digest in (("digest-a", digest_a), ("digest-b", digest_b)):
        for salt_label, salt in (("nil-salt", None), ("empty-salt", ""), ("tenant-golden", "tenant-golden"), ("unicode-salt", unicode_salt)):
            scope_cases.append({
                "name": f"{salt_label}-{digest_name}",
                "identity_digest_hex": hx(digest),
                "cache_salt": salt,
                "expected_scope": media_scope_binding(digest, salt),
            })

    invalid_cases = [
        {
            "name": "digest-length-31",
            "identity_digest_hex": hx(digest_a[:31]),
            "first_media_token": 0,
            "reason": "identity_digest_must_be_32_bytes",
        },
        {
            "name": "negative-first-media-token",
            "identity_digest_hex": hx(digest_a),
            "first_media_token": -1,
            "reason": "first_media_token_must_be_non_negative",
        },
        {
            "name": "first-media-token-above-u32-max",
            "identity_digest_hex": hx(digest_a),
            "first_media_token": 4294967296,
            "reason": "first_media_token_must_fit_u32",
        },
    ]

    by_name = {c["name"]: c for c in chain_cases}
    def get_media(chain_name, media_name):
        c = by_name[chain_name]
        for m in c["media_cases"]:
            if m["name"] == media_name:
                return m
        raise KeyError((chain_name, media_name))

    cap_specs = [
        ("v1-bs4-cap-2", "bs4-agentic-tenant", None, 2),
        ("v1-bs4-cap-0", "bs4-agentic-tenant", None, 0),
        ("v1-bs4-cap-above-full", "bs4-agentic-tenant", None, 10),
        ("media-bs4-cap-2", "bs4-agentic-tenant", "first-4-digest-a", 2),
        ("media-bs4-cap-0", "bs4-agentic-tenant", "first-4-digest-a", 0),
        ("media-bs4-first-8-cap-1", "bs4-agentic-tenant", "first-8-digest-a", 1),
        ("media-bs256-cap-1", "bs256-agentic-tenant", "first-512-digest-a", 1),
        ("media-bs256-first-256-cap-2", "bs256-agentic-tenant", "first-256-digest-a", 2),
    ]
    cap_cases = []
    for name, chain_name, media_name, max_blocks in cap_specs:
        c = by_name[chain_name]
        bs = c["block_size"]
        full_count = len(c["tokens"]) // bs
        expected_count = min(full_count, max(0, max_blocks))
        if media_name is None:
            hashes = v1_chain(c["tokens"], bs, c["contract_id"], c["scope_id"], max_blocks=max_blocks)
            expected = c["v1_chain_hashes"][:expected_count]
        else:
            m = get_media(chain_name, media_name)
            hashes = media_chain(c["tokens"], bs, c["contract_id"], c["scope_id"], bytes.fromhex(m["identity_digest_hex"]), m["first_media_token"], max_blocks=max_blocks)
            expected = m["media_chain_hashes"][:expected_count]
        assert [hx(x) for x in hashes] == expected
        cap_cases.append({
            "name": name,
            "chain_case": chain_name,
            "media_case": media_name,
            "max_blocks": max_blocks,
            "expected_count": expected_count,
            "expected_hashes": expected,
        })

    cross_checks = [
        {"name": "scope-changes-v1", "left_chain": "bs4-agentic-tenant", "left_media": None, "right_chain": "bs4-agentic-scope-b", "right_media": None, "relation": "all_blocks_differ"},
        {"name": "scope-changes-media", "left_chain": "bs4-agentic-tenant", "left_media": "first-4-digest-a", "right_chain": "bs4-agentic-scope-b", "right_media": "first-4-digest-a", "relation": "all_blocks_differ"},
        {"name": "contract-changes-v1", "left_chain": "bs4-agentic-tenant", "left_media": None, "right_chain": "bs4-contract-b-tenant", "right_media": None, "relation": "all_blocks_differ"},
        {"name": "contract-changes-media", "left_chain": "bs4-agentic-tenant", "left_media": "first-4-digest-a", "right_chain": "bs4-contract-b-tenant", "right_media": "first-4-digest-a", "relation": "all_blocks_differ"},
        {"name": "digest-distinct-bs4-first-0", "left_chain": "bs4-agentic-tenant", "left_media": "first-0-digest-a", "right_chain": "bs4-agentic-tenant", "right_media": "first-0-digest-b", "relation": "same_pre_media_differs_from_media"},
        {"name": "digest-distinct-bs4-first-4", "left_chain": "bs4-agentic-tenant", "left_media": "first-4-digest-a", "right_chain": "bs4-agentic-tenant", "right_media": "first-4-digest-b", "relation": "same_pre_media_differs_from_media"},
        {"name": "digest-distinct-bs256-first-256", "left_chain": "bs256-agentic-tenant", "left_media": "first-256-digest-a", "right_chain": "bs256-agentic-tenant", "right_media": "first-256-digest-b", "relation": "same_pre_media_differs_from_media"},
        {"name": "media-differs-from-v1-after-first-media", "left_chain": "bs4-agentic-tenant", "left_media": "first-4-digest-a", "right_chain": "bs4-agentic-tenant", "right_media": None, "relation": "same_pre_media_differs_from_media"},
        {"name": "unicode-differs-from-ascii", "left_chain": "bs4-unicode-long", "left_media": "first-4-digest-a", "right_chain": "bs4-agentic-tenant", "right_media": "first-4-digest-a", "relation": "all_blocks_differ"},
    ]
    # sanity: validate cross-check relations
    def hashes_for(chain_name, media_name):
        c = by_name[chain_name]
        if media_name is None:
            return [bytes.fromhex(x) for x in c["v1_chain_hashes"]], None
        m = get_media(chain_name, media_name)
        return [bytes.fromhex(x) for x in m["media_chain_hashes"]], m["first_media_token"]
    for cc in cross_checks:
        lh, lt = hashes_for(cc["left_chain"], cc["left_media"])
        rh, rt = hashes_for(cc["right_chain"], cc["right_media"])
        assert len(lh) == len(rh) and len(lh) > 0, cc["name"]
        if cc["relation"] == "all_blocks_differ":
            assert all(a != b for a, b in zip(lh, rh)), cc["name"]
        elif cc["relation"] == "same_pre_media_differs_from_media":
            thresholds = [t for t in (lt, rt) if t is not None]
            assert thresholds, cc["name"]
            assert len(set(thresholds)) == 1, cc["name"]
            th = thresholds[0]
            bs = by_name[cc["left_chain"]]["block_size"]
            assert bs == by_name[cc["right_chain"]]["block_size"]
            assert any((i + 1) * bs > th for i in range(len(lh))), cc["name"]
            for i, (a, b) in enumerate(zip(lh, rh)):
                if (i + 1) * bs <= th:
                    assert a == b, (cc["name"], i)
                else:
                    assert a != b, (cc["name"], i)
        else:
            raise AssertionError(cc["relation"])

    fixture = {
        "schema_version": 2,
        "name": "prefix-media-block-key-v2",
        "block_hash_version": "darkbloom-block-chain-v1",
        "media_block_hash_version": "darkbloom-block-chain-v2-media",
        "v1_domain": DOMAIN_V1.decode("utf-8"),
        "v2_media_domain": DOMAIN_V2.decode("utf-8"),
        "media_scope_domain": MEDIA_SCOPE_DOMAIN.decode("utf-8"),
        "media_scope_prefix": MEDIA_SCOPE_PREFIX,
        "chain_cases": chain_cases,
        "media_scope_binding_cases": scope_cases,
        "invalid_media_key_cases": invalid_cases,
        "max_blocks_cap_cases": cap_cases,
        "cross_checks": cross_checks,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    media_count = sum(len(c["media_cases"]) for c in chain_cases)
    print(f"wrote {out_path}")
    print(f"schema_version=2 chain_cases={len(chain_cases)} media_cases={media_count} scope_binding_cases={len(scope_cases)} invalid_cases={len(invalid_cases)} cap_cases={len(cap_cases)} cross_checks={len(cross_checks)}")

if __name__ == "__main__":
    main()
