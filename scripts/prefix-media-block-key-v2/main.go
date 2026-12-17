// Command prefix-media-block-key-v2 verifies the shared Go/Swift golden
// vectors for the v1 block chain, v2 media-aware block chain and media scope
// binding contracts. It is a standalone reference implementation and does not
// import the coordinator or provider modules.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
)

const (
	wantSchemaVersion    = 2
	wantV1Version        = "darkbloom-block-chain-v1"
	wantV2Version        = "darkbloom-block-chain-v2-media"
	wantV1Domain         = "darkbloom.prefix-block-chain.v1"
	wantV2Domain         = "darkbloom.prefix-block-chain.v2.media"
	wantMediaScopeDomain = "darkbloom.hybrid-media-scope.v1"
	wantMediaScopePrefix = "media-v1:"
)

type fixture struct {
	SchemaVersion         int                   `json:"schema_version"`
	Name                  string                `json:"name"`
	BlockHashVersion      string                `json:"block_hash_version"`
	MediaBlockHashVersion string                `json:"media_block_hash_version"`
	V1Domain              string                `json:"v1_domain"`
	V2MediaDomain         string                `json:"v2_media_domain"`
	MediaScopeDomain      string                `json:"media_scope_domain"`
	MediaScopePrefix      string                `json:"media_scope_prefix"`
	ChainCases            []chainCase           `json:"chain_cases"`
	ScopeBindingCases     []scopeBindingCase    `json:"media_scope_binding_cases"`
	InvalidMediaKeyCases  []invalidMediaKeyCase `json:"invalid_media_key_cases"`
	MaxBlocksCapCases     []capCase             `json:"max_blocks_cap_cases"`
	CrossChecks           []crossCheck          `json:"cross_checks"`
}

type chainCase struct {
	Name          string      `json:"name"`
	BlockSize     int         `json:"block_size"`
	ContractID    string      `json:"contract_id"`
	ScopeID       string      `json:"scope_id"`
	Tokens        []int64     `json:"tokens"`
	V1ChainHashes []string    `json:"v1_chain_hashes"`
	MediaCases    []mediaCase `json:"media_cases"`
}

type mediaCase struct {
	Name              string   `json:"name"`
	IdentityDigestHex string   `json:"identity_digest_hex"`
	FirstMediaToken   int64    `json:"first_media_token"`
	MediaChainHashes  []string `json:"media_chain_hashes"`
}

type scopeBindingCase struct {
	Name              string  `json:"name"`
	IdentityDigestHex string  `json:"identity_digest_hex"`
	CacheSalt         *string `json:"cache_salt"`
	ExpectedScope     string  `json:"expected_scope"`
}

type invalidMediaKeyCase struct {
	Name              string `json:"name"`
	IdentityDigestHex string `json:"identity_digest_hex"`
	FirstMediaToken   int64  `json:"first_media_token"`
	Reason            string `json:"reason"`
}

type capCase struct {
	Name           string   `json:"name"`
	ChainCase      string   `json:"chain_case"`
	MediaCase      *string  `json:"media_case"`
	MaxBlocks      int      `json:"max_blocks"`
	ExpectedCount  int      `json:"expected_count"`
	ExpectedHashes []string `json:"expected_hashes"`
}

type crossCheck struct {
	Name       string  `json:"name"`
	LeftChain  string  `json:"left_chain"`
	LeftMedia  *string `json:"left_media"`
	RightChain string  `json:"right_chain"`
	RightMedia *string `json:"right_media"`
	Relation   string  `json:"relation"`
}

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintf(os.Stderr, "usage: %s <prefix_media_block_key_v2_vectors.json>\n", os.Args[0])
		os.Exit(2)
	}
	raw, err := os.ReadFile(os.Args[1])
	if err != nil {
		fail(err)
	}
	var fx fixture
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&fx); err != nil {
		fail(err)
	}
	if err := verify(&fx); err != nil {
		fail(err)
	}
	mediaCount := 0
	for _, c := range fx.ChainCases {
		mediaCount += len(c.MediaCases)
	}
	fmt.Printf("prefix-media-block-key-v2 verifier: OK\n")
	fmt.Printf("schema_version=%d chain_cases=%d media_cases=%d scope_binding_cases=%d invalid_media_key_cases=%d max_blocks_cap_cases=%d cross_checks=%d\n",
		fx.SchemaVersion, len(fx.ChainCases), mediaCount, len(fx.ScopeBindingCases), len(fx.InvalidMediaKeyCases), len(fx.MaxBlocksCapCases), len(fx.CrossChecks))
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "FAIL:", err)
	os.Exit(1)
}

func checkf(cond bool, format string, args ...any) error {
	if !cond {
		return fmt.Errorf(format, args...)
	}
	return nil
}

func parseDigest(s string) ([]byte, error) {
	b, err := hex.DecodeString(s)
	if err != nil {
		return nil, fmt.Errorf("invalid hex digest: %w", err)
	}
	return b, nil
}

func validateMediaKey(digest []byte, firstMediaToken int64) error {
	if err := checkf(len(digest) == 32, "identity digest must be 32 bytes, got %d", len(digest)); err != nil {
		return err
	}
	if err := checkf(firstMediaToken >= 0, "firstMediaToken must be non-negative, got %d", firstMediaToken); err != nil {
		return err
	}
	if err := checkf(firstMediaToken <= math.MaxUint32, "firstMediaToken must fit UInt32, got %d", firstMediaToken); err != nil {
		return err
	}
	return nil
}

func appendU32(buf *bytes.Buffer, v uint32) {
	var b [4]byte
	binary.BigEndian.PutUint32(b[:], v)
	buf.Write(b[:])
}

func appendLengthPrefixed(buf *bytes.Buffer, data []byte) error {
	if err := checkf(uint64(len(data)) <= math.MaxUint32, "length-prefixed field too long: %d", len(data)); err != nil {
		return err
	}
	appendU32(buf, uint32(len(data)))
	buf.Write(data)
	return nil
}

func hashBlock(domain []byte, contract, scope string, parent []byte, blockIndex uint32, tokens []int64, extraKey []byte) ([]byte, error) {
	if err := checkf(len(parent) == 32, "parent must be 32 bytes, got %d", len(parent)); err != nil {
		return nil, err
	}
	var buf bytes.Buffer
	buf.Write(domain)
	if err := appendLengthPrefixed(&buf, []byte(contract)); err != nil {
		return nil, err
	}
	if err := appendLengthPrefixed(&buf, []byte(scope)); err != nil {
		return nil, err
	}
	buf.Write(parent)
	appendU32(&buf, blockIndex)
	if extraKey != nil {
		if err := appendLengthPrefixed(&buf, extraKey); err != nil {
			return nil, err
		}
	}
	for _, t := range tokens {
		if err := checkf(t >= 0 && t <= math.MaxUint32, "token out of UInt32 range: %d", t); err != nil {
			return nil, err
		}
		appendU32(&buf, uint32(t))
	}
	sum := sha256.Sum256(buf.Bytes())
	return sum[:], nil
}

func cappedCount(tokens []int64, blockSize int, maxBlocks *int) (int, error) {
	if err := checkf(blockSize > 0 && uint64(blockSize) <= math.MaxUint32, "blockSize out of UInt32 range: %d", blockSize); err != nil {
		return 0, err
	}
	count := len(tokens) / blockSize
	if maxBlocks != nil {
		cap := *maxBlocks
		if cap < 0 {
			cap = 0
		}
		if cap < count {
			count = cap
		}
	}
	return count, nil
}

func computeV1Chain(tokens []int64, blockSize int, contract, scope string, maxBlocks *int) ([][]byte, error) {
	count, err := cappedCount(tokens, blockSize, maxBlocks)
	if err != nil {
		return nil, err
	}
	out := make([][]byte, 0, count)
	var parent []byte = make([]byte, 32)
	for i := 0; i < count; i++ {
		h, err := hashBlock([]byte(wantV1Domain), contract, scope, parent, uint32(i), tokens[i*blockSize:(i+1)*blockSize], nil)
		if err != nil {
			return nil, err
		}
		out = append(out, h)
		parent = h
	}
	return out, nil
}

func computeMediaChain(tokens []int64, blockSize int, contract, scope string, digest []byte, firstMediaToken int64, maxBlocks *int) ([][]byte, error) {
	if err := validateMediaKey(digest, firstMediaToken); err != nil {
		return nil, err
	}
	count, err := cappedCount(tokens, blockSize, maxBlocks)
	if err != nil {
		return nil, err
	}
	extra := make([]byte, 0, 36)
	extra = append(extra, digest...)
	var first [4]byte
	binary.BigEndian.PutUint32(first[:], uint32(firstMediaToken))
	extra = append(extra, first[:]...)
	out := make([][]byte, 0, count)
	parent := make([]byte, 32)
	for i := 0; i < count; i++ {
		end := int64(i+1) * int64(blockSize)
		var h []byte
		if end <= firstMediaToken {
			h, err = hashBlock([]byte(wantV1Domain), contract, scope, parent, uint32(i), tokens[i*blockSize:(i+1)*blockSize], nil)
		} else {
			h, err = hashBlock([]byte(wantV2Domain), contract, scope, parent, uint32(i), tokens[i*blockSize:(i+1)*blockSize], extra)
		}
		if err != nil {
			return nil, err
		}
		out = append(out, h)
		parent = h
	}
	return out, nil
}

func mediaScopeBinding(digest []byte, cacheSalt *string) (string, error) {
	if err := validateMediaKey(digest, 0); err != nil {
		return "", err
	}
	h := sha256.New()
	h.Write([]byte(wantMediaScopeDomain))
	if cacheSalt == nil {
		h.Write([]byte{0})
	} else {
		h.Write([]byte{1})
	}
	salt := ""
	if cacheSalt != nil {
		salt = *cacheSalt
	}
	saltBytes := []byte(salt)
	var length [8]byte
	binary.BigEndian.PutUint64(length[:], uint64(len(saltBytes)))
	h.Write(length[:])
	h.Write(saltBytes)
	h.Write(digest)
	return wantMediaScopePrefix + hex.EncodeToString(h.Sum(nil)), nil
}

func hexList(hashes [][]byte) []string {
	out := make([]string, len(hashes))
	for i, h := range hashes {
		out[i] = hex.EncodeToString(h)
	}
	return out
}

func equalHex(actual [][]byte, expected []string) error {
	if len(actual) != len(expected) {
		return fmt.Errorf("hash count mismatch: got %d want %d", len(actual), len(expected))
	}
	for i := range actual {
		if got := hex.EncodeToString(actual[i]); got != expected[i] {
			return fmt.Errorf("hash %d mismatch: got %s want %s", i, got, expected[i])
		}
	}
	return nil
}

func verify(fx *fixture) error {
	if err := checkf(fx.SchemaVersion == wantSchemaVersion, "schema_version must be %d, got %d", wantSchemaVersion, fx.SchemaVersion); err != nil {
		return err
	}
	if err := checkf(fx.Name == "prefix-media-block-key-v2", "unexpected fixture name %q", fx.Name); err != nil {
		return err
	}
	if err := checkf(fx.BlockHashVersion == wantV1Version, "block_hash_version mismatch: %q", fx.BlockHashVersion); err != nil {
		return err
	}
	if err := checkf(fx.MediaBlockHashVersion == wantV2Version, "media_block_hash_version mismatch: %q", fx.MediaBlockHashVersion); err != nil {
		return err
	}
	if err := checkf(fx.V1Domain == wantV1Domain, "v1_domain mismatch: %q", fx.V1Domain); err != nil {
		return err
	}
	if err := checkf(fx.V2MediaDomain == wantV2Domain, "v2_media_domain mismatch: %q", fx.V2MediaDomain); err != nil {
		return err
	}
	if err := checkf(fx.MediaScopeDomain == wantMediaScopeDomain, "media_scope_domain mismatch: %q", fx.MediaScopeDomain); err != nil {
		return err
	}
	if err := checkf(fx.MediaScopePrefix == wantMediaScopePrefix, "media_scope_prefix mismatch: %q", fx.MediaScopePrefix); err != nil {
		return err
	}
	if err := checkf(len(fx.ChainCases) > 0, "fixture has no chain cases"); err != nil {
		return err
	}
	if err := checkf(len(fx.ScopeBindingCases) > 0, "fixture has no scope binding cases"); err != nil {
		return err
	}

	chainByName := map[string]*chainCase{}
	mediaByName := map[string]map[string]*mediaCase{}
	v1Hashes := map[string][][]byte{}
	mediaHashes := map[string]map[string][][]byte{}
	for i := range fx.ChainCases {
		c := &fx.ChainCases[i]
		if err := checkf(chainByName[c.Name] == nil, "duplicate chain case name %q", c.Name); err != nil {
			return err
		}
		chainByName[c.Name] = c
		if err := checkf(c.BlockSize == 4 || c.BlockSize == 256, "chain case %q: expected block_size 4 or 256, got %d", c.Name, c.BlockSize); err != nil {
			return err
		}
		if err := checkf(len(c.Tokens) >= c.BlockSize, "chain case %q: tokens shorter than one block", c.Name); err != nil {
			return err
		}
		v1, err := computeV1Chain(c.Tokens, c.BlockSize, c.ContractID, c.ScopeID, nil)
		if err != nil {
			return fmt.Errorf("chain case %q: %w", c.Name, err)
		}
		if err := equalHex(v1, c.V1ChainHashes); err != nil {
			return fmt.Errorf("chain case %q v1 chain: %w", c.Name, err)
		}
		v1Hashes[c.Name] = v1
		mediaByName[c.Name] = map[string]*mediaCase{}
		mediaHashes[c.Name] = map[string][][]byte{}
		digests := map[string]struct{}{}
		for j := range c.MediaCases {
			m := &c.MediaCases[j]
			if err := checkf(mediaByName[c.Name][m.Name] == nil, "chain case %q: duplicate media case name %q", c.Name, m.Name); err != nil {
				return err
			}
			mediaByName[c.Name][m.Name] = m
			digest, err := parseDigest(m.IdentityDigestHex)
			if err != nil {
				return fmt.Errorf("chain case %q media case %q: %w", c.Name, m.Name, err)
			}
			if err := validateMediaKey(digest, m.FirstMediaToken); err != nil {
				return fmt.Errorf("chain case %q media case %q: %w", c.Name, m.Name, err)
			}
			digests[m.IdentityDigestHex] = struct{}{}
			media, err := computeMediaChain(c.Tokens, c.BlockSize, c.ContractID, c.ScopeID, digest, m.FirstMediaToken, nil)
			if err != nil {
				return fmt.Errorf("chain case %q media case %q: %w", c.Name, m.Name, err)
			}
			if err := equalHex(media, m.MediaChainHashes); err != nil {
				return fmt.Errorf("chain case %q media case %q: %w", c.Name, m.Name, err)
			}
			for k := range media {
				end := int64(k+1) * int64(c.BlockSize)
				if end <= m.FirstMediaToken {
					if err := checkf(bytes.Equal(media[k], v1[k]), "chain case %q media case %q block %d: pre-media hash differs from v1", c.Name, m.Name, k); err != nil {
						return err
					}
				} else {
					if err := checkf(!bytes.Equal(media[k], v1[k]), "chain case %q media case %q block %d: media-overlapping hash equals v1", c.Name, m.Name, k); err != nil {
						return err
					}
				}
			}
			mediaHashes[c.Name][m.Name] = media
		}
		if err := checkf(len(digests) >= 2, "chain case %q: expected at least two distinct identity digests", c.Name); err != nil {
			return err
		}
	}

	uniqueScopes := map[string]struct{}{}
	for _, sc := range fx.ScopeBindingCases {
		digest, err := parseDigest(sc.IdentityDigestHex)
		if err != nil {
			return fmt.Errorf("scope binding case %q: %w", sc.Name, err)
		}
		got, err := mediaScopeBinding(digest, sc.CacheSalt)
		if err != nil {
			return fmt.Errorf("scope binding case %q: %w", sc.Name, err)
		}
		if err := checkf(got == sc.ExpectedScope, "scope binding case %q: got %s want %s", sc.Name, got, sc.ExpectedScope); err != nil {
			return err
		}
		uniqueScopes[got] = struct{}{}
	}
	if err := checkf(len(uniqueScopes) == len(fx.ScopeBindingCases), "scope binding cases must have distinct expected scopes"); err != nil {
		return err
	}

	if err := checkf(len(fx.InvalidMediaKeyCases) == 3, "expected 3 invalid media key cases, got %d", len(fx.InvalidMediaKeyCases)); err != nil {
		return err
	}
	for _, ic := range fx.InvalidMediaKeyCases {
		digest, err := parseDigest(ic.IdentityDigestHex)
		if err != nil {
			return fmt.Errorf("invalid media key case %q: %w", ic.Name, err)
		}
		if err := validateMediaKey(digest, ic.FirstMediaToken); err == nil {
			return fmt.Errorf("invalid media key case %q was accepted by the validator", ic.Name)
		}
	}
	if err := validateMediaKey(make([]byte, 32), math.MaxUint32); err != nil {
		return fmt.Errorf("UInt32.max firstMediaToken must be valid: %w", err)
	}

	for _, cc := range fx.MaxBlocksCapCases {
		c := chainByName[cc.ChainCase]
		if err := checkf(c != nil, "cap case %q references unknown chain case %q", cc.Name, cc.ChainCase); err != nil {
			return err
		}
		maxBlocks := cc.MaxBlocks
		var actual [][]byte
		var full []string
		var err error
		if cc.MediaCase == nil {
			actual, err = computeV1Chain(c.Tokens, c.BlockSize, c.ContractID, c.ScopeID, &maxBlocks)
			full = c.V1ChainHashes
		} else {
			m := mediaByName[c.Name][*cc.MediaCase]
			if err := checkf(m != nil, "cap case %q references unknown media case %q", cc.Name, *cc.MediaCase); err != nil {
				return err
			}
			digest, derr := parseDigest(m.IdentityDigestHex)
			if derr != nil {
				return fmt.Errorf("cap case %q: %w", cc.Name, derr)
			}
			actual, err = computeMediaChain(c.Tokens, c.BlockSize, c.ContractID, c.ScopeID, digest, m.FirstMediaToken, &maxBlocks)
			full = m.MediaChainHashes
		}
		if err != nil {
			return fmt.Errorf("cap case %q: %w", cc.Name, err)
		}
		if err := checkf(len(actual) == cc.ExpectedCount, "cap case %q: count %d want %d", cc.Name, len(actual), cc.ExpectedCount); err != nil {
			return err
		}
		if err := equalHex(actual, cc.ExpectedHashes); err != nil {
			return fmt.Errorf("cap case %q: %w", cc.Name, err)
		}
		fullCount := len(c.Tokens) / c.BlockSize
		wantCount := fullCount
		if maxBlocks < 0 {
			wantCount = 0
		} else if maxBlocks < wantCount {
			wantCount = maxBlocks
		}
		if err := checkf(cc.ExpectedCount == wantCount, "cap case %q: expected_count %d want %d", cc.Name, cc.ExpectedCount, wantCount); err != nil {
			return err
		}
		for i := range cc.ExpectedHashes {
			if err := checkf(i < len(full) && cc.ExpectedHashes[i] == full[i], "cap case %q: expected_hashes not a prefix of full case at %d", cc.Name, i); err != nil {
				return err
			}
		}
	}

	for _, x := range fx.CrossChecks {
		lh, lt, err := resolveHashes(x.LeftChain, x.LeftMedia, chainByName, v1Hashes, mediaHashes)
		if err != nil {
			return fmt.Errorf("cross check %q left: %w", x.Name, err)
		}
		rh, rt, err := resolveHashes(x.RightChain, x.RightMedia, chainByName, v1Hashes, mediaHashes)
		if err != nil {
			return fmt.Errorf("cross check %q right: %w", x.Name, err)
		}
		if err := checkf(len(lh) == len(rh) && len(lh) > 0, "cross check %q: hash lengths differ or empty", x.Name); err != nil {
			return err
		}
		switch x.Relation {
		case "all_blocks_differ":
			for i := range lh {
				if err := checkf(!bytes.Equal(lh[i], rh[i]), "cross check %q: block %d unexpectedly equal", x.Name, i); err != nil {
					return err
				}
			}
		case "same_pre_media_differs_from_media":
			var threshold *int64
			if lt != nil {
				threshold = lt
			}
			if rt != nil {
				if threshold != nil && *threshold != *rt {
					return fmt.Errorf("cross check %q: differing first_media_token thresholds", x.Name)
				}
				threshold = rt
			}
			if threshold == nil {
				return fmt.Errorf("cross check %q: relation requires a media side", x.Name)
			}
			lc, rc := chainByName[x.LeftChain], chainByName[x.RightChain]
			if lc.BlockSize != rc.BlockSize {
				return fmt.Errorf("cross check %q: block sizes differ", x.Name)
			}
			hasOverlap := false
			for i := range lh {
				end := int64(i+1) * int64(lc.BlockSize)
				if end <= *threshold {
					if err := checkf(bytes.Equal(lh[i], rh[i]), "cross check %q: pre-media block %d differs", x.Name, i); err != nil {
						return err
					}
				} else {
					hasOverlap = true
					if err := checkf(!bytes.Equal(lh[i], rh[i]), "cross check %q: media block %d unexpectedly equal", x.Name, i); err != nil {
						return err
					}
				}
			}
			if err := checkf(hasOverlap, "cross check %q: no media-overlapping block", x.Name); err != nil {
				return err
			}
		default:
			return fmt.Errorf("cross check %q: unknown relation %q", x.Name, x.Relation)
		}
	}
	return nil
}

func resolveHashes(chainName string, mediaName *string, chains map[string]*chainCase, v1 map[string][][]byte, media map[string]map[string][][]byte) ([][]byte, *int64, error) {
	if chains[chainName] == nil {
		return nil, nil, fmt.Errorf("unknown chain case %q", chainName)
	}
	if mediaName == nil {
		return v1[chainName], nil, nil
	}
	m := media[chainName][*mediaName]
	if m == nil {
		return nil, nil, fmt.Errorf("unknown media case %q", *mediaName)
	}
	var first int64
	for _, mc := range chains[chainName].MediaCases {
		if mc.Name == *mediaName {
			first = mc.FirstMediaToken
			break
		}
	}
	return m, &first, nil
}
