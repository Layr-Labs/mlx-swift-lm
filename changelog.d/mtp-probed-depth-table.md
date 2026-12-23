### MTP: a depth table beside the request probe

`CBv2MTPConfig.probedDraftTokensByDecodeRows`: with `requestProbeDepth`, a lone
request keeps its probe (within the first entry) and two or more rows draft at
the entry for their number. Until now the probe left company without drafts, and
a depth by rows meant giving the probe up. nil, the default, changes nothing.
