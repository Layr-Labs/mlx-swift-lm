### Optional fair-share scheduling for Qwen4-35B-A3B

An explicit scheduling policy can rotate fixed-grid prompt work among up to three
ordinary text requests on persistent native MTP engines. The release scheduler
remains the default. The first-token deadline forecast declines while the
fair-share configuration is active.
