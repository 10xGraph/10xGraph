# Backend guidance

- Design the API contract first: routes, status codes, error body, idempotency.
- Put shared state (counters, locks, sessions) in a store all instances can reach, such as Redis. Never keep it in process memory when you run more than one instance.
- For rate limiting, compare token bucket and sliding window. Token bucket allows bursts; sliding window is stricter and costs more memory.
- Make counter updates atomic (a Lua script or a single command), not read-then-write.
- Return `429` with a `Retry-After` header and a stable error body.
- Decide what happens when the store is down: fail open for low-risk routes, fail closed for abusive-traffic targets.
- Emit a metric for every rejected request, labelled by route and client tier.
