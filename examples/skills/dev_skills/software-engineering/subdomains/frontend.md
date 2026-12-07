# Frontend guidance

- Model each screen as a small state machine: idle, loading, success, error, empty.
- Show a clear message for every error. Name what happened and what the user can do next.
- Keep server state (fetched data) apart from UI state (open panels, form drafts).
- Disable a submit button while a request is in flight and handle double clicks.
- For rate-limited APIs, read `Retry-After`, show a countdown and retry once it passes.
- Every control needs a label, a visible focus ring and keyboard support.
- Test on a narrow viewport first, then widen the layout.
