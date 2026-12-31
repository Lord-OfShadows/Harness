---
name: go-tests
description: Running and reading Go tests; use when a Go repository's tests fail or a fix needs checking.
---
- `run_tests` runs the repository's test command; pass a package as the target
  (for example `./internal/coordinator/`) to run only that package.
- A failing test prints `--- FAIL: TestName` followed by the file and line of the
  failed check. Read that test first: it says what the code is expected to do.
- `(cached)` in the output means Go reused an earlier result because nothing changed.
- Table-driven tests list their cases in a slice; the failing case's name is printed
  after the test name, as `TestName/case_name`.
- After a fix, run the package's tests, then all tests (`./...`), before answering.
