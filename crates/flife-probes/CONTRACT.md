# flife-probes — contract

**Purpose.** FL-001 (`flife-nw7`): qualify the pinned FrankenSuite dependency closure before any product crate
builds on it (plan §12.8, §18.5, gate G0 Stack). Each probe calls the public API a later crate will use and checks
the result against an oracle that does not come from the code under test.

**Inputs.** The committed `Cargo.lock` and `franken-stack.lock` (embedded at build time), an output directory for
the Manim PNGs, and optionally a window poll count.

**Outputs.** One `ProbeReport` per probe: a verdict and the observed evidence. The `flife-probe` binary prints them
as NDJSON lines (`flife.probe.v1`) and exits 0 (no failure), 1 (a probe failed) or 2 (usage).

| Probe | Checks | Oracle |
|---|---|---|
| `closure` | Each suite git source resolves at its `franken-stack.lock` commit; no repo at two commits; one git-sourced copy of all 22 direct single-copy suite packages (`asupersync`, `franken-{decision,evidence,kernel}`, `fmn`, `fmn-{codec,core,frame,geom,render,text}`, `fnp-*`, `fsqlite`, `frankentorch-{api,core,kernel-cpu,runtime}`, `ft-kernel-metal`, `block`) | `franken-stack.lock` |
| `runtime` | Asupersync current-thread runtime joins a spawned task; the lab replays a seeded schedule; FrankenTorch's `Budget` is this crate's `Budget` | Closed-form completion order `[0,5,4,3,2,1]`; the type check |
| `rng` | PCG64DXSM words, `random()`, `advance(1000)`, `SeedSequence` and spawn keys | NumPy 2.5.4 values |
| `array` | Reference-field `(128,128,33)` f32 C/F strides, bytes, broadcast | NumPy 2.5.4 values |
| `tensor` | FrankenTorch CPU `matmul` | Exact integer arithmetic |
| `manim_frame` | `fmn::render` of a seeded 256-dot `DotCloud`, certified mode, camera route, rendered twice | Byte-identical re-render, one published frame, and a digest that differs from an empty-scene control |
| `metal` | Gateway compiles MSL, dispatches 256 threads, reads back `2x+1` | Exact f32 arithmetic |
| `native_input` | The presenter's typed input API: one value of each of the nine `InputEvent` kinds, the bounded queue, the surface states (FL-018) | The pinned `InputEvent` and `PresentationState` enums, matched without a wildcard; nine distinct kind names |
| `native_window` (opt-in) | A real window opens, its typed input is polled, and it closes (FL-018) | Its own `Resized` event reports the requested 320 × 180 points, with nothing dropped |

**Invariants.** No probe reports `qualified` for work it did not do. A missing host capability is `unavailable`; a
capability missing upstream is `gap` with its bead; a wrong answer or an error is `failed`.

**Refusal cases.** A missing output directory or unknown argument is a usage error. A no-clobber render collision
is `failed`, never overwritten.

**Determinism.** Every probe is seeded with 42. The lab, RNG, array and tensor checks are bit-exact. The certified
Manim frame (`820b5378…`) and its empty control (`7ae54c19…`) were byte-identical on macOS arm64 (Apple M5 Ultra)
and Linux x86_64 (AMD EPYC Genoa); see `franken-stack.lock` `[probes]`.

**Validity domain.** The commits in `franken-stack.lock` and the toolchain in `rust-toolchain.toml`. The Metal and
window probes need macOS with a GPU and, for the window, a window server and the main thread.

**Known gaps.** The window probe is not run in `cargo test`, because test threads are not the main thread. At the
FL-043 repin (`franken_manim` `d1e1757b`, `frankentorch` `37e0d05e`) and FL-033's (`franken_manim` `48e4e2ee`, then `315a3058` and `cba60d5c`) and FL-034's (`85294a96`, then `fc2342ee`, `6297988f`, `8c5ea74e`, `2bad6dbf`, `f18b1686`, `95c7dde4`, `bb9b9fec` and `eeb40faf`),
`native_window` is honestly recorded as
`unverified` in `franken-stack.lock` (last qualified 2026-11-09 at `frankentorch` `71bbe52e`, `franken_manim`
`2fe8d299`) because opening a real window takes operator focus. When run, it observes the window's own geometry and
focus events; delivery of posted pointer and key events is qualified by frankentorch's `native_input` test and
FL-018's live Studio test, not by this probe.
