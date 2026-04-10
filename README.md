# MPC — Metastable Propositional Calculus

A four-valued logical system grounded in non-equilibrium thermodynamics.
MPC formalises the distinction between what can be *true together* and
what can be *maintained together* under finite energetic and temporal budgets.

Truth values: **c** (committed) · **s** (suspended) · **k** (conflict) · **r** (reset)

---

## Install

```bash
pip install -e .
```

Requires Python ≥ 3.11.  Dependencies: `anthropic`, `mcp`.

---

## MCP server

```bash
export ANTHROPIC_API_KEY=sk-ant-…
mpc-server
```

This starts:
- The MCP server on **stdio** (register it in your Claude desktop config or any MCP client)
- The reference browser UI on **http://localhost:7771**

### MCP tools

| Tool | Description |
|------|-------------|
| `compile_text` | Full MPC analysis: extract hypotheses, assign phases, build compatibility matrix, compute Theorem 6.1 bound |
| `read_claims` | Per-claim phase assignment (c/s/k/r) with barrier heights and rationales |
| `budget_estimate` | Theorem 6.1 bound N_max = O(√(2E\*/αε_min d_avg)) — no API call required |

### Claude desktop config

Add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "mpc": {
      "command": "mpc-server",
      "env": { "ANTHROPIC_API_KEY": "sk-ant-…" }
    }
  }
}
```

---

## Python API

```python
import mpc_core

# Full analysis
result = mpc_core.compile("Your text here…", api_key="sk-ant-…")
print(result.analytical_summary)
for h in result.hypotheses:
    print(f"{h.id} [{h.phase}]  {h.text}")

# Per-claim phase assignment
phases = mpc_core.read_claims(
    ["All ravens are black.", "Some ravens are albino."],
    api_key="sk-ant-…"
)

# Budget theorem (no API call)
est = mpc_core.budget_estimate(N=8, d_avg=2.5, epsilon_min=1.2)
print(est.interpretation)
```

---

## Browser UI

When `mpc-server` is running, open **http://localhost:7771** for:

- **Analyse text** — full MPC analysis with phase cards and energy stats
- **Read claims** — one claim per line, instant phase assignment
- **Energy landscape** — interactive canvas: wells = hypotheses, depth = ΔE,
  budget slider collapses suspended wells in real time
- **Compatibility matrix** — pairwise frustration table
- **Budget calculator** — Theorem 6.1 N_max bound, no API key required
- **About** — framework reference

The browser UI posts to `localhost:7771` (the MCP server's built-in HTTP
proxy).  No CORS problem.  The standalone proxy in `tools/mpc_proxy.py` is
only needed if you want to run `static/index.html` directly from the
filesystem without `mpc-server`.

---

## Tests

```bash
# Arithmetic tests (no API key)
pytest tests/ -v

# Full suite with live API calls
ANTHROPIC_API_KEY=sk-ant-… pytest tests/ -v
```

Fixtures: `tests/fixtures/instrument.txt` (canonical), `simple.txt`, `complex.txt`.

---

## Architecture

```
mpc_core/        Testable pure core — no server dependencies
  compiler.py    compile() · read_claims() · budget_estimate()
  models.py      MPCResult dataclass hierarchy

mpc_server/      MCP layer wrapping mpc_core
  server.py      stdio MCP server + localhost:7771 HTTP UI

static/
  index.html     Six-tab reference UI (single file, zero build step)

tools/
  mpc_proxy.py   Standalone CORS proxy (only for filesystem HTML use)

tests/
  fixtures/      instrument.txt · simple.txt · complex.txt
  test_compiler.py
```

---

## Roadmap

- **v0.1** — Phases 1–5: package structure, compiler, MCP server, reference UI with energy landscape ✓
- **v0.2** — Historical heatmap (Addendum V): track ηᵢ accumulation across reasoning steps, removal cost experiment
- **v0.3** — Spectral Laplacian extension of Theorem 6.1, community-aware N_max bounds

---

## License

MIT
