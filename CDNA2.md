# CDNA2 (gfx90a / MI250X) build & deploy

C2O + HiSparse on vLLM v0.35.0, verified on 8× MI250X (TP8), C32 × 524,288
context per request.

- Build & deploy guide: [docs/cdna2/BUILD-CDNA2.md](docs/cdna2/BUILD-CDNA2.md)
- Reference launcher (port 8000 default, env-parameterized):
  [examples/deployment/serve-c32-524k-cdna2.sh](examples/deployment/serve-c32-524k-cdna2.sh)
- Release tag: `c2o-cdna2-20261222` · branch: `cdna2`
