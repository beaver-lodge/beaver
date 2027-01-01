# Beaver 2.0 Browser WASM/JS IR Studio

Zero-backend browser studio running MoonBit `beaver-core` directly in the browser
(RFC 0001 Decision D & Phase 3).

## Build & Launch

```bash
cd core
moon build --target js --release wasm_api
moon build --target wasm-gc --release wasm_api

# Serve `core/` over HTTP (required for ES modules)
python3 -m http.server 8080
# Open http://localhost:8080/web/
```

## Headless Smoke Verification (Node.js)

```bash
node core/web/smoke_test.mjs
```
