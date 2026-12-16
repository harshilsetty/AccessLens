# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `2.0.x` | Yes |
| `< 2.0` | No |

---

## Privacy & Local-Execution Guarantees

- **Local Processing Only**: AccessLens performs all object detection, depth estimation, tracking, and audio generation locally. No camera frames, audio, or telemetry are sent to external cloud APIs.
- **Loopback Default Binding**: By default (`config/default.yaml`), the HTTP/MJPEG/REST server binds strictly to `127.0.0.1`. Do not bind `0.0.0.0` on untrusted networks.
- **Control Endpoint Authentication**: When exposing the HTTP server beyond loopback (such as Mobile Companion mode or remote monitoring), configure `ACCESSLENS_API_TOKEN` so `POST /api/control` enforces constant-time Bearer token authentication (`Authorization: Bearer <token>`).
- **Secrets Hygiene**: Keep credentials (such as RTSP `rtsp://user:pass@...` URLs or `ACCESSLENS_API_TOKEN`) in `.env` or environment variables only — never commit `.env` files.

---

## Reporting a Vulnerability

If you discover a security issue or unsafe defect:

1. **Do not open a public GitHub issue** with exploit details.
2. Report privately via GitHub Security Advisories on [`harshilsetty/AccessLens`](https://github.com/harshilsetty/AccessLens/security/advisories) or contact the maintainer directly.
3. Include reproduction steps, affected modules, and suggested mitigation. You can expect an acknowledgment within **48 hours**.
