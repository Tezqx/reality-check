"""One Reality Check backend, two doors, one shared state:

  http://127.0.0.1:8001   laptop: web UI, dashboard, simulator (no certificate warnings)
  https://<lan-ip>:8443   phone: camera page (browsers only allow the camera over HTTPS)

    python backend/serve.py            (run python backend/make_cert.py once first)
Table size etc. via RC_* env vars, e.g. RC_TABLE_W=1550 RC_TABLE_H=800 RC_BASE_Y=400.
"""
import asyncio
import sys
from pathlib import Path

import uvicorn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from app import app  # noqa: E402


async def main():
    servers = [uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8001, log_level="warning"))]
    cert, key = HERE / "certs" / "cert.pem", HERE / "certs" / "key.pem"
    if cert.exists() and key.exists():
        servers.append(uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=8443, log_level="warning",
                                                     ssl_certfile=str(cert), ssl_keyfile=str(key))))
    else:
        print("no certificate: phone camera page disabled (run python backend/make_cert.py)")
    print("laptop  http://127.0.0.1:8001/   (dashboard)")
    if len(servers) > 1:
        print("phone   https://<this laptop's Wi-Fi IP>:8443/phone")
    await asyncio.gather(*(s.serve() for s in servers))


if __name__ == "__main__":
    asyncio.run(main())
