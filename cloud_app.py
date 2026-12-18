"""Streamlit Cloud entrypoint; API remains on local loopback."""
import os
import runpy
import socket
import ssl
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
API = "http://127.0.0.1:18080"
os.environ["API_URL"] = API

@st.cache_resource
def start_api():
    env = os.environ.copy()
    for key in ("GIGACHAT_CREDENTIALS", "GIGACHAT_MODEL", "GIGACHAT_SCOPE", "GIGACHAT_CA_BUNDLE_FILE", "MOCK_LLM"):
        try:
            value = st.secrets.get(key)
        except (FileNotFoundError, KeyError):
            value = None
        if value is not None:
            env[key] = str(value)
    if not env.get("GIGACHAT_CA_BUNDLE_FILE"):
        env["GIGACHAT_CA_BUNDLE_FILE"] = str(ROOT / "russian_trusted_root_ca.crt")
    return subprocess.Popen([sys.executable, "-m", "src.api", "--host", "127.0.0.1", "--port", "18080"], cwd=ROOT, env=env)

@st.cache_resource
def diagnose_tls():
    # Only public GigaChat endpoints; never send credentials or request data.
    for host, port in (("ngw.devices.sberbank.ru", 9443), ("api.giga.chat", 443)):
        try:
            with socket.create_connection((host, port), timeout=6) as conn:
                print(f"[connection-check] {host}:{port} TCP=ok", flush=True)
                context = ssl.create_default_context(cafile=str(ROOT / "russian_trusted_root_ca.crt"))
                with context.wrap_socket(conn, server_hostname=host):
                    print(f"[connection-check] {host}:{port} TLS=ok", flush=True)
        except ssl.SSLCertVerificationError as exc:
            print(f"[connection-check] {host}:{port} TLS=certificate_error code={exc.verify_code}", flush=True)
        except (OSError, TimeoutError) as exc:
            print(f"[connection-check] {host}:{port} failure={type(exc).__name__}", flush=True)
    return True


diagnose_tls()
process = start_api()
if process.poll() is not None:
    st.error("Не удалось запустить API. Перезапустите приложение и проверьте журналы Streamlit Cloud.")
    st.stop()
for _ in range(120):
    try:
        with urllib.request.urlopen(API + "/api/health", timeout=1) as response:
            if response.status == 200:
                break
    except (OSError, TimeoutError):
        time.sleep(0.5)
else:
    st.error("API не запустился за отведённое время. Проверьте журналы Streamlit Cloud.")
    st.stop()
runpy.run_path(str(ROOT / "frontend" / "app.py"), run_name="__main__")
