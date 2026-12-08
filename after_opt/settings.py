import os

TESTEYE_TEAM = int(os.getenv("TESTEYE_TEAM", "0"))

TESTEYE_NT_SERVER = os.getenv("TESTEYE_NT_SERVER", "127.0.0.1")
TESTEYE_NT_PORT = int(os.getenv("TESTEYE_NT_PORT", "5810"))
