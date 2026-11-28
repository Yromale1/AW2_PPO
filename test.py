import subprocess

from advancewars_env import AdvanceWarsEnv

HOST, PORT = "127.0.0.1", 5000
WIN_FRAME = 0xFFFFFFFF  # Special frame indicating a win message
EXIT_FRAME = 0x11111111

def recv_exact(sock, size):
    buf = b""
    while len(buf) < size:
        data = sock.recv(size - len(buf))
        if not data:
            return None
        buf += data
    return buf


env = AdvanceWarsEnv()

with env.socket as s:
    s.bind((HOST, PORT))
    s.listen(1)
    print(f"Listening on {HOST}:{PORT}...")

    process = subprocess.Popen(
        ["mgba-qt", "./rom/AW2.gba", "-t", "./rom/AW2.ss5", "--script", "./script/server.lua"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    conn, addr = s.accept()
    print(f"Connected by {addr}")
    env.conn = conn
    while env:
        env.manual_step()

    process.terminate()
    env.close()

print("Connection closed.")
