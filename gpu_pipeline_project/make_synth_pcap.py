from scapy.all import IP, TCP, UDP, Raw, wrpcap
import random

out = "data/synthetic.pcap"
pkts = []

random.seed(42)

# ~20K packets ≈ 78 windows at window=256
N = 20000

for i in range(N):
    src = f"10.0.{random.randint(0,255)}.{random.randint(1,254)}"
    dst = f"10.1.{random.randint(0,255)}.{random.randint(1,254)}"
    if random.random() < 0.6:
        # TCP
        sport = random.randint(1024, 65535)
        dport = random.choice([80, 443, 22, 8080, 8443])
        payload_len = random.randint(20, 300)
        p = IP(src=src, dst=dst)/TCP(sport=sport, dport=dport, seq=random.randint(0,2**32-1))/Raw(bytes([random.randint(0,255) for _ in range(payload_len)]))
    else:
        # UDP
        sport = random.randint(1024, 65535)
        dport = random.choice([53, 123, 500, 4500, 161, 5060])
        payload_len = random.randint(20, 300)
        p = IP(src=src, dst=dst)/UDP(sport=sport, dport=dport)/Raw(bytes([random.randint(0,255) for _ in range(payload_len)]))
    pkts.append(p)

wrpcap(out, pkts)
print(f"Wrote {len(pkts)} packets to {out}")
