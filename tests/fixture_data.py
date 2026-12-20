import numpy as np
import pandas as pd

FEATURES = ["flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate", "Srate", "Drate",
            "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
            "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count", "urg_count",
            "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP",
            "ARP", "ICMP", "IPv", "LLC", "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT",
            "Number", "Magnitue", "Radius", "Covariance", "Variance", "Weight"]

LABELS = {"BenignTraffic": 0, "DDoS-ICMP_Flood": 1, "DoS-TCP_Flood": 2, "Recon-PortScan": 3,
          "Mirai-udpplain": 4, "DictionaryBruteForce": 5, "SqlInjection": 6, "MITM-ArpSpoofing": 7}


def make_fixture(n_per_class: int = 150, seed: int = 0, with_label: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for name, k in LABELS.items():
        base = rng.normal(k * 2.0, 1.0, size=(len(FEATURES),))
        block = rng.normal(base, 0.6, size=(n_per_class, len(FEATURES)))
        d = pd.DataFrame(block, columns=FEATURES)
        d["label"] = name
        rows.append(d)
    df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    # inject the kinds of dirt the pipeline must survive
    df.loc[3, "Rate"] = np.inf
    df.loc[5, "Std"] = np.nan
    df = pd.concat([df, df.iloc[:10]], ignore_index=True)   # duplicates
    return df if with_label else df.drop(columns="label")
